"""
Importable gait generation — mirrors controllers/muscle/control/activation_gait.cpp
but accepts muscle params directly instead of reading from tasks.yaml.

Used by the CMA-ES optimizer to generate each candidate's activation gaits into
its own temp directory (also counting infeasible phases, which the C++ generator
doesn't report), without touching the canonical tasks.yaml or
gait_gen/activation_gaits/, which concurrent candidates would otherwise race on.
"""

import numpy as np
import os
import mujoco

REPO_ROOT  = os.path.join(os.path.dirname(__file__), "..")
MODEL      = os.path.join(REPO_ROOT, "controllers", "common", "go2", "go2.xml")   # gait_gen's model, as activation_gait.cpp
GAIT_DIR   = os.path.join(REPO_ROOT, "gait_gen", "gaits")   # joint-space gait tables and their planned forces

NUM_JOINTS = 12
FEET       = ("FR", "FL", "RR", "RL")   # foot geom names, in the forces file's row order


def source_gait_path(label):
    """"walk" -> gait_gen/gaits/walk.tsv. Must match gait_table_path() in controllers/common/gait.h."""
    return os.path.join(GAIT_DIR, f"{label}.tsv")


def source_forces_path(label):
    """"walk" -> gait_gen/gaits/walk_forces.tsv. Must match gait_forces_path() in controllers/common/gait.h."""
    return os.path.join(GAIT_DIR, f"{label}_forces.tsv")

# ── Hill model (param-explicit versions) ────────────────────────────────────

def _afl_bump(lce, A, mid, B):
    left  = 0.5 * (A + mid)
    right = 0.5 * (mid + B)
    if lce <= A or lce >= B:
        return 0.0
    if lce < left:
        t = (lce - A) / (left - A);     return 0.5 * t * t
    elif lce < mid:
        t = (mid - lce) / (mid - left); return 1.0 - 0.5 * t * t
    elif lce < right:
        t = (lce - mid) / (right - mid); return 1.0 - 0.5 * t * t
    else:
        t = (B - lce) / (B - right);    return 0.5 * t * t

def _active_fl(lce, lce_min_j, lce_max_j):
    return (_afl_bump(lce, lce_min_j, 1.0, lce_max_j)
            + 0.15 * _afl_bump(lce, lce_min_j, 0.5 * (lce_min_j + 0.95), 0.95))

def _passive_fl(lce, lce_max_j, pFLmax_j):
    b = 0.5 * (lce_max_j + 1.0)
    if lce <= 1.0: return 0.0
    if lce <= b:
        t = (lce - 1.0) / (b - 1.0); return 0.25 * pFLmax_j * t ** 3
    t = (lce - b) / (b - 1.0); return 0.25 * pFLmax_j * (1.0 + 3.0 * t)

def _force_vel(velocity, vmax_j, FVmax_j):
    c   = FVmax_j - 1.0
    eff = velocity / vmax_j
    if eff < -1.0: return 0.0
    if eff <= 0.0: return (eff + 1.0) ** 2
    if eff <= c:   return FVmax_j - (c - eff) ** 2 / c
    return FVmax_j

def _moment_arm(lce_min_j, lce_max_j, phi_min_j, phi_max_j):
    eps = 1e-6
    return (lce_max_j - lce_min_j + eps) / (phi_max_j - phi_min_j + eps)

def _lce_pair(q, r, lce_min_j, phi_min_j, phi_max_j):
    lce1 = q *  r + (lce_min_j - r * phi_min_j)
    lce2 = q * -r + (lce_min_j + r * phi_max_j)
    return lce1, lce2

def _constraint_midpoint(q, dq, tau_req, j, p, stiffness):
    """(a1, a2, infeasible) for one joint — same as hill_invert_torque() in
    muscle.h. infeasible is True when no activation pair in [0, 1] produces
    tau_req (the band collapses and a2 is clamped to its midpoint)."""
    lce_min_j  = p["lce_min"][j]
    lce_max_j  = p["lce_max"][j]
    phi_min_j  = p["phi_min"][j]
    phi_max_j  = p["phi_max"][j]
    vmax_j     = p["vmax"][j]
    FVmax_j    = p["FVmax"][j]
    pFLmax_j   = p["pFLmax"][j]
    peak_j     = p["peak_force"][j]

    r = _moment_arm(lce_min_j, lce_max_j, phi_min_j, phi_max_j)
    lce1, lce2 = _lce_pair(q, r, lce_min_j, phi_min_j, phi_max_j)

    FL1 = _active_fl(lce1, lce_min_j, lce_max_j)
    FL2 = _active_fl(lce2, lce_min_j, lce_max_j)
    P1  = _passive_fl(lce1, lce_max_j, pFLmax_j)
    P2  = _passive_fl(lce2, lce_max_j, pFLmax_j)
    FV1 = _force_vel( r * dq, vmax_j, FVmax_j)
    FV2 = _force_vel(-r * dq, vmax_j, FVmax_j)

    eff1 = FL1 * FV1
    eff2 = FL2 * FV2

    C      = tau_req / (-r * peak_j) - (P1 - P2)
    denom1 = eff1 if eff1 > 1e-8 else 1e-8
    denom2 = eff2 if eff2 > 1e-8 else 1e-8
    a1_lo  = max(0.0,  C / denom1)
    a1_hi  = min(1.0, (C + denom2) / denom1)
    a2_lo  = max(0.0, -C / denom2)
    a2_hi  = min(1.0, (denom1 - C) / denom2)
    infeasible = a2_lo > a2_hi

    if infeasible:
        a2_out = np.clip(0.5 * (a2_lo + a2_hi), 0.0, 1.0)
        a1_out = np.clip((C + denom2 * a2_out) / denom1, 0.0, 1.0)
        return float(a1_out), float(a2_out), infeasible

    a1_out = a1_lo + stiffness * (a1_hi - a1_lo)
    a2_out = a2_lo + stiffness * (a2_hi - a2_lo)
    return float(a1_out), float(a2_out), infeasible


def generate_gait(label, output_path, muscle_params, stiffness=0.75):
    """
    Generate the activation gait for the gait table labelled `label` (e.g.
    "walk", see source_gait_path()) using the given muscle_params dict.

    muscle_params must contain keys (each a list of 12 floats):
        lce_min, lce_max, FVmax, pFLmax, vmax, phi_min, phi_max, peak_force

    Writes a 36×N TSV to output_path (a1, a2, planned forces; no header line — it's loaded through an
    explicit gait_path, which the controller never regenerates).
    Returns the number of infeasible (phase, joint) pairs clamped.
    """
    gait_path   = source_gait_path(label)
    forces_path = source_forces_path(label)
    for path in (gait_path, forces_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Not found: {path} (write it with gait_gen/generate.py)")

    gait    = np.loadtxt(gait_path, delimiter='\t')
    N       = gait.shape[1]
    q_traj  = gait[:12, :]
    dq_traj = gait[12:24, :]
    forces  = np.loadtxt(forces_path, delimiter='\t')   # (12, N): FEET x world x/y/z
    if forces.shape != (3 * len(FEET), N):
        raise ValueError(f"{forces_path}: expected {3 * len(FEET)} x {N}, got {forces.shape}")

    model = mujoco.MjModel.from_xml_path(MODEL)
    data  = mujoco.MjData(model)
    _jid     = [model.actuator_trnid[i, 0] for i in range(NUM_JOINTS)]
    _qa_adr  = [model.jnt_qposadr[j]       for j in _jid]
    _dof_adr = [model.jnt_dofadr[j]        for j in _jid]
    _feet    = [model.geom(name) for name in FEET]
    jacp     = np.zeros((3, model.nv))

    def get_loaded_torques(q_joints, dq_joints, foot_forces):
        """qfrc_bias − Σ J_footᵀ F_foot, as loaded_joint_torques() in
        controllers/muscle/control/stance_load.h; body still and level."""
        mujoco.mj_resetData(model, data)
        for i in range(NUM_JOINTS):
            data.qpos[_qa_adr[i]]  = q_joints[i]
            data.qvel[_dof_adr[i]] = dq_joints[i]
        mujoco.mj_forward(model, data)

        tau = data.qfrc_bias.copy()
        for foot, F in zip(_feet, foot_forces.reshape(len(FEET), 3)):
            if not F.any():
                continue   # swing
            point = data.geom_xpos[foot.id] - np.array([0.0, 0.0, foot.size[0]])   # sphere bottom
            mujoco.mj_jac(model, data, jacp, None, point, foot.bodyid[0])
            tau -= jacp.T @ F
        return tau[_dof_adr]

    a1_out       = np.zeros((NUM_JOINTS, N))
    a2_out       = np.zeros((NUM_JOINTS, N))
    n_infeasible = 0

    for t in range(N):
        tau = get_loaded_torques(q_traj[:, t], dq_traj[:, t], forces[:, t])
        for j in range(NUM_JOINTS):
            a1_out[j, t], a2_out[j, t], infeasible = _constraint_midpoint(
                q_traj[j, t], dq_traj[j, t], tau[j], j, muscle_params, stiffness)
            n_infeasible += infeasible

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    out_array = np.vstack([a1_out, a2_out, forces])   # GaitScheduler's 36-row layout (activation_gait.h)
    np.savetxt(output_path, out_array, delimiter='\t', fmt='%.8f')

    return n_infeasible
