#pragma once

// The activation cost's gait term, shared by both variants so they score a
// state identically, and what it is built from: the planned stance load, and
// the activation gait it tracks.

#include <stdexcept>
#include <string>

#include <mujoco/mujoco.h>

#include "gait.h"
#include "log.h"      // FootGeoms, find_foot_geoms()
#include "muscle.h"

// ============================================================================
// Planned stance load
// ============================================================================

// Values per row of a forces file (FR, FL, RR, RL × x, y, z), and per column.
constexpr int NUM_FOOT_FORCES = 12;

// find_foot_geoms(), but every foot must exist and be a sphere.
inline FootGeoms require_foot_geoms(const mjModel* m)
{
    const FootGeoms feet = find_foot_geoms(m);
    for (int i = 0; i < 4; ++i) {
        if (feet.gid[i] < 0)
            throw std::runtime_error("stance_load: model has no foot geom " + std::to_string(i));
        if (m->geom_type[feet.gid[i]] != mjGEOM_SPHERE)
            throw std::runtime_error("stance_load: foot geom " + std::to_string(i) + " is not a sphere");
    }
    return feet;
}

// Joint torques that carry the planned ground load: the bias torque (gravity +
// Coriolis, qfrc_bias) less what the ground's planned force on each foot
// (gait_gen/gaits/<label>_forces.tsv, gait_forces_path() in gait.h)
// does at the joints:
//
//     tau = qfrc_bias − Σ_feet J_footᵀ F_foot
//
// J_foot is the translational Jacobian of the foot's contact point, the bottom
// of its sphere geom: the point gait_gen/grf.py balances the body
// with. Forces are world frame. Swing feet have zero force and are skipped.
//
// Used for both sides of the gait-tracking cost: the activation gait
// (activation_cost.cpp, at the table's state) and each rollout's state
// (activation_gait_cost()), so both invert the same planned load.
//
// tau[j] for each actuated joint j (qv: its dof address). d must hold
// positions and qfrc_bias for its state (mj_forward, or refresh_derived()).
// The Jacobian lives on d's stack.
inline void loaded_joint_torques(const mjModel* m, mjData* d, const FootGeoms& feet,
                                 const int qv[NUM_JOINTS], const double forces[NUM_FOOT_FORCES],
                                 double tau[NUM_JOINTS])
{
    for (int j = 0; j < NUM_JOINTS; ++j) tau[j] = d->qfrc_bias[qv[j]];

    mj_markStack(d);
    mjtNum* jacp = mj_stackAllocNum(d, 3 * m->nv);   // 3 × nv, row-major

    for (int i = 0; i < 4; ++i) {
        const double* F = forces + 3 * i;
        if (F[0] == 0.0 && F[1] == 0.0 && F[2] == 0.0) continue;   // swing

        const int g = feet.gid[i];
        const mjtNum point[3] = {d->geom_xpos[3 * g],
                                 d->geom_xpos[3 * g + 1],
                                 d->geom_xpos[3 * g + 2] - m->geom_size[3 * g]};   // sphere bottom
        mj_jac(m, d, jacp, nullptr, point, m->geom_bodyid[g]);

        for (int j = 0; j < NUM_JOINTS; ++j)
            for (int k = 0; k < 3; ++k)
                tau[j] -= jacp[k * m->nv + qv[j]] * F[k];
    }

    mj_freeStack(d);
}

// ============================================================================
// Activation gait
// ============================================================================

// An activation gait is the muscle-space version of a joint-space gait table:
// for every phase column of the table (joint positions + velocities,
// gait_gen/gaits/<label>.tsv, see gait_table_path() in gait.h), each
// joint's activation pair is the point on its torque-balance line at
// MuscleParams::stiffness that produces the joint's loaded torque: gravity +
// Coriolis less the planned stance forces (gait_forces_path()),
// body still and level — hill_invert_torque().
//
// Rows: 0..11 a1 (agonist), 12..23 a2 (antagonist), 24..35 those planned
// forces, copied, so the gait-tracking cost loads them in phase with the
// activations (GaitScheduler).
//
// Generated files live in gait_gen/activation_gaits/ (gitignored) and start with
// one header line recording what they were generated from:
//   # activation_gait source=<label> table=<fingerprint> stiffness=<value> muscle=<fingerprint>
// table= covers the table and its forces file. The gait loader skips the line
// (non-numeric), as does np.loadtxt ('#'). ensure_activation_gait() regenerates
// a file whenever that line doesn't match the current table and forces (label
// and content) and muscle parameters (including stiffness).

// Repo-relative path of the generated activation gait for a gait label, e.g.
// "walk" -> gait_gen/activation_gaits/walk.tsv.
std::string activation_gait_path(const std::string& label);

// Hash of every muscle parameter the generated gait depends on (stiffness,
// lce_min/max, phi_min/max, pFLmax, FVmax, vmax, peak_force, and the Hill
// ablation switches when any is off) plus a generator version, as 16 hex digits.
std::string muscle_fingerprint(const MuscleParams& p);

// The header line (without "# " and newline) a gait generated from the table
// labelled `label`, whose content and forces hash to `table`, with `p` carries.
std::string activation_gait_header(const std::string& label, const std::string& table,
                                   const MuscleParams& p);

// Make activation_gait_path(label) current for `p`: regenerate it from the
// table gait_table_path(label) and its forces gait_forces_path(label) if it is
// missing or its header doesn't match.
// Writes to a temporary file and renames it into place, so a reader never sees
// a partial file. Returns true if it regenerated. Throws on a missing table or
// I/O errors.
bool ensure_activation_gait(const std::string& label, const MuscleParams& p);

// Cycles through an activation gait TSV: rows 0..11 = a1,
// rows 12..23 = a2, rows 24..35 = the planned stance forces the activations
// were generated with (FR, FL, RR, RL × world x, y, z).
// Loading, advancing and thread-safety rules come from GaitTable (gait.h).
class GaitScheduler : public GaitTable {
public:
    GaitScheduler() : GaitTable("GaitScheduler", 2 * NUM_JOINTS + NUM_FOOT_FORCES) {}

    // Fill act_ref[NUM_MUSCLES] with activations at column (start + t_offset) % n_phases_.
    // Interleaved layout: [a1_j0, a2_j0, a1_j1, a2_j1, ...] matching hill_compute_torques.
    void get_phase(int start, int t_offset, double act_ref[NUM_MUSCLES]) const {
        const int ph = column(start, t_offset);
        for (int j = 0; j < NUM_JOINTS; ++j) {
            act_ref[2 * j]     = value(j, ph);               // a1 agonist
            act_ref[2 * j + 1] = value(NUM_JOINTS + j, ph);  // a2 antagonist
        }
    }

    // Fill forces[NUM_FOOT_FORCES] with the planned stance forces at the same column.
    void get_forces(int start, int t_offset, double forces[NUM_FOOT_FORCES]) const {
        const int ph = column(start, t_offset);
        for (int k = 0; k < NUM_FOOT_FORCES; ++k)
            forces[k] = value(2 * NUM_JOINTS + k, ph);
    }
};

// ============================================================================
// Cost
// ============================================================================

// mj_step() integrates qpos/qvel but leaves every derived quantity (geom_xpos,
// subtree_com, cvel, qfrc_bias, ...) at the PRE-step state. Recompute what the
// gait term reads for the new state — otherwise it would score the previous
// step while the base, orientation and joint terms (read straight from
// qpos/qvel) score this one:
//   mj_kinematics + mj_comPos   geom_xpos, subtree_com (foot points, Jacobians)
//   mj_comVel                   cvel
//   mj_rne without acceleration qfrc_bias, gravity + Coriolis; needs
//                               mj_comPos and mj_comVel first
// The next mj_step recomputes all of these anyway, so the dynamics are unaffected.
inline void refresh_derived(const mjModel* m, mjData* d)
{
    mj_kinematics(m, d);
    mj_comPos(m, d);
    mj_comVel(m, d);
    mj_rne(m, d, 0, d->qfrc_bias);
}

// Squared activation error of d's state, weighted per joint and summed: per
// joint, the activations that would carry the planned stance load at the
// state's joint angle and velocity (hill_invert_torque()), against the
// activation gait's. It reads the state alone, never the actuators' commands.
//   qpos_adr, qvel_adr  each actuated joint's addresses in d
//   gait_ref            the activation gait's column (GaitScheduler::get_phase())
//   gait_forces         its planned stance forces (GaitScheduler::get_forces())
// Call after mj_step() or once qpos/qvel are set; refreshes d's derived quantities.
inline double activation_gait_cost(const mjModel* m, mjData* d, const FootGeoms& feet,
                                   const int qpos_adr[NUM_JOINTS], const int qvel_adr[NUM_JOINTS],
                                   const MuscleParams& muscle, const double weights[NUM_JOINTS],
                                   const double gait_ref[NUM_MUSCLES], const double gait_forces[NUM_FOOT_FORCES])
{
    refresh_derived(m, d);

    // The torque the state needs to carry the reference's planned stance load,
    // as the activation gait was generated.
    double tau[NUM_JOINTS];
    loaded_joint_torques(m, d, feet, qvel_adr, gait_forces, tau);

    double cost = 0.0;
    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (weights[j] == 0.0) continue;

        double a1, a2;
        hill_invert_torque(d->qpos[qpos_adr[j]], d->qvel[qvel_adr[j]], tau[j], j, muscle, muscle.stiffness, a1, a2);

        const double e1 = a1 - gait_ref[2 * j];
        const double e2 = a2 - gait_ref[2 * j + 1];
        cost += weights[j] * (e1*e1 + e2*e2);
    }
    return cost;
}
