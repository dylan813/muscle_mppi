#pragma once

// The antagonistic Hill muscle: its parameters, activation dynamics, forces,
// and their inversion. The muscle variant's actuators, and what the activation
// cost of either variant inverts (activation_cost.h).

#include <algorithm>
#include <cmath>
#include <string>

#include "task_config.h"

// ============================================================================
// Parameters
// ============================================================================

static constexpr int NUM_MUSCLES = 2 * NUM_JOINTS;  // antagonistic pair per joint

struct MuscleParams {
    double act_bandwidth = 100.0;              // activation filter bandwidth (Hz)
    double peak_force[NUM_JOINTS] = {};        // peak isometric force (N), scales FL*FV output
    double lce_min[NUM_JOINTS]    = {};        // min fiber length (normalized by l_opt)
    double lce_max[NUM_JOINTS]    = {};        // max fiber length (normalized by l_opt)
    double phi_min[NUM_JOINTS]    = {};        // joint angle (rad) mapping to lce_min for agonist
    double phi_max[NUM_JOINTS]    = {};        // joint angle (rad) mapping to lce_max for agonist
    double vmax[NUM_JOINTS]       = {};        // max contraction velocity (fiber lengths / s)
    double FVmax[NUM_JOINTS]      = {};        // eccentric force amplification (>1)
    double pFLmax[NUM_JOINTS]     = {};        // passive force at max extension
    double kd_sim[NUM_JOINTS]     = {};        // MuJoCo joint damping (applied to sim dofs)

    // Co-contraction level in [0, 1]: where on the torque-balance line (all
    // activation pairs producing the required joint torque) activations are
    // chosen. 0.0 = minimum co-contraction, 0.5 = midpoint, 1.0 = maximum
    // (stiffest). Used for the warm start (holding the settled standing
    // pose), for inverting rollout states in the gait-tracking cost, and for
    // generating the activation gaits (activation_cost.h), which regenerate
    // when it changes.
    double stiffness = 0.75;

    // Ablation switches, set from the task's optional `ablation:` block (all
    // true = the full model; see run_breakdown.sh). The Hill switches apply to both
    // hill_compute_torques and hill_invert_torque, so the gait reference, the
    // gait-tracking cost and the warm start use the same muscle model as the
    // rollouts. All Hill switches off leaves a linear actuator:
    // tau = r * peak_force * (a2 - a1).
    bool activation_dynamics = true;   // false: activation = command (no first-order filter)
    bool use_fl              = true;   // false: active force-length = 1
    bool use_fv              = true;   // false: force-velocity = 1
    bool use_passive         = true;   // false: no passive parallel force
};

// The muscle parameters of a muscle task: its `muscle:` block and optional
// `ablation:` block. Throws on a missing or invalid value.
MuscleParams load_muscle_params(const YAML::Node& task, const std::string& task_name);

// ============================================================================
// Activation dynamics
// ============================================================================

// First-order activation dynamics, shared by both variants: the muscle variant
// filters its activations with it (hill_compute_torques)
// and the PD variant its joint targets (MPPILocomotionPD, when the task has an
// `activation_dynamics:` block).
//
// Each step, state moves alpha of the way toward cmd:
//   state += alpha * (cmd - state)
// i.e. an exponential moving average of the commands. With alpha from
// filter_alpha() this is d(state)/dt = bandwidth * (cmd - state) (time constant
// 1/bandwidth) integrated exactly for a command held over the step.
inline void activation_dynamics(const double* cmd, double* state, int n, double alpha)
{
    for (int i = 0; i < n; ++i)
        state[i] += alpha * (cmd[i] - state[i]);
}

// alpha for a first-order filter of rate `bandwidth` (1/s) over a step of dt:
// the exact discretization 1 − e^(−bandwidth·dt), so the step response matches
// the continuous filter at every sample. INFINITY gives exactly 1 (no lag).
inline double filter_alpha(double bandwidth, double dt)
{
    return std::isinf(bandwidth) ? 1.0 : 1.0 - std::exp(-bandwidth * dt);
}

// ============================================================================
// Hill model
// ============================================================================

// Antagonistic Hill muscle model
// Each joint j is driven by two virtual muscles: agonist (2*j) and antagonist (2*j+1).
// Activations are in [0, 1]. Both muscles of a pair can be active simultaneously (co-contraction).

// MuJoCo's piecewise-quadratic force-length bump.
// Returns a value in [0,1] peaked at 1.0 when length==mid, zero outside [A,B].
static inline double active_force_length(double length, double A, double mid, double B) {
    const double left  = 0.5 * (A + mid);
    const double right = 0.5 * (mid + B);
    if (length <= A || length >= B) return 0.0;
    double temp;
    if (length < left) {
        temp = (length - A) / (left - A);
        return 0.5 * temp * temp;
    } else if (length < mid) {
        temp = (mid - length) / (mid - left);
        return 1.0 - 0.5 * temp * temp;
    } else if (length < right) {
        temp = (length - mid) / (right - mid);
        return 1.0 - 0.5 * temp * temp;
    } else {
        temp = (B - length) / (B - right);
        return 0.5 * temp * temp;
    }
}

// MuJoCo's force-velocity curve.
// Concentric (shortening, vel<0): quadratic rise 0→1.
// Eccentric (lengthening, vel>0): quadratic rise 1→FVmax.
static inline double force_vel(double velocity, double c, double vmax, double FVmax) {
    const double eff_vel = velocity / vmax;
    if (eff_vel < -1.0) return 0.0;
    if (eff_vel <= 0.0) return (eff_vel + 1.0) * (eff_vel + 1.0);
    if (eff_vel <= c)   return FVmax - (c - eff_vel) * (c - eff_vel) / c;
    return FVmax;
}

// (force_vel(velocity) − 1) / velocity: how much the force-velocity multiplier
// has changed from rest, per unit of fiber velocity (per fiber length / s).
// 2/vmax at zero velocity (force_vel's slope there), less the faster the fiber
// moves as the curve flattens. Never negative; continuous, with no 0/0.
static inline double force_vel_secant(double velocity, double c, double vmax) {
    const double eff_vel = velocity / vmax;
    if (eff_vel < -1.0) return -1.0 / velocity;               // FV = 0
    if (eff_vel <= 0.0) return (2.0 + eff_vel) / vmax;        // FV = (1 + e)²
    if (eff_vel <= c)   return (2.0 - eff_vel / c) / vmax;    // FV = FVmax − (c − e)²/c
    return c / velocity;                                      // FV = FVmax
}

// MuJoCo's parallel elastic (passive) force.
// Zero below optimal length, cubic then linear above.
static inline double passive_force_length(double length, double max, double b) {
    if (length <= 1.0) return 0.0;
    double temp;
    if (length <= b) {
        temp = (length - 1.0) / (b - 1.0);
        return 0.25 * max * temp * temp * temp;
    }
    temp = (length - b) / (b - 1.0);
    return 0.25 * max * (1.0 + 3.0 * temp);
}

// Invert Hill model for one joint: given (q, dq, tau_req), return implied (a1, a2).
// tau_req is the joint torque to produce: qfrc_bias (gravity + Coriolis) less
// the planned stance forces (loaded_joint_torques(), activation_cost.h) in the
// gait-tracking cost, as during gait generation; the standing holding torque
// (qfrc_bias − qfrc_constraint) for the warm start.
// stiffness in [0,1] (MuscleParams::stiffness): 0.0 = minimum co-contraction,
// 0.5 = midpoint, 1.0 = maximum co-contraction.
static inline void hill_invert_torque(
    double q, double dq, double tau_req, int j,
    const MuscleParams& p, double stiffness,
    double& a1_out, double& a2_out)
{
    static constexpr double eps = 1e-6;
    const double r1 = (p.lce_max[j] - p.lce_min[j] + eps)
                    / (p.phi_max[j]  - p.phi_min[j]  + eps);

    const double lce1 = q *   r1 + (p.lce_min[j] - r1 * p.phi_min[j]);
    const double lce2 = q * (-r1) + (p.lce_min[j] + r1 * p.phi_max[j]);

    // Ablated Hill components (MuscleParams::use_*) are replaced by FL = FV = 1, passive = 0.
    const double lmin = p.lce_min[j], lmax = p.lce_max[j];
    const double FL1 = !p.use_fl ? 1.0
                     : active_force_length(lce1, lmin, 1.0, lmax)
                     + 0.15 * active_force_length(lce1, lmin, 0.5*(lmin+0.95), 0.95);
    const double FL2 = !p.use_fl ? 1.0
                     : active_force_length(lce2, lmin, 1.0, lmax)
                     + 0.15 * active_force_length(lce2, lmin, 0.5*(lmin+0.95), 0.95);

    const double b_passive = 0.5 * (lmax + 1.0);
    const double P1 = p.use_passive ? passive_force_length(lce1, p.pFLmax[j], b_passive) : 0.0;
    const double P2 = p.use_passive ? passive_force_length(lce2, p.pFLmax[j], b_passive) : 0.0;

    const double c   = p.FVmax[j] - 1.0;
    const double FV1 = p.use_fv ? force_vel( r1 * dq, c, p.vmax[j], p.FVmax[j]) : 1.0;
    const double FV2 = p.use_fv ? force_vel(-r1 * dq, c, p.vmax[j], p.FVmax[j]) : 1.0;

    const double eff1 = FL1 * FV1;
    const double eff2 = FL2 * FV2;

    // Torque-balance line denom1·a1 − denom2·a2 = C. Its part inside [0, 1]²
    // runs from (a1_lo, a2_lo) to (a1_hi, a2_hi). A muscle with no force
    // capacity (eff ≈ 0) spans all of [0, 1], since its activation adds no torque.
    const double C      = tau_req / (-r1 * p.peak_force[j]) - (P1 - P2);
    const double denom1 = std::max(eff1, 1e-8);
    const double denom2 = std::max(eff2, 1e-8);
    const double a1_lo  = std::max(0.0,  C / denom1);
    const double a1_hi  = std::min(1.0, (C + denom2) / denom1);
    const double a2_lo  = std::max(0.0, -C / denom2);
    const double a2_hi  = std::min(1.0, (denom1 - C) / denom2);

    // tau_req out of reach: saturate toward it.
    if (a2_lo > a2_hi) {
        a2_out = std::clamp(0.5 * (a2_lo + a2_hi), 0.0, 1.0);
        a1_out = std::clamp((C + denom2 * a2_out) / denom1, 0.0, 1.0);
        return;
    }

    a1_out = a1_lo + stiffness * (a1_hi - a1_lo);
    a2_out = a2_lo + stiffness * (a2_hi - a2_lo);
}

// Hill factors per muscle, interleaved like activations
// ([agonist_j0, antagonist_j0, agonist_j1, ...]), as they enter
//   F = (fl_active · fv · a + fl_passive) · peak_force.
// Ablated components (MuscleParams::use_*) hold their neutral value:
// fl_active = fv = 1, fl_passive = 0.
struct HillFactors {
    double fl_active[NUM_MUSCLES];
    double fv[NUM_MUSCLES];
    double fl_passive[NUM_MUSCLES];
};

// Linear moment-arm parametrization: maps [phi_min, phi_max] → [lce_min, lce_max].
// Agonist (muscle 1) lengthens as q increases; antagonist (muscle 2) shortens.
static inline void moment_arms(const MuscleParams& p, int j, double& r1, double& r2)
{
    static constexpr double eps = 1e-6;
    r1 = (p.lce_max[j] - p.lce_min[j] + eps)
       / (p.phi_max[j]  - p.phi_min[j]  + eps);   // > 0
    r2 = (p.lce_max[j] - p.lce_min[j] + eps)
       / (p.phi_min[j]  - p.phi_max[j]  + eps);   // < 0  (= -r1)
}

// Hill factors of every muscle at joint state (q, dq).
inline void hill_factors(const double q[NUM_JOINTS], const double dq[NUM_JOINTS],
                         const MuscleParams& p, HillFactors& f)
{
    for (int j = 0; j < NUM_JOINTS; ++j) {
        double r1, r2;
        moment_arms(p, j, r1, r2);

        const double lce1 = q[j] * r1 + (p.lce_min[j] - r1 * p.phi_min[j]);
        const double lce2 = q[j] * r2 + (p.lce_min[j] - r2 * p.phi_max[j]);

        const double lce_dot1 = r1 * dq[j];
        const double lce_dot2 = r2 * dq[j];

        const int m1 = 2 * j, m2 = 2 * j + 1;

        // Force-length: primary bell + secondary shoulder at short lengths.
        const double lmin = p.lce_min[j];
        const double lmax = p.lce_max[j];
        f.fl_active[m1] = !p.use_fl ? 1.0
                        : active_force_length(lce1, lmin, 1.0, lmax)
                        + 0.15 * active_force_length(lce1, lmin, 0.5 * (lmin + 0.95), 0.95);
        f.fl_active[m2] = !p.use_fl ? 1.0
                        : active_force_length(lce2, lmin, 1.0, lmax)
                        + 0.15 * active_force_length(lce2, lmin, 0.5 * (lmin + 0.95), 0.95);

        // Force-velocity.
        const double vmax  = p.vmax[j];
        const double FVmax = p.FVmax[j];
        const double c     = FVmax - 1.0;
        f.fv[m1] = p.use_fv ? force_vel(lce_dot1, c, vmax, FVmax) : 1.0;
        f.fv[m2] = p.use_fv ? force_vel(lce_dot2, c, vmax, FVmax) : 1.0;

        // Passive parallel elasticity.
        const double b_passive = 0.5 * (lmax + 1.0);
        f.fl_passive[m1] = p.use_passive ? passive_force_length(lce1, p.pFLmax[j], b_passive) : 0.0;
        f.fl_passive[m2] = p.use_passive ? passive_force_length(lce2, p.pFLmax[j], b_passive) : 0.0;
    }
}

// Joint torques the antagonistic muscle pairs produce at (q, dq) with these
// activations (interleaved per joint, as below). Hill factors (including
// ablated components) from hill_factors().
inline void hill_torques(
    const double        activation[NUM_MUSCLES],
    const double        q[NUM_JOINTS],
    const double        dq[NUM_JOINTS],
    const MuscleParams& p,
    double              tau_out[NUM_JOINTS])
{
    HillFactors f;
    hill_factors(q, dq, p, f);

    for (int j = 0; j < NUM_JOINTS; ++j) {
        double r1, r2;
        moment_arms(p, j, r1, r2);

        const int m1 = 2 * j, m2 = 2 * j + 1;

        // Total force per muscle (normalized), scaled to Newtons by peak_force.
        const double F1 = (f.fl_active[m1] * f.fv[m1] * activation[m1] + f.fl_passive[m1]) * p.peak_force[j];
        const double F2 = (f.fl_active[m2] * f.fv[m2] * activation[m2] + f.fl_passive[m2]) * p.peak_force[j];

        // Net joint torque: minus because muscles pull (matching MuJoCo convention).
        tau_out[j] = -(F1 * r1 + F2 * r2);
    }
}

// Compute joint torques from antagonistic muscle pairs.
//
// Action layout (act_cmd, activation): interleaved per joint:
//   [agonist_j0, antagonist_j0, agonist_j1, antagonist_j1, ...]
//
// Activation dynamics: first-order filter at act_bandwidth Hz (alpha = 1, i.e.
// activation = command, when MuscleParams::activation_dynamics is off),
// discretized exactly (filter_alpha()).
// dt must be the physics timestep (task_.motor.physics_dt), not the control period.
// Torques from hill_torques() at the filtered activations.
inline void hill_compute_torques(
    const double        act_cmd[NUM_MUSCLES],
    const double        q[NUM_JOINTS],
    const double        dq[NUM_JOINTS],
    const MuscleParams& p,
    double              dt,
    double              activation[NUM_MUSCLES],   // in/out
    double              tau_out[NUM_JOINTS])
{
    const double alpha = p.activation_dynamics ? filter_alpha(p.act_bandwidth, dt) : 1.0;

    // First-order activation filter, on commands
    // clamped to [0, 1].
    double ctrl[NUM_MUSCLES];
    for (int m = 0; m < NUM_MUSCLES; ++m) ctrl[m] = std::clamp(act_cmd[m], 0.0, 1.0);
    activation_dynamics(ctrl, activation, NUM_MUSCLES, alpha);
    for (int m = 0; m < NUM_MUSCLES; ++m) activation[m] = std::clamp(activation[m], 0.0, 1.0);

    hill_torques(activation, q, dq, p, tau_out);
}

// Damping each muscle pair puts on its joint at (q, dq) with these activations
// (N·m·s/rad, never negative): the part of hill_compute_torques' torque that
// depends on joint velocity, per rad/s. Only force-velocity depends on q̇, so
// with fiber velocities r1·q̇ and r2·q̇ and S = force_vel_secant:
//   τ(q̇) − τ(0) = −damping · q̇
//   damping = peak_force · (r1²·FL1·a1·S(r1·q̇) + r2²·FL2·a2·S(r2·q̇))
// At q̇ = 0 it is the torque's slope there; faster, it falls as the curve
// flattens. Co-contraction raises it: both activations add. Pass the
// activations hill_compute_torques just used.
inline void hill_velocity_damping(
    const double        activation[NUM_MUSCLES],
    const double        q[NUM_JOINTS],
    const double        dq[NUM_JOINTS],
    const MuscleParams& p,
    double              damping_out[NUM_JOINTS])
{
    HillFactors f;
    hill_factors(q, dq, p, f);

    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (!p.use_fv) { damping_out[j] = 0.0; continue; }

        double r1, r2;
        moment_arms(p, j, r1, r2);

        const int    m1 = 2 * j, m2 = 2 * j + 1;
        const double c  = p.FVmax[j] - 1.0;
        const double s1 = force_vel_secant(r1 * dq[j], c, p.vmax[j]);
        const double s2 = force_vel_secant(r2 * dq[j], c, p.vmax[j]);

        damping_out[j] = p.peak_force[j] * (r1 * r1 * f.fl_active[m1] * activation[m1] * s1
                                          + r2 * r2 * f.fl_active[m2] * activation[m2] * s2);
    }
}
