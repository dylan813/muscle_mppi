#pragma once

// The antagonistic Hill muscle's parameters (common/muscle.h): the muscle
// variant's actuators, and what the activation cost of either variant inverts
// (common/activation_cost.h).

#include <string>

#include "task_config.h"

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
    // chosen. 0.5 = minimum co-contraction, 1.0 = maximum (stiffest). Used for
    // the warm start (holding the settled standing pose), for inverting rollout
    // states in the gait-tracking cost, and for generating the activation gaits
    // (common/activation_gait.h), which regenerate when it changes.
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
