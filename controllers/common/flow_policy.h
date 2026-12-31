#pragma once

// The learned policy (learning/), shared by both variants: the part of its
// observation they have in common, and running the file training exports.

#include <cmath>
#include <string>
#include <vector>

#include <mujoco/mujoco.h>
#include <onnxruntime_cxx_api.h>

#include "control_utils.h"
#include "task_config.h"

// ============================================================================
// Observation
// ============================================================================

// Policy observation y: what the flow-matching policy (learning/) conditions
// on, taken at the state update() plans from. Each term is something MPPI's
// plan depends on, through the cost or through the state every rollout starts
// from. The variant's actuator state, if it has any, follows these terms
// (muscle/control/observation.h).
//
//   index  term                                              count
//   0–2    goal − trunk origin, heading frame (fwd, left, up) 3
//   3–5    gravity direction, body frame                     3
//   6–8    trunk linear velocity, body frame                 3
//   9–11   trunk angular velocity, body frame                3
//   12–23  joint positions                                   12
//   24–35  joint velocities                                  12
//
// Heading frame: world axes turned by the trunk's yaw only, so the goal offset
// doesn't move with the trunk's pitch and roll, and its third value is exactly
// the height error the cost's pos_z term scores.

// Start index of each term in y.
static constexpr int OBS_GOAL     = 0;
static constexpr int OBS_GRAVITY  = OBS_GOAL + 3;
static constexpr int OBS_LIN_VEL  = OBS_GRAVITY + 3;
static constexpr int OBS_ANG_VEL  = OBS_LIN_VEL + 3;
static constexpr int OBS_Q        = OBS_ANG_VEL + 3;
static constexpr int OBS_DQ       = OBS_Q + NUM_JOINTS;
static constexpr int OBS_BASE_DIM = OBS_DQ + NUM_JOINTS;

// The goal is seen from state.pos, the trunk origin: the point the position
// cost scores (each variant's base_state()).
inline void build_base_observation(const RobotState& state, const double goal_pos[3], double y[OBS_BASE_DIM])
{
    double R[9];
    mju_quat2Mat(R, state.quat);   // body -> world, row-major (as mjData::xmat)

    // Heading: yaw of the trunk's forward (body x) axis, computed as legged_gym does.
    const double yaw = std::atan2(R[3], R[0]);
    const double c = std::cos(yaw), s = std::sin(yaw);
    const double dx = goal_pos[0] - state.pos[0];
    const double dy = goal_pos[1] - state.pos[1];
    y[OBS_GOAL]     =  c * dx + s * dy;
    y[OBS_GOAL + 1] = -s * dx + c * dy;
    y[OBS_GOAL + 2] = goal_pos[2] - state.pos[2];

    const double gravity_world[3] = {0.0, 0.0, -1.0};
    world_to_body(R, gravity_world, y + OBS_GRAVITY);
    world_to_body(R, state.vel, y + OBS_LIN_VEL);   // state.vel is world frame (free joint qvel)

    for (int k = 0; k < 3; ++k)          y[OBS_ANG_VEL + k] = state.gyro[k];   // already body frame
    for (int j = 0; j < NUM_JOINTS; ++j) y[OBS_Q + j]       = state.q[j];
    for (int j = 0; j < NUM_JOINTS; ++j) y[OBS_DQ + j]      = state.dq[j];
}

// ============================================================================
// Policy
// ============================================================================

// What a policy's inputs and output are sized by. The controller states its
// own; a policy file labeled with anything else is refused.
struct PolicyShape {
    int                 horizon;
    std::vector<double> knot_steps;     // whole timesteps (the variant's knot_x_)
    int                 obs_dim;
    std::string         action_label;   // the file's label for action_dim: num_muscles or num_joints
    int                 action_dim;     // values per horizon step
};

// Runs a policy file (learning/policy.py: export_onnx) with ONNX Runtime. One
// sample() flows n plans from noise, all conditioned on one observation, as
// gpc's Policy.apply does per sample (gpc/policy.py:56-106). No state is kept
// between calls: the caller keeps each sample's previous plan and draws the
// noise, as gpc's caller does. Runs on the caller's thread alone
// (PolicyDevice::Cpu) or on the GPU (PolicyDevice::Cuda), leaving the other
// cores to the rollouts.
//
// Layouts (H = horizon, K = number of knots, A = action_dim):
//   y           obs_dim raw values
//   prev_plans  n × H × A in the variant's action units, [s * H * A + t * A + a], as trajectory_
//   noise       n × K × A standard normal draws, [s * K * A + k * A + a]
//   plans       n × H × A, as prev_plans; not clamped to the action bounds
//
// warm_start in [0, 1]: each flow starts at warm_start · its previous plan's
// knots + (1 - warm_start) · its noise. 0 starts from noise alone, as gpc
// trains.
class FlowPolicy {
public:
    // Loads path. Throws std::runtime_error if a label the file's inputs and
    // output are sized by is missing or differs from shape. The task label
    // isn't checked. Also throws if device is Cuda and ONNX Runtime's CUDA
    // provider can't start.
    FlowPolicy(const std::string& path, const PolicyShape& shape, PolicyDevice device);

    void sample(const double* y, int n, const double* prev_plans, const double* noise,
                double warm_start, double* plans);

    // Run sample() once for n plans on zeros and discard them. The first call
    // for a given n sets the GPU up (about 350 ms on an RTX 5070 Ti), which
    // would otherwise stall the first update() while the robot moves.
    void warm_up(int n);

private:
    int horizon_;
    int n_knots_;
    int obs_dim_;
    int action_dim_;

    Ort::Env        env_;
    Ort::Session    session_{nullptr};
    Ort::MemoryInfo memory_{nullptr};

    // The file's inputs and output in float32, as it was trained.
    std::vector<float> y_, prev_, noise_, plans_;
};
