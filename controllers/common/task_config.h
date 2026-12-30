#pragma once

// Task description shared by the muscle-actuated (controllers/muscle/) and
// PD-actuated (controllers/pd/) variants: core types, repo-relative path
// resolution, and the YAML loading helpers each variant's load_task() builds on.

#include <cmath>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace YAML { class Node; }   // full definition only needed in .cpp files that parse YAML

// ============================================================================
// Repo paths
// ============================================================================

// Absolute path of the repo root, compiled in by CMake (see
// controllers/CMakeLists.txt). Built-in defaults (task YAMLs, gait TSVs, sim
// output CSVs) and relative paths inside a task YAML (model_path, gait_path)
// all resolve against it, so the binaries behave the same from any working
// directory. Paths given on the command line are left to the caller — they
// stay relative to wherever the user ran the binary from.
#ifndef MUSCLE_MPPI_ROOT
#error "MUSCLE_MPPI_ROOT must be defined by the build (see controllers/CMakeLists.txt)"
#endif

// Repo-relative path -> absolute path. Absolute paths pass through unchanged,
// so a YAML (e.g. muscle_params_opt/objective.py's per-candidate temp copy)
// can still point anywhere explicitly.
inline std::string repo_path(const std::string& rel)
{
    if (rel.empty() || std::filesystem::path(rel).is_absolute()) return rel;
    return (std::filesystem::path(MUSCLE_MPPI_ROOT) / rel).string();
}

// ============================================================================
// Core types
// ============================================================================

// Variant-specific types (PDParams, each variant's TaskConfig) stay in that
// variant's utils/. MuscleParams/NUM_MUSCLES: muscle.h.

static constexpr int NUM_JOINTS = 12;   // 4 legs × 3 joints (FR, FL, RR, RL)

struct RobotState {
    double pos[3]          = {};
    double vel[3]          = {};
    double quat[4]         = {1,0,0,0};  // w, x, y, z
    double gyro[3]         = {};
    double q[NUM_JOINTS]   = {};
    double dq[NUM_JOINTS]  = {};
    bool   valid           = false;
};

// One waypoint in a task's phase sequence, matching RTWholeBodyMPPI's per-phase
// goal_pos/cmd_vel/desired_gait/goal_thresh/waiting_times arrays. PhaseSequencer
// (common/gait.h) moves on to the next phase once the robot has been within
// goal_thresh of the current phase's goal_pos for waiting_time + 1 ticks
// (cumulative — ticks spent back outside goal_thresh don't reset the count).
struct TaskPhase {
    double goal_pos[3]  = {};
    double cmd_vel[2]   = {};  // [vx, vy] body-frame velocity command

    // Gait label: the joint-space table gait_gen/gaits/<label>.tsv, written by
    // gait_gen/generate.py (gait_table_path(), common/gait.h). Each variant's
    // locomotion controller loads it, or its activation version (muscle).
    std::string desired_gait;

    // Optional escape hatch: an explicit gait TSV path, overriding desired_gait
    // when non-empty. Used by tooling (e.g. the CMA-ES muscle-parameter sweep in
    // muscle_params_opt/objective.py) that regenerates a gait file per candidate
    // and needs sync_sim_controller to load that exact file rather than a canonical one.
    std::string gait_path;

    double goal_thresh  = 0.2;
    int    waiting_time = 0;   // extra dwell ticks within goal_thresh before advancing

    // Optional per-phase override of TaskConfig::noise_sigma, applied while
    // this phase is active and reverted to the task-level baseline on the next
    // phase that doesn't set one. Mirrors RTWholeBodyMPPI's next_goal(), which
    // doubles thigh/calf exploration noise specifically during trot phases
    // regardless of the task config's declared baseline. has_noise_sigma
    // distinguishes "not set" from a legitimate all-zero override.
    double noise_sigma[NUM_JOINTS] = {};
    bool   has_noise_sigma = false;
};

struct MotionCommand {
    double vx          = 0.0;
    double vy          = 0.0;
    double goal_pos[3] = {};  // world-frame position target [x, y, z]
};

// How the motor's velocity feedback (Motor, common/motor.h) is integrated: the
// driver's kd, plus the muscles' force-velocity damping for the muscle variant.
//   Explicit: computed from the velocity at the start of each physics step.
//             Unstable at 10 ms for the light calf once kd·Δt/I nears 2.
//   Implicit: integrated by MuJoCo as joint damping; stable at any step, but
//             damps transient oscillations numerically.
enum class MotorDamping { Explicit, Implicit };

// External motor between every controller and the robot (common/motor.h),
// from a task's optional `motor:` block. The defaults reproduce driving the
// joints directly: no driver feedback, one physics step per control step.
struct MotorParams {
    double       driver_kd[NUM_JOINTS] = {};      // driver velocity feedback (N·m·s/rad), part of the motor torque
    double       physics_dt  = 0.0;               // physics and actuator step (s): dt / substeps
    int          substeps    = 1;                 // physics steps per control step
    MotorDamping damping     = MotorDamping::Explicit;
};

// When the standalone sims end a run the robot hasn't fallen in (run_sim(),
// common/harness.h), from a task's `end_on:` key.
//   Success   once the final phase is reached and held (task_success()).
//   Duration  only once sim_duration elapses.
enum class TaskEnd { Success, Duration };

// How each push from a task's `push:` block (PushParams) acts on the trunk.
//   HorizontalKick  replace its world-frame horizontal velocity with (vx, vy),
//                   each uniform in [-max_vel_xy, max_vel_xy], as SATA's
//                   _push_robots() does (legged_gym go2_torque.py), without its
//                   growth scale. Vertical and angular velocity are left as they are.
//   DownForce       press it straight down with a force uniform in [0, max_force],
//                   held for `duration`, at a point uniform in a disk of `radius`
//                   around the whole-robot CoM (xy). An off-center point also
//                   pitches and rolls the trunk.
enum class PushType { HorizontalKick, DownForce };

// Random pushes the standalone sims give the trunk, from a task's optional
// `push:` block: one every `interval` seconds, the first at t = interval.
struct PushParams {
    PushType type       = PushType::HorizontalKick;
    double   interval   = 0.0;   // s between pushes
    int      steps      = 0;     // control steps between pushes: interval / dt
    double   max_vel_xy = 0.0;   // HorizontalKick: m/s
    double   max_force  = 0.0;   // DownForce: N
    double   duration   = 0.0;   // DownForce: s each push is held
    int      hold_steps = 0;     // DownForce: control steps each push is held: duration / dt
    double   radius     = 0.0;   // DownForce: m
};

// Where the policy runs: on the CPU (one core), or on the GPU through ONNX
// Runtime's CUDA provider, leaving the cores to the rollouts.
enum class PolicyDevice { Cpu, Cuda };

// Learned policy (learning/) whose plans join MPPI's samples every update(),
// from the task's optional `policy:` block. Without the block, path is empty
// and there is no policy.
struct PolicyParams {
    std::string  path;                          // ONNX file (learning/policy.py: export_onnx), absolute
    int          num_samples = 0;               // policy samples per update, on top of n_samples
    double       warm_start  = 0.0;             // in [0, 1]; 0 flows from noise alone, as gpc trains
    PolicyDevice device      = PolicyDevice::Cpu;
};

// Which cost MPPI plans with. Picked per run (--cost) and read from the task's cost_activation or
// cost_joint block. Both score the base the same way; they differ in how they
// track the gait:
//   Activation  activation error against the activation gait
//               (gait_gen/activation_gaits/<label>.tsv), activation_cost.h
//   Joint       joint angle and velocity error against the joint table
//               (gait_gen/gaits/<label>.tsv), and a torque penalty: PD's own
//               terms (pd/control/mppi_locomotion_pd.cpp), or with the Hill
//               torque in the muscle variant
enum class CostType { Activation, Joint };

// The --cost value naming a cost type ("activation", "joint"); nullopt for any other.
inline std::optional<CostType> parse_cost_type(const std::string& name)
{
    if (name == "activation") return CostType::Activation;
    if (name == "joint")      return CostType::Joint;
    return std::nullopt;
}

// The task's YAML block of cost type `type`'s weights.
inline const char* cost_block(CostType type)
{
    return type == CostType::Activation ? "cost_activation" : "cost_joint";
}

// Task fields common to both variants, parsed by load_task_base()
// (below). Each variant's TaskConfig derives from this and adds
// its own actuator parameters.
struct TaskConfigBase {
    std::string  model_path;   // absolute; a relative YAML value is resolved against the repo root

    // Ordered waypoint sequence for locomotion tasks.
    std::vector<TaskPhase> phases;

    int          n_samples    = 16;
    int          horizon      = 25;
    double       lambda       = 0.1;
    double       dt           = 0.002;

    // Seconds of MPPI control sync_sim_controller records after stand-up, before it stops
    // and writes the CSV/qpos log. Bump this for tasks whose phases need more
    // time to complete (e.g. a longer walk distance) than the 10s default covers.
    double       sim_duration = 10.0;

    // When a run the robot hasn't fallen in ends (TaskEnd): `end_on: success | duration`.
    TaskEnd      end_on       = TaskEnd::Success;

    // World-frame z of the ground under the robot's spawn point. sync_sim_controller's
    // stand-up placement assumes flat ground at z=0 and drops the robot so its
    // lowest foot lands there; set this to the actual terrain/platform height
    // at spawn (e.g. an elevated starting platform) so the robot lands on top
    // of it instead of spawning with its feet embedded in it.
    double       spawn_height_offset = 0.0;

    // OpenMP thread count for the parallel rollout loop. 0 (default) leaves the
    // OpenMP runtime default in place (typically all available cores).
    int          num_threads  = 0;

    // Sampling around the plan. "normal": plan + iid Gaussian per timestep (default).
    // "cubic": a not-a-knot cubic spline (natural when n_knots is 3; scipy
    // CubicSpline's default) through the plan's values at n_knots timesteps
    // spread evenly across the horizon, each plus an iid Gaussian, as
    // RTWholeBodyMPPI's perturb_action() samples — smoother, lower-dimensional search.
    std::string  sample_type  = "normal";
    int          n_knots      = 4;

    // Per-joint exploration noise sigma, in the variant's action units.
    // Muscle: activation — both muscles of each antagonistic pair use this
    // joint's sigma, each with its own independent draw (BaseMPPI::sample_actions()).
    // PD: desired joint position in radians (BaseMPPIPD::sample_actions()).
    double noise_sigma[NUM_JOINTS]       = {};

    MotorParams  motor;

    // Random pushes during a sim run (PushParams); empty without a `push:` block.
    std::optional<PushParams> push;

    PolicyParams policy;
};

// ============================================================================
// YAML task loading (implemented in task_config.cpp)
// ============================================================================

// Read a length-n YAML sequence into dst; throws naming `field` if the node is
// missing, not a sequence, or the wrong length.
void load_doubles(const YAML::Node& node, double* dst, int n, const std::string& field);

// Parse yaml_path and return its `task_name` entry; throws if the file can't
// be parsed or the task isn't in it.
YAML::Node load_task_node(const std::string& task_name, const std::string& yaml_path);

// Fill the fields common to both variants (see TaskConfigBase) from a task node.
void load_task_base(const YAML::Node& t, TaskConfigBase& cfg);