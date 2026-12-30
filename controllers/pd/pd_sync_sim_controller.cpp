// Standalone MuJoCo simulation test for MPPILocomotionPD (direct joint-space
// PD actuation — the PD-actuated mirror of ../muscle/sync_sim_controller.cpp, which drives the
// muscle-actuated MPPILocomotion instead).
// No DDS, no real-time constraint — MPPI runs as fast as possible against a
// local mjData simulation. Useful for verifying the controller works before
// worrying about latency.
//
// Run from any directory (e.g. controllers/build/):
//   ./pd_sync_sim_controller [task] [yaml] [output.csv] --cost <activation|joint> [--name <run>] [--save <name>]
//                 [--no-gif] [--dataset <prefix>] [--contexts <prefix>] [--samples <prefix>]
//   ./pd_sync_sim_controller walk_rough --cost joint --name rough_test1   # -> analysis/data/pd_sync_sim/rough_test1.csv/_qpos.csv/.gif
// Defaults read controllers/pd/utils/tasks_pd.yaml and write to
// analysis/data/pd_sync_sim/pd_sync_sim.csv (a dedicated output directory,
// mirroring analysis/data/sync_sim/ for the muscle-actuated sync_sim_controller binary,
// created on first run if missing), both resolved against the repo root
// (common/task_config.h). An explicit [yaml] or [output.csv] is relative to the
// current directory, as usual.
//
// --cost (required) picks the cost MPPI plans with, and the task's
// cost_activation or cost_joint block it is weighted by (CostType in
// common/task_config.h).
//
// --save copies this run's CSVs, once it finishes, into
// analysis/log/trials/<name>/trial_NNN/ — one directory per run, so
// repeated trials of the same task accumulate instead of overwriting.
//
// After the run, the logged rollout is rendered to <output>.gif next to the CSV
// (copied into the trial with --save). Any previous GIF of that name is always
// deleted first, so --no-gif leaves no GIF there at all. See run_sim() in
// common/harness.h.
//
// --dataset <prefix> also writes the policy's training data (learning/), one
// row per CSV row, from the update() that row's step ran:
//   <prefix>_obs.npy   (N, OBS_BASE_DIM)         observation() (common/flow_policy.h)
//   <prefix>_plan.npy  (N, horizon, NUM_JOINTS)  plan()
// Created and cleared like the --contexts files.
//
// --contexts <prefix> also writes, one row per CSV row, what that row's update()
// planned from and the plan it chose, in float64 (control/context_files_pd.h),
// so pd_cost_metrics can roll plans out from a row exactly as that update()
// did. Created, with any missing folders, when the first row is logged; the
// prefix's old files are deleted first, at startup. <prefix> is relative to
// the current directory, like [output.csv]. Needs --cost joint: the files hold
// that cost's gait references only.
//
// --samples <prefix> also writes, one row per CSV row, the samples that row's
// update() drew and their costs (common/npy.h), to check the scorer
// against them. Needs cubic sampling and no policy, checked before the run
// starts. Created and cleared like the --contexts files.
//
// Output CSV columns:
//   t, px, py, pz, vx, vy, vz, qw, roll_deg, wx, wy, wz, dq_j0..dq_j{NUM_JOINTS-1},
//   fn_FR..fn_RL, ft_FR..ft_RL, solve_ms, qdes_j0..qdes_j{NUM_JOINTS-1},
//   qdes_filt_j0..qdes_filt_j{NUM_JOINTS-1}, tau_j0..tau_j{NUM_JOINTS-1},
//   tau_applied_j0..tau_applied_j{NUM_JOINTS-1}, plan_cost, ess, mppi_min, policy_min, policy_weight
//   and, last, the push columns for a task with a push: block (Pusher in common/harness.h).
//   tau_j* is the motor command (the PD torque) of the row's last physics step,
//   before the torque limit; tau_applied_j* the torque the
//   motor applied over that step (common/motor.h) — the same convention and
//   column names the muscle variant uses. Logged rather than reconstructed in
//   analysis, which only works while one command lasts exactly one logged step.
//   wx/wy/wz are body-frame angular velocity, fn_*/ft_* the normal and
//   tangential ground reaction force per foot, and solve_ms that update()'s
//   compute time — all written by write_csv_row_base() in common/log.h.
//   px/py/pz are the trunk frame origin (free-joint qpos[0:3]) — matching
//   what step_cost() scores against goal_pos in mppi_locomotion_pd.cpp, and
//   matching RTWholeBodyMPPI's own position cost reference.
//   vx/vy/vz are body-frame linear velocity (rotated from the free joint's
//   world-frame qvel[0:3]), matching the body-frame convention step_cost()
//   uses when comparing against cmd_.vx/vy in mppi_locomotion_pd.cpp.
//   qdes_j* are the commanded joint targets (trajectory_[0..NUM_JOINTS-1]
//   after each solve) — the PD-variant analogue of the muscle variant's
//   act_cmd_m* command columns. qdes_filt_j* are those targets after the
//   activation-dynamics filter, i.e. what the PD law acted on (the analogue of
//   act_m*; equal to qdes_j* when the task has no activation_dynamics block).
//   plan_cost is the chosen plan's predicted cost over the horizon, rolled out
//   from the state that update() started from (MPPILocomotionPD::plan_cost());
//   computed outside the timed solve.
//   ess, mppi_min, policy_min and policy_weight describe that update()'s
//   samples (MPPILocomotionPD's getters of the same names); the policy's two
//   are NaN for a task without a policy: block.

#include <filesystem>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <system_error>
#include <vector>

#include "control/context_files_pd.h"
#include "control/mppi_locomotion_pd.h"
#include "../common/harness.h"
#include "../common/npy.h"

// The --dataset files (see the top of this file).
struct Dataset {
    static constexpr const char* kObsSuffix  = "_obs.npy";
    static constexpr const char* kPlanSuffix = "_plan.npy";

    NpyWriter obs;
    NpyWriter plan;

    Dataset(const std::string& prefix, int horizon)
        : obs(prefix + kObsSuffix, {OBS_BASE_DIM}), plan(prefix + kPlanSuffix, {horizon, NUM_JOINTS}) {}

    void append(const MPPILocomotionPD& mppi)
    {
        double y[OBS_BASE_DIM];
        mppi.observation(y);
        obs.append(y);
        plan.append(mppi.plan().data());
    }
};

// Moves argv into rest, except `<flag> <value>` (or `<flag>=<value>`), which
// goes to value, so run_sim() never sees it. Returns false if the value is
// missing; `what` names it in the message. (As ../muscle/sync_sim_controller.cpp.)
static bool take_flag_arg(int argc, char** argv, const std::string& flag, const char* what,
                          std::vector<char*>& rest, std::string& value)
{
    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool spaced = i > 0 && arg == flag;
        const bool joined = i > 0 && arg.rfind(flag + "=", 0) == 0;
        if (!spaced && !joined) {
            rest.push_back(argv[i]);
            continue;
        }

        value = joined ? arg.substr(flag.size() + 1) : (i + 1 < argc ? argv[++i] : "");
        if (value.empty()) {
            fprintf(stderr, "%s needs %s\n", flag.c_str(), what);
            return false;
        }
    }
    return true;
}

// Delete files a previous run left at prefix + each suffix.
static void remove_files(const std::string& prefix, const std::vector<std::string>& suffixes)
{
    for (const std::string& suffix : suffixes) {
        std::error_code ec;
        std::filesystem::remove(prefix + suffix, ec);
    }
}

// Create prefix's missing folders, as run_sim() does for the CSV.
static void create_folders(const std::string& prefix)
{
    const std::filesystem::path dir = std::filesystem::path(prefix).parent_path();
    std::error_code ec;
    if (!dir.empty()) std::filesystem::create_directories(dir, ec);
}

// Sim model contacts — run_sim() loads the "real world" model the robot is
// simulated on, separately from the planner's rollout model. Both use
// go2.xml's contacts unmodified, as the muscle variant does.

// Note: go2.xml's foot geoms keep their own contact tuning here, on
// purpose. RTWholeBodyMPPI's go1_mppi.xml uses a much softer foot
// (solimp="0.015 1 0.031", friction 0.8) than go2's MuJoCo-default
// solimp/0.4 friction, but that is a property of *their robot model*, not
// of the MPPI code being ported — and an A/B of go1's values on this robot
// showed no measurable change in body bounce or roll. Left alone so the
// simulated robot stays the Go2 that Unitree's model describes.

int main(int argc, char** argv)
{
    std::vector<char*> without_cost, without_dataset, without_contexts, args;
    std::string cost_name, dataset_prefix, contexts_prefix, samples_prefix;
    if (!take_flag_arg(argc, argv, "--cost", "activation or joint", without_cost, cost_name)) return 1;
    if (!take_flag_arg(static_cast<int>(without_cost.size()), without_cost.data(), "--dataset", "a file prefix",
                       without_dataset, dataset_prefix))
        return 1;
    if (!take_flag_arg(static_cast<int>(without_dataset.size()), without_dataset.data(), "--contexts",
                       "a file prefix", without_contexts, contexts_prefix))
        return 1;
    if (!take_flag_arg(static_cast<int>(without_contexts.size()), without_contexts.data(), "--samples",
                       "a file prefix", args, samples_prefix))
        return 1;

    const std::optional<CostType> cost = parse_cost_type(cost_name);
    if (!cost) {
        fprintf(stderr, "--cost activation|joint is required (got '%s')\n", cost_name.c_str());
        return 1;
    }
    if (!contexts_prefix.empty() && *cost != CostType::Joint) {
        fprintf(stderr, "--contexts needs --cost joint: the files hold that cost's gait references only\n");
        return 1;
    }

    std::unique_ptr<Dataset>         dataset;
    std::unique_ptr<ContextWriterPD> contexts;
    std::unique_ptr<SampleWriter>    samples;
    if (!dataset_prefix.empty())  remove_files(dataset_prefix, {Dataset::kObsSuffix, Dataset::kPlanSuffix});
    if (!contexts_prefix.empty()) remove_files(contexts_prefix, context_file_suffixes());
    if (!samples_prefix.empty())  remove_files(samples_prefix, SampleWriter::suffixes());

    SimSpec<MPPILocomotionPD> spec;
    spec.build = [cost_type = *cost](const std::string& task, const std::string& yaml) {
        return std::make_unique<MPPILocomotionPD>(task, yaml, cost_type);
    };

    if (!samples_prefix.empty()) {
        spec.prepare = [](MPPILocomotionPD& mppi) {
            const TaskConfig& task = mppi.task_ref();
            if (task.sample_type != "cubic") {
                std::fprintf(stderr, "--samples needs sample_type \"cubic\"; the task has \"%s\"\n",
                             task.sample_type.c_str());
                return false;
            }
            if (task.policy.num_samples > 0) {
                std::fprintf(stderr, "--samples records MPPI's own samples only; the task has a policy\n");
                return false;
            }
            mppi.record_samples();
            return true;
        };
    }
    spec.default_yaml = kDefaultTasksPdYaml;
    spec.default_csv  = repo_path("analysis/data/pd_sync_sim/pd_sync_sim.csv");

    spec.joint_damping = [](const MPPILocomotionPD& mppi) { return mppi.task_ref().pd.joint_damping; };

    // Trunk origin = free-joint qpos[0:3], which step_cost() scores.
    spec.log_position = [](const mjModel*, mjData* d, int) -> const double* { return d->qpos; };

    spec.extra_header = [](std::ostream& csv) {
        for (int j = 0; j < NUM_JOINTS; ++j) csv << ",qdes_j" << j;
        for (int j = 0; j < NUM_JOINTS; ++j) csv << ",qdes_filt_j" << j;
        for (int j = 0; j < NUM_JOINTS; ++j) csv << ",tau_j" << j;
        for (int j = 0; j < NUM_JOINTS; ++j) csv << ",tau_applied_j" << j;
        csv << ",plan_cost,ess,mppi_min,policy_min,policy_weight";
    };
    spec.extra_row = [&dataset, &dataset_prefix, &contexts, &contexts_prefix, &samples, &samples_prefix](
                         std::ostream& csv, MPPILocomotionPD& mppi, const RobotState& state) {
        const double* qdes = mppi.q_des();
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << qdes[j];
        const double* qfilt = mppi.q_des_filt();
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << qfilt[j];
        const double* tau = mppi.torque();
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << tau[j];
        double applied[NUM_JOINTS];
        mppi.applied_torque(state, applied);
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << applied[j];
        csv << "," << mppi.plan_cost();
        csv << "," << mppi.ess() << "," << mppi.mppi_min() << "," << mppi.policy_min() << "," << mppi.policy_weight();

        // The files open with the first row: the horizon comes from the
        // controller run_sim() builds.
        if (!dataset_prefix.empty()) {
            if (!dataset) {
                create_folders(dataset_prefix);
                dataset = std::make_unique<Dataset>(dataset_prefix, mppi.task_ref().horizon);
            }
            dataset->append(mppi);
        }
        if (!contexts_prefix.empty()) {
            if (!contexts) {
                create_folders(contexts_prefix);
                contexts = std::make_unique<ContextWriterPD>(contexts_prefix, mppi.task_ref().horizon);
            }
            contexts->append(mppi.solve_context(), mppi.plan());
        }
        if (!samples_prefix.empty()) {
            if (!samples) {
                create_folders(samples_prefix);
                const TaskConfig& task = mppi.task_ref();
                samples = std::make_unique<SampleWriter>(samples_prefix, task.n_samples, task.n_knots, NUM_JOINTS);
            }
            samples->append(mppi.sample_center().data(), mppi.sample_noise().data(), mppi.sample_costs());
        }
    };

    return run_sim(static_cast<int>(args.size()), args.data(), spec);
}
