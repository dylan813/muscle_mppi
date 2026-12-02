// Standalone MuJoCo simulation test for MPPILocomotion.
// No DDS, no real-time constraint — MPPI runs as fast as possible against a
// local mjData simulation. Useful for verifying the controller works before
// worrying about latency.
//
// Run from any directory (e.g. controllers/build/):
//   ./sync_sim_controller [task] [yaml] [output.csv] [--name <run>] [--save <name>] [--no-gif] [--dataset <prefix>]
//              [--contexts <prefix>] [--samples <prefix>]
//   ./sync_sim_controller walk_rough --name rough_test1   # -> analysis/data/sync_sim/rough_test1.csv/_qpos.csv/.gif
// Defaults read controllers/muscle/utils/tasks.yaml and write to
// analysis/data/sync_sim/sync_sim.csv (created on first run if missing), both
// resolved against the repo root (common/task_config.h). An explicit [yaml] or
// [output.csv] is relative to the current directory, as usual.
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
//   <prefix>_obs.npy   (N, OBS_DIM)               observation() (control/observation.h)
//   <prefix>_plan.npy  (N, horizon, NUM_MUSCLES)  plan()
// Created, with any missing folders, when the first row is logged. Like the
// GIF, the prefix's old files are deleted first, at startup, so a run that
// falls before logging starts leaves none rather than another run's.
// <prefix> is relative to the current directory, like [output.csv].
//
// --contexts <prefix> also writes, one row per CSV row, what that row's update()
// planned from and the plan it chose, in float64 (control/context_files.h), so
// cost_metrics can roll plans out from a row exactly as that update() did.
// Created and cleared like the --dataset files.
//
// --samples <prefix> also writes, one row per CSV row, the samples that row's
// update() drew and their costs (common/sample_files.h), to check the scorer
// against them. Needs cubic sampling and no policy, checked before the run
// starts. Created and cleared like the --dataset files.
//
// Output CSV columns:
//   t, px, py, pz, vx, vy, vz, qw, roll_deg, wx, wy, wz, dq_j0..dq_j{NUM_JOINTS-1},
//   fn_FR..fn_RL, ft_FR..ft_RL, solve_ms, act_m0..act_m{NUM_MUSCLES-1},
//   act_cmd_m0..act_cmd_m{NUM_MUSCLES-1}, fl_active_m*, fv_m*, fl_passive_m*,
//   tau_j0..tau_j{NUM_JOINTS-1}, tau_applied_j0..tau_applied_j{NUM_JOINTS-1},
//   cost_{pos,orient,vel,ang_vel,gait}, plan_{pos,orient,vel,ang_vel,gait},
//   sample_min, ess
//   and, last, the push columns for a task with a push: block (Pusher in common/harness.h).
//   tau is the motor command (Hill torque minus driver damping) of the row's
//   last physics step, before the torque limit and the motor's lag;
//   tau_applied the torque the motor applied over that step (common/motor.h).
//   With one physics step per control step and no motor lag, tau is computed
//   from the previous row's state and tau_applied is tau within the limits.
//   act_m* is the filtered activation that torque came from; act_cmd_m* is the
//   command it was filtering toward (equal when activation dynamics are off).
//   fl_active_m*, fv_m*, fl_passive_m* are the Hill factors that torque came
//   from (HillFactors in muscle.h): F = (fl_active·fv·act + fl_passive)·peak_force.
//   Ablated components log their neutral value (fl_active = fv = 1, fl_passive = 0).
//   Cost columns, split by cost term (CostTerms in mppi_locomotion.h), from
//   the update() that produced the row; analysis only, computed outside the
//   timed solve:
//     cost_*      cost of the row's state, i.e. what the executed step
//                 incurred. Sums over a run to the cost the robot incurred.
//     plan_*      the chosen plan's predicted cost over the horizon, rolled
//                 out from the state that update() started from. A forecast:
//                 overlapping windows, so not summable across rows.
//     sample_min  lowest of that update()'s sample costs (horizon totals).
//     ess         effective sample size of its softmin weights, 1/Σw²:
//                 1 = one sample decided the plan, n_samples = all counted equally.
//   wx/wy/wz are body-frame angular velocity, fn_*/ft_* the normal and
//   tangential ground reaction force per foot, and solve_ms that update()'s
//   compute time — all written by write_csv_row_base() in common/log.h.
//   px/py/pz are the trunk frame origin (free joint qpos[0:3]) — what
//   step_cost() scores against goal_pos in mppi_locomotion.cpp (base_state()).
//   vx/vy/vz are body-frame linear velocity (rotated from the free joint's
//   world-frame qvel[0:3]), matching the body-frame convention step_cost()
//   uses when comparing against cmd_.vx/vy in mppi_locomotion.cpp.

#include <filesystem>
#include <memory>
#include <ostream>
#include <string>
#include <system_error>
#include <vector>

#include "control/context_files.h"
#include "control/mppi_locomotion.h"
#include "../common/harness.h"
#include "../common/npy_writer.h"
#include "../common/sample_files.h"

// The --dataset files (see the top of this file).
struct Dataset {
    static constexpr const char* kObsSuffix  = "_obs.npy";
    static constexpr const char* kPlanSuffix = "_plan.npy";

    NpyWriter obs;
    NpyWriter plan;

    Dataset(const std::string& prefix, int horizon)
        : obs(prefix + kObsSuffix, {OBS_DIM}), plan(prefix + kPlanSuffix, {horizon, NUM_MUSCLES}) {}

    void append(MPPILocomotion& mppi)
    {
        double y[OBS_DIM];
        mppi.observation(y);
        obs.append(y);
        plan.append(mppi.plan().data());
    }
};

// Moves argv into rest, except `<flag> <prefix>` (or `<flag>=<prefix>`), which
// goes to prefix, so run_sim() (shared with the PD sim) never sees it.
// Returns false if the prefix is missing.
static bool take_prefix_arg(int argc, char** argv, const std::string& flag, std::vector<char*>& rest,
                            std::string& prefix)
{
    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool spaced = i > 0 && arg == flag;
        const bool joined = i > 0 && arg.rfind(flag + "=", 0) == 0;
        if (!spaced && !joined) {
            rest.push_back(argv[i]);
            continue;
        }

        prefix = joined ? arg.substr(flag.size() + 1) : (i + 1 < argc ? argv[++i] : "");
        if (prefix.empty()) {
            fprintf(stderr, "%s needs a file prefix\n", flag.c_str());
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

int main(int argc, char** argv)
{
    std::vector<char*> without_dataset, without_contexts, args;
    std::string dataset_prefix, contexts_prefix, samples_prefix;
    if (!take_prefix_arg(argc, argv, "--dataset", without_dataset, dataset_prefix)) return 1;
    if (!take_prefix_arg(static_cast<int>(without_dataset.size()), without_dataset.data(), "--contexts",
                         without_contexts, contexts_prefix))
        return 1;
    if (!take_prefix_arg(static_cast<int>(without_contexts.size()), without_contexts.data(), "--samples",
                         args, samples_prefix))
        return 1;
    std::unique_ptr<Dataset>       dataset;
    std::unique_ptr<ContextWriter> contexts;
    std::unique_ptr<SampleWriter>  samples;

    if (!dataset_prefix.empty())  remove_files(dataset_prefix, {Dataset::kObsSuffix, Dataset::kPlanSuffix});
    if (!contexts_prefix.empty()) remove_files(contexts_prefix, context_file_suffixes());
    if (!samples_prefix.empty())  remove_files(samples_prefix, SampleWriter::suffixes());

    SimSpec<MPPILocomotion> spec;

    if (!samples_prefix.empty()) {
        spec.prepare = [](MPPILocomotion& mppi) {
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
    spec.default_yaml = kDefaultTasksYaml;
    spec.default_csv  = repo_path("analysis/data/sync_sim/sync_sim.csv");

    spec.joint_damping = [](const MPPILocomotion& mppi) { return mppi.task_ref().muscle.kd_sim; };

    // Trunk origin (free joint qpos[0:3]), which step_cost() scores, as pd_sync_sim_controller logs.
    spec.log_position = [](const mjModel*, mjData* d, int) -> const double* { return d->qpos; };

    spec.extra_header = [](std::ostream& csv) {
        for (int m = 0; m < NUM_MUSCLES; ++m) csv << ",act_m" << m;
        for (int m = 0; m < NUM_MUSCLES; ++m) csv << ",act_cmd_m" << m;
        for (const char* factor : {"fl_active", "fv", "fl_passive"})
            for (int m = 0; m < NUM_MUSCLES; ++m) csv << "," << factor << "_m" << m;
        for (int j = 0; j < NUM_JOINTS; ++j)  csv << ",tau_j" << j;
        for (int j = 0; j < NUM_JOINTS; ++j)  csv << ",tau_applied_j" << j;
        for (const char* prefix : {"cost_", "plan_"})
            for (const char* term : {"pos", "orient", "vel", "ang_vel", "gait"})
                csv << "," << prefix << term;
        csv << ",sample_min,ess,mppi_min,policy_min,policy_weight";
        for (const char* prefix : {"mppi_best_", "policy_best_"})
            for (const char* term : {"pos", "orient", "vel", "ang_vel", "gait"})
                csv << "," << prefix << term;
        csv << ",ref_dev_plan,ref_dev_mppi_best,ref_dev_policy_best";
    };
    spec.extra_row = [&dataset, &dataset_prefix, &contexts, &contexts_prefix, &samples, &samples_prefix](
                         std::ostream& csv, MPPILocomotion& mppi, const RobotState& state) {
        const double* act = mppi.activation();
        for (int j = 0; j < NUM_MUSCLES; ++j) csv << "," << act[j];
        const double* cmd = mppi.act_cmd();
        for (int j = 0; j < NUM_MUSCLES; ++j) csv << "," << cmd[j];
        const HillFactors f = mppi.muscle_factors();
        for (const double* factor : {f.fl_active, f.fv, f.fl_passive})
            for (int m = 0; m < NUM_MUSCLES; ++m) csv << "," << factor[m];
        const double* tau = mppi.torque();
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << tau[j];
        double applied[NUM_JOINTS];
        mppi.applied_torque(state, applied);
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << applied[j];

        for (const CostTerms& c : {mppi.executed_cost(state), mppi.plan_cost()})
            csv << "," << c.pos << "," << c.orient << "," << c.vel << "," << c.ang_vel << "," << c.gait;
        csv << "," << mppi.sample_min() << "," << mppi.ess() << "," << mppi.mppi_min() << "," << mppi.policy_min()
            << "," << mppi.policy_weight();
        for (const CostTerms& c : {mppi.mppi_best_terms(), mppi.policy_best_terms()})
            csv << "," << c.pos << "," << c.orient << "," << c.vel << "," << c.ang_vel << "," << c.gait;
        csv << "," << mppi.ref_dev_plan() << "," << mppi.ref_dev_mppi_best() << "," << mppi.ref_dev_policy_best();

        // Both sets of files open with the first row: the horizon comes from the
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
                contexts = std::make_unique<ContextWriter>(contexts_prefix, mppi.task_ref().horizon);
            }
            contexts->append(mppi.solve_context(), mppi.plan());
        }
        if (!samples_prefix.empty()) {
            if (!samples) {
                create_folders(samples_prefix);
                const TaskConfig& task = mppi.task_ref();
                samples = std::make_unique<SampleWriter>(samples_prefix, task.n_samples, task.n_knots, NUM_MUSCLES);
            }
            samples->append(mppi.sample_center().data(), mppi.sample_noise().data(), mppi.sample_costs());
        }
    };

    return run_sim(static_cast<int>(args.size()), args.data(), spec);
}
