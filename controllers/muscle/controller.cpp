// Real-time controller: MPPILocomotion driving a robot over DDS, either the
// unitree_mujoco simulator on this PC (interface "lo") or the Go2.
//
//   ./controller [interface] [task] [yaml] --cost <activation|joint> [--name <run>] [--plan-cost] [--tick-log] [--no-gif]
//
// The loop, options and output files are run_realtime()'s
// (../common/realtime.h); output goes to analysis/data/online_sim/. A task
// with a policy: block runs its learned policy, as in sync_sim_controller.
//
// The command sent is motor_command()'s (motor_command.h).

#include <algorithm>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include "control/mppi_locomotion.h"
#include "motor_command.h"
#include "../common/realtime.h"

using namespace muscle;

static void write_terms(std::ostream& csv, CostType cost, const CostTerms& c)
{
    for (double v : cost_term_values(cost, c)) csv << "," << v;
}

// The muscle variant's columns. Those named as in sync_sim_controller mean the
// same (the cost terms too: the --cost type's), except:
//   fl_active, fv,        Hill factors at the reading actuate() used, which the
//   fl_passive            torque came from (sync_sim_controller: the solve's state)
// Torque (N·m):
//   tau_cmd_j*    controller: Hill torque minus driver damping, before the
//                 limit (sync_sim_controller's tau_j*)
//   tau_pred_j*   predicted: what the motor model says was applied over the
//                 step (sync_sim_controller's tau_applied_j*)
//   tau_sent_j*   LowCmd tau, with kd_sent_j* its kd: the robot applies tau − kd·q̇
//   tau_sim_j*    reported by the robot (LowState tau_est) in the row's reading
struct MuscleColumns {
    double      act[NUM_MUSCLES] = {}, act_cmd[NUM_MUSCLES] = {};
    HillFactors factors{};
    double      tau_cmd[NUM_JOINTS] = {}, tau_pred[NUM_JOINTS] = {};
    MotorCommand cmd;
    CostTerms   cost, plan;
    double      sample_min = 0.0, ess = 0.0, mppi_min = 0.0, policy_min = 0.0, policy_weight = 0.0;
    CostTerms   mppi_best, policy_best;
    double      ref_dev_plan = 0.0, ref_dev_mppi_best = 0.0, ref_dev_policy_best = 0.0;

    static void header(std::ostream& csv, const LogOptions& options)
    {
        const std::vector<const char*> terms = cost_term_names(options.cost);
        for (const char* name : {"act_m", "act_cmd_m", "fl_active_m", "fv_m", "fl_passive_m"})
            for (int m = 0; m < NUM_MUSCLES; ++m) csv << "," << name << m;
        for (const char* name : {"tau_cmd_j", "tau_pred_j", "tau_sent_j", "kd_sent_j", "tau_sim_j"})
            for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << name << j;

        std::vector<const char*> prefixes = {"cost_"};
        if (options.plan_cost) prefixes.push_back("plan_");
        for (const char* prefix : prefixes)
            for (const char* term : terms)
                csv << "," << prefix << term;
        csv << ",sample_min,ess,mppi_min,policy_min,policy_weight";
        for (const char* prefix : {"mppi_best_", "policy_best_"})
            for (const char* term : terms)
                csv << "," << prefix << term;
        csv << ",ref_dev_plan,ref_dev_mppi_best,ref_dev_policy_best";
    }

    void sent(MPPILocomotion& mppi, const RobotState& actuated, const MotorCommand& command, const LogOptions& options)
    {
        std::copy(mppi.activation(), mppi.activation() + NUM_MUSCLES, act);
        std::copy(mppi.act_cmd(), mppi.act_cmd() + NUM_MUSCLES, act_cmd);
        hill_factors(actuated.q, actuated.dq, mppi.muscle_params(), factors);
        std::copy(mppi.torque(), mppi.torque() + NUM_JOINTS, tau_cmd);
        cmd = command;

        if (options.plan_cost) plan = mppi.plan_cost();
        sample_min          = mppi.sample_min();
        ess                 = mppi.ess();
        mppi_min            = mppi.mppi_min();
        policy_min          = mppi.policy_min();
        policy_weight       = mppi.policy_weight();
        mppi_best           = mppi.mppi_best_terms();
        policy_best         = mppi.policy_best_terms();
        ref_dev_plan        = mppi.ref_dev_plan();
        ref_dev_mppi_best   = mppi.ref_dev_mppi_best();
        ref_dev_policy_best = mppi.ref_dev_policy_best();
    }

    void ended(MPPILocomotion& mppi, const RobotState& after)
    {
        mppi.applied_torque(after, tau_pred);
        cost = mppi.executed_cost(after);
    }

    void write(std::ostream& csv, const Reading& after, const LogOptions& options) const
    {
        for (const double* v : {act, act_cmd, factors.fl_active, factors.fv, factors.fl_passive})
            for (int m = 0; m < NUM_MUSCLES; ++m) csv << "," << v[m];
        for (const double* v : {tau_cmd, tau_pred, cmd.tau, cmd.kd, after.tau_sim})
            for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << v[j];

        write_terms(csv, options.cost, cost);
        if (options.plan_cost) write_terms(csv, options.cost, plan);
        csv << "," << sample_min << "," << ess << "," << mppi_min << "," << policy_min << "," << policy_weight;
        write_terms(csv, options.cost, mppi_best);
        write_terms(csv, options.cost, policy_best);
        csv << "," << ref_dev_plan << "," << ref_dev_mppi_best << "," << ref_dev_policy_best;
    }
};

int main(int argc, const char** argv)
{
    RealtimeSpec<MPPILocomotion, MuscleColumns> spec;
    spec.program      = "controller";
    spec.default_yaml = kDefaultTasksYaml;
    spec.default_csv  = repo_path("analysis/data/online_sim/online_sim.csv");
    spec.build = [](const std::string& task, const std::string& yaml, CostType cost) {
        return std::make_unique<MPPILocomotion>(task, yaml, cost);
    };
    spec.supported = [](const MPPILocomotion& mppi, const RobotModel& rm) {
        return damping_supported(mppi, rm.joint_damping);
    };
    spec.command = [](MPPILocomotion& mppi, const RobotState& state, const RobotModel&) {
        return motor_command(mppi, state);
    };

    return run_realtime(argc, argv, spec);
}
