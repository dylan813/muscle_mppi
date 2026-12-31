// Real-time PD controller: MPPILocomotionPD driving a robot over DDS, the
// PD-actuated mirror of ../muscle/controller.cpp.
//
//   ./pd_controller [interface] [task] [yaml] --cost <activation|joint> [--name <run>] [--plan-cost] [--tick-log] [--no-gif]
//
// The loop, options and output files are run_realtime()'s
// (../common/realtime.h); output goes to analysis/data/pd_online_sim/. A task
// with a policy: block runs its learned policy, as in pd_sync_sim_controller.
//
// The command is the joint targets with the PD gains, so the robot's motor
// runs the PD law at its own rate; the rollouts and pd_sync_sim_controller
// hold its torque for a control step instead. MPPI plans with
// pd.joint_damping, which the robot's joints don't have: the difference is
// sent as extra kd, and so counts toward the torque limit (motor_kd()).

#include <algorithm>
#include <cstdio>
#include <memory>
#include <ostream>
#include <string>

#include "control/mppi_locomotion_pd.h"
#include "../common/realtime.h"

// The PD variant's columns. Those named as in pd_sync_sim_controller mean the same.
// Torque (N·m):
//   tau_cmd_j*    controller: the PD torque at the reading the command was made
//                 from, before the limit (pd_sync_sim_controller's tau_j*)
//   tau_pred_j*   predicted: that torque held over the step, as the rollouts
//                 apply it (pd_sync_sim_controller's tau_applied_j*)
//   tau_sim_j*    reported by the robot (LowState tau_est) in the row's reading;
//                 includes the extra damping in kd_sent
//   kd_sent_j*    LowCmd kd, with qdes_filt_j* its q and pd.kp its kp
// plan_cost is there only with --plan-cost.
struct PDColumns {
    double       qdes[NUM_JOINTS] = {};
    double       tau_cmd[NUM_JOINTS] = {}, tau_pred[NUM_JOINTS] = {};
    MotorCommand cmd;
    double       plan_cost = 0.0, ess = 0.0, mppi_min = 0.0, policy_min = 0.0, policy_weight = 0.0;

    static void header(std::ostream& csv, const LogOptions& options)
    {
        for (const char* name : {"qdes_j", "qdes_filt_j", "tau_cmd_j", "tau_pred_j", "kd_sent_j", "tau_sim_j"})
            for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << name << j;
        if (options.plan_cost) csv << ",plan_cost";
        csv << ",ess,mppi_min,policy_min,policy_weight";
    }

    void sent(MPPILocomotionPD& mppi, const RobotState&, const MotorCommand& command, const LogOptions& options)
    {
        std::copy(mppi.q_des(), mppi.q_des() + NUM_JOINTS, qdes);
        std::copy(mppi.torque(), mppi.torque() + NUM_JOINTS, tau_cmd);
        cmd = command;

        if (options.plan_cost) plan_cost = mppi.plan_cost();
        ess           = mppi.ess();
        mppi_min      = mppi.mppi_min();
        policy_min    = mppi.policy_min();
        policy_weight = mppi.policy_weight();
    }

    void ended(MPPILocomotionPD& mppi, const RobotState& after) { mppi.applied_torque(after, tau_pred); }

    void write(std::ostream& csv, const Reading& after, const LogOptions& options) const
    {
        for (const double* v : {qdes, cmd.q, tau_cmd, tau_pred, cmd.kd, after.tau_sim})
            for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << v[j];
        if (options.plan_cost) csv << "," << plan_cost;
        csv << "," << ess << "," << mppi_min << "," << policy_min << "," << policy_weight;
    }
};

// Motor kd that gives joint j the damping MPPI plans with: the PD law's and
// the driver's kd, plus the planned joint damping the robot's own lacks.
static double motor_kd(const TaskConfig& task, const RobotModel& rm, int j)
{
    return task.pd.kd[j] + task.motor.driver_kd[j] + task.pd.joint_damping[j] - rm.m->dof_damping[rm.qv[j]];
}

static bool damping_supported(const MPPILocomotionPD& mppi, const RobotModel& rm)
{
    for (int j = 0; j < NUM_JOINTS; ++j) {
        const double kd = motor_kd(mppi.task_ref(), rm, j);
        if (kd >= 0.0) continue;
        fprintf(stderr, "Joint %d has more damping than MPPI plans with; the motor would need kd %g.\n", j, kd);
        return false;
    }
    return true;
}

static MotorCommand motor_command(MPPILocomotionPD& mppi, const RobotState& state, const RobotModel& rm)
{
    double held_torque[NUM_JOINTS];   // for the log only: the motor computes its own
    mppi.actuate(state, held_torque);

    const TaskConfig& task = mppi.task_ref();
    MotorCommand cmd;
    for (int j = 0; j < NUM_JOINTS; ++j) {
        cmd.q[j]  = mppi.q_des_filt()[j];
        cmd.kp[j] = task.pd.kp[j];
        cmd.kd[j] = motor_kd(task, rm, j);
    }
    return cmd;
}

int main(int argc, const char** argv)
{
    RealtimeSpec<MPPILocomotionPD, PDColumns> spec;
    spec.program      = "pd_controller";
    spec.default_yaml = kDefaultTasksPdYaml;
    spec.default_csv  = repo_path("analysis/data/pd_online_sim/pd_online_sim.csv");
    spec.build = [](const std::string& task, const std::string& yaml, CostType cost) {
        return std::make_unique<MPPILocomotionPD>(task, yaml, cost);
    };
    spec.supported = damping_supported;
    spec.command   = motor_command;

    return run_realtime(argc, argv, spec);
}
