#pragma once

// The PD variant's motor command, for pd_controller.cpp and the library
// (../robot_mppi.h): the joint targets with the PD gains, so the robot's motor
// runs the PD law at its own rate; the rollouts and pd_sync_sim_controller hold
// its torque for a control step instead. MPPI plans with pd.joint_damping,
// which the robot's joints don't have: the difference is sent as extra kd, and
// so counts toward the torque limit (motor_kd()).

#include <cstdio>

#include "control/mppi_locomotion_pd.h"
#include "../common/motor_command.h"

namespace pd {

// Motor kd that gives joint j the damping MPPI plans with: the PD law's and
// the driver's kd, plus the planned joint damping the robot's own lacks.
inline double motor_kd(const TaskConfig& task, const double robot_damping[NUM_JOINTS], int j)
{
    return task.pd.kd[j] + task.motor.driver_kd[j] + task.pd.joint_damping[j] - robot_damping[j];
}

// False, after printing why, if a joint would need negative motor damping.
inline bool damping_supported(const MPPILocomotionPD& mppi, const double robot_damping[NUM_JOINTS])
{
    for (int j = 0; j < NUM_JOINTS; ++j) {
        const double kd = motor_kd(mppi.task_ref(), robot_damping, j);
        if (kd >= 0.0) continue;
        fprintf(stderr, "Joint %d has more damping than MPPI plans with; the motor would need kd %g.\n", j, kd);
        return false;
    }
    return true;
}

// Run the actuators on the newest state: the command to send.
inline MotorCommand motor_command(MPPILocomotionPD& mppi, const RobotState& state,
                                  const double robot_damping[NUM_JOINTS])
{
    double held_torque[NUM_JOINTS];   // for the log only: the motor computes its own
    mppi.actuate(state, held_torque);

    const TaskConfig& task = mppi.task_ref();
    MotorCommand cmd;
    for (int j = 0; j < NUM_JOINTS; ++j) {
        cmd.q[j]  = mppi.q_des_filt()[j];
        cmd.kp[j] = task.pd.kp[j];
        cmd.kd[j] = motor_kd(task, robot_damping, j);
    }
    return cmd;
}

}  // namespace pd
