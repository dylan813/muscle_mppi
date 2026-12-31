#pragma once

// The muscle variant's motor command, for controller.cpp and the library
// (../robot_mppi.h): actuate()'s ctrl as torque and motor_damping() as kd, so
// the motor applies ctrl − kd·q̇ at its own rate with its current velocity: the
// damping sync_sim_controller adds to MuJoCo's joint damping instead (run_sim()
// in ../common/harness.h). The joint's physical damping (kd_sim) is the robot's
// own and is not sent.

#include <cmath>
#include <cstdio>

#include "control/mppi_locomotion.h"
#include "../common/motor_command.h"

namespace muscle {

// kd_sim must be the robot's own joint damping: commands can't change it. Prints why not.
inline bool damping_supported(const MPPILocomotion& mppi, const double robot_damping[NUM_JOINTS])
{
    const double* kd_sim = mppi.task_ref().muscle.kd_sim;
    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (std::abs(robot_damping[j] - kd_sim[j]) <= 1e-12) continue;
        fprintf(stderr, "muscle.kd_sim[%d] is %g but the model's joint damping is %g; "
                        "commands can't change the robot's own damping.\n",
                j, kd_sim[j], robot_damping[j]);
        return false;
    }
    return true;
}

// Run the actuators on the newest state: the command to send.
inline MotorCommand motor_command(MPPILocomotion& mppi, const RobotState& state)
{
    double tau[NUM_JOINTS], kd[NUM_JOINTS];
    mppi.actuate(state, tau);
    for (int j = 0; j < NUM_JOINTS; ++j) kd[j] = mppi.motor_damping(j);
    return torque_command(tau, kd);
}

}  // namespace muscle
