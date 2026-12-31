#pragma once

// What a controller sends the robot's motors, whatever carries it: Unitree DDS
// (realtime.h) or another robot stack through the library (../robot_mppi.h).

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "task_config.h"

// Position target that switches a motor's position loop off (unitree_sdk2's Go2 examples).
inline constexpr double kPosStopF = 2.146E+9f;

// One command for the joints: each motor applies tau + kp·(q − q_now) − kd·q̇ at
// its own rate, with its current position and velocity, until the next one.
struct MotorCommand {
    double q[NUM_JOINTS]   = {};   // position target (rad); kPosStopF to track none
    double kp[NUM_JOINTS]  = {};
    double kd[NUM_JOINTS]  = {};
    double tau[NUM_JOINTS] = {};
};

// Torques with damping and no position target.
inline MotorCommand torque_command(const double tau[NUM_JOINTS], const double kd[NUM_JOINTS])
{
    MotorCommand cmd;
    std::fill(cmd.q, cmd.q + NUM_JOINTS, kPosStopF);
    std::copy(tau, tau + NUM_JOINTS, cmd.tau);
    std::copy(kd, kd + NUM_JOINTS, cmd.kd);
    return cmd;
}

// Position targets with one pair of gains.
inline MotorCommand position_command(const double q[NUM_JOINTS], double kp, double kd)
{
    MotorCommand cmd;
    std::copy(q, q + NUM_JOINTS, cmd.q);
    std::fill(cmd.kp, cmd.kp + NUM_JOINTS, kp);
    std::fill(cmd.kd, cmd.kd + NUM_JOINTS, kd);
    return cmd;
}

// Whether a robot running in real time can run the task as run_sim() does; prints why not.
inline bool supported(const TaskConfigBase& task)
{
    bool ok = true;

    if (task.motor.substeps != 1) {
        fprintf(stderr, "motor.substeps is %d; the real-time controller runs one physics step per control step.\n",
                task.motor.substeps);
        ok = false;
    }
    if (task.push) {
        fprintf(stderr, "The task has a push: block; pushes act on the simulator's state, which the controller can't reach.\n");
        ok = false;
    }
    const double dt_ms = task.dt * 1000.0;
    if (std::abs(dt_ms - std::round(dt_ms)) > 1e-9) {
        fprintf(stderr, "dt %.6g s is not whole milliseconds, the robot clock's unit.\n", task.dt);
        ok = false;
    }

    return ok;
}
