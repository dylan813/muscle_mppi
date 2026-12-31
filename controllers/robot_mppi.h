#pragma once

// Library interface (libmuscle_mppi) for running either variant's MPPI from
// another robot stack, e.g. quad-sdk's robot_driver. It needs neither Unitree
// DDS nor MuJoCo's headers.
//
//   auto mppi = make_robot_mppi(Actuation::PD, "walk", "", CostType::Joint);
//   every task().dt:  mppi->plan(state);
//                     send(mppi->command(newest_state));
//
// Joints are ordered FR, FL, RR, RL × hip, thigh, calf. RobotState: position
// and linear velocity of the trunk origin in the world frame, orientation as
// w, x, y, z, angular velocity in the trunk frame.

#include <memory>
#include <string>

#include "common/motor_command.h"
#include "common/task_config.h"

enum class Actuation { Muscle, PD };

// Not thread-safe: call plan() and command() from one thread.
class RobotMPPI {
public:
    virtual ~RobotMPPI() = default;

    // One control step's solve from `state`, a valid reading.
    virtual void plan(const RobotState& state) = 0;

    // The command for that step, from the newest state. Call once per plan():
    // it advances the actuators by one step.
    virtual MotorCommand command(const RobotState& newest) = 0;

    // The final phase was reached and held.
    virtual bool task_success() const = 0;

    virtual const TaskConfigBase& task() const = 0;
};

// Task `task_name` of yaml_path (empty: the variant's own task file). Throws if
// the task can't be loaded or can't run in real time.
__attribute__((visibility("default")))
std::unique_ptr<RobotMPPI> make_robot_mppi(Actuation actuation, const std::string& task_name,
                                           const std::string& yaml_path, CostType cost);
