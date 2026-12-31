#include "robot_mppi.h"

#include <algorithm>
#include <stdexcept>

#include <mujoco/mujoco.h>

#include "common/control_utils.h"   // load_planner_model
#include "common/harness.h"         // joint_addresses
#include "muscle/motor_command.h"
#include "pd/motor_command_pd.h"

namespace {

// The robot's own joint damping: the task model's, before the controller changes its copy.
struct JointDamping {
    double values[NUM_JOINTS];

    explicit JointDamping(const std::string& model_path)
    {
        mjModel* m = load_planner_model(model_path);
        int qa[NUM_JOINTS], qv[NUM_JOINTS];
        joint_addresses(m, qa, qv);
        for (int j = 0; j < NUM_JOINTS; ++j) values[j] = m->dof_damping[qv[j]];
        mj_deleteModel(m);
    }
};

void require_supported(bool task_ok, bool damping_ok, const std::string& task_name)
{
    if (task_ok && damping_ok) return;
    throw std::runtime_error("Task '" + task_name + "' can't run in real time (reason on stderr)");
}

class MuscleMPPI : public RobotMPPI {
public:
    MuscleMPPI(const std::string& task_name, const std::string& yaml_path, CostType cost)
        : mppi_(task_name, yaml_path, cost)
    {
        const JointDamping robot(mppi_.task_ref().model_path);
        require_supported(supported(mppi_.task_ref()), muscle::damping_supported(mppi_, robot.values), task_name);
    }

    void plan(const RobotState& state) override
    {
        mppi_.advance_phase(state);
        mppi_.update(state);
    }

    MotorCommand command(const RobotState& newest) override { return muscle::motor_command(mppi_, newest); }

    bool task_success() const override { return mppi_.task_success(); }

    const TaskConfigBase& task() const override { return mppi_.task_ref(); }

private:
    muscle::MPPILocomotion mppi_;
};

class PDMPPI : public RobotMPPI {
public:
    PDMPPI(const std::string& task_name, const std::string& yaml_path, CostType cost)
        : mppi_(task_name, yaml_path, cost), robot_(mppi_.task_ref().model_path)
    {
        require_supported(supported(mppi_.task_ref()), pd::damping_supported(mppi_, robot_.values), task_name);
    }

    void plan(const RobotState& state) override
    {
        mppi_.advance_phase(state);
        mppi_.update(state);
    }

    MotorCommand command(const RobotState& newest) override
    {
        return pd::motor_command(mppi_, newest, robot_.values);
    }

    bool task_success() const override { return mppi_.task_success(); }

    const TaskConfigBase& task() const override { return mppi_.task_ref(); }

private:
    pd::MPPILocomotionPD mppi_;
    JointDamping         robot_;
};

}  // namespace

std::unique_ptr<RobotMPPI> make_robot_mppi(Actuation actuation, const std::string& task_name,
                                           const std::string& yaml_path, CostType cost)
{
    if (actuation == Actuation::Muscle)
        return std::make_unique<MuscleMPPI>(task_name, yaml_path.empty() ? muscle::kDefaultTasksYaml : yaml_path, cost);
    return std::make_unique<PDMPPI>(task_name, yaml_path.empty() ? pd::kDefaultTasksPdYaml : yaml_path, cost);
}
