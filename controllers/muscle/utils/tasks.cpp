#include "tasks.h"

#include <yaml-cpp/yaml.h>
#include <stdexcept>
#include <string>

#include "../../common/task_config.h"

namespace muscle {

TaskConfig load_task(const std::string& task_name, const std::string& yaml_path)
{
    const YAML::Node t = load_task_node(task_name, yaml_path);
    TaskConfig cfg;
    load_task_base(t, cfg);

    if (t["posture_bias"] || t["posture_FL1"] || t["posture_FL2"]
        || (t["cost"] && t["cost"]["gait_stiffness"]) || t["stiffness"] || t["nominal_pose"]
        || t["height_target"])
        throw std::runtime_error("Task '" + task_name + "': posture_bias/posture_FL1/posture_FL2, "
                                 "cost.gait_stiffness, a task-level 'stiffness', nominal_pose and "
                                 "height_target are no longer used — the warm start is computed "
                                 "at startup from the settled stand-up, the co-contraction level "
                                 "is muscle.stiffness and the height target is each phase's "
                                 "goal_pos z. Update " + yaml_path);

    if (t["cost"])
        throw std::runtime_error("Task '" + task_name + "': 'cost' is split into 'cost_activation' "
                                 "(gait_ref_weights renamed activation) and 'cost_joint', "
                                 "picked with --cost. Update " + yaml_path);

    cfg.muscle = load_muscle_params(t, task_name);

    return cfg;
}

}  // namespace muscle
