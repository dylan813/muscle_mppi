#include "tasks.h"

#include <yaml-cpp/yaml.h>
#include <stdexcept>
#include <string>

#include "../../common/task_config.h"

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

    // Optional `policy:` block (PolicyParams). Every key is required and
    // unknown keys throw. The policy outputs the plan's knots, so it needs
    // cubic sampling.
    if (const YAML::Node& p = t["policy"]) {
        for (const auto& kv : p) {
            const std::string key = kv.first.as<std::string>();
            if (key != "path" && key != "num_samples" && key != "warm_start" && key != "device")
                throw std::runtime_error("Task '" + task_name + "': unknown policy key '" + key
                                         + "' (expected path, num_samples, warm_start, device)");
        }
        for (const char* key : {"path", "num_samples", "warm_start", "device"})
            if (!p[key])
                throw std::runtime_error("Task '" + task_name + "': policy needs '" + key + "'");

        cfg.policy.path        = repo_path(p["path"].as<std::string>());
        cfg.policy.num_samples = p["num_samples"].as<int>();
        cfg.policy.warm_start  = p["warm_start"].as<double>();

        const std::string device = p["device"].as<std::string>();
        if      (device == "cpu")  cfg.policy.device = PolicyDevice::Cpu;
        else if (device == "cuda") cfg.policy.device = PolicyDevice::Cuda;
        else throw std::runtime_error("Field 'policy.device': expected cpu or cuda, got '" + device + "'");

        if (cfg.policy.num_samples < 1)
            throw std::runtime_error("Field 'policy.num_samples': expected at least 1, got "
                                     + std::to_string(cfg.policy.num_samples));
        if (!(cfg.policy.warm_start >= 0.0 && cfg.policy.warm_start <= 1.0))
            throw std::runtime_error("Field 'policy.warm_start': expected a value in [0, 1], got "
                                     + std::to_string(cfg.policy.warm_start));
        if (cfg.sample_type != "cubic")
            throw std::runtime_error("Task '" + task_name + "': policy needs sample_type cubic "
                                     "(it outputs the plan's knots), got '" + cfg.sample_type + "'");
    }

    if (cfg.n_samples < 0 || cfg.n_samples + cfg.policy.num_samples < 1)
        throw std::runtime_error("Task '" + task_name + "': n_samples (" + std::to_string(cfg.n_samples)
                                 + ") plus policy.num_samples (" + std::to_string(cfg.policy.num_samples)
                                 + ") must be at least 1");

    return cfg;
}
