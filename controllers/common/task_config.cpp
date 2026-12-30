#include "task_config.h"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>


void load_doubles(const YAML::Node& node, double* dst, int n, const std::string& field)
{
    if (!node || !node.IsSequence() || static_cast<int>(node.size()) != n)
        throw std::runtime_error("Field '" + field + "': expected sequence of length "
                                 + std::to_string(n));
    for (int i = 0; i < n; ++i)
        dst[i] = node[i].as<double>();
}

YAML::Node load_task_node(const std::string& task_name, const std::string& yaml_path)
{
    YAML::Node root;
    try {
        root = YAML::LoadFile(yaml_path);
    } catch (const YAML::Exception& e) {
        throw std::runtime_error("load_task: cannot parse '" + yaml_path + "': " + e.what());
    }

    if (!root[task_name])
        throw std::runtime_error("load_task: task '" + task_name
                                 + "' not found in " + yaml_path);

    return root[task_name];
}

// Optional `motor:` block (MotorParams). Unknown keys throw, so a typo can't
// silently run the joints without the motor.
static void load_motor(const YAML::Node& node, double dt, MotorParams& motor)
{
    motor.physics_dt = dt;
    if (!node) return;

    for (const auto& kv : node) {
        const std::string key = kv.first.as<std::string>();
        if (key != "driver_kd" && key != "physics_dt" && key != "damping")
            throw std::runtime_error("Field 'motor': unknown key '" + key
                                     + "' (expected driver_kd, physics_dt, damping)");
    }

    if (node["driver_kd"])
        load_doubles(node["driver_kd"], motor.driver_kd, NUM_JOINTS, "motor.driver_kd");

    if (node["physics_dt"]) {
        const double physics_dt = node["physics_dt"].as<double>();
        const double ratio      = dt / physics_dt;
        motor.substeps = static_cast<int>(std::lround(ratio));
        if (!(physics_dt > 0.0) || motor.substeps < 1 || std::abs(ratio - motor.substeps) > 1e-9)
            throw std::runtime_error("Field 'motor.physics_dt': expected dt divided by a whole number of steps, got "
                                     + std::to_string(physics_dt));
        motor.physics_dt = dt / motor.substeps;
    }

    if (node["damping"]) {
        const std::string damping = node["damping"].as<std::string>();
        if      (damping == "explicit") motor.damping = MotorDamping::Explicit;
        else if (damping == "implicit") motor.damping = MotorDamping::Implicit;
        else throw std::runtime_error("Field 'motor.damping': expected explicit or implicit, got '" + damping + "'");
    }
}

// `seconds` as a whole number of control steps of dt; throws naming `field` otherwise.
static int control_steps(double seconds, double dt, const std::string& field)
{
    const double ratio = seconds / dt;
    const int    steps = static_cast<int>(std::lround(ratio));
    if (!(seconds > 0.0) || steps < 1 || std::abs(ratio - steps) > 1e-9)
        throw std::runtime_error("Field '" + field + "': expected a whole number of control steps (dt), got "
                                 + std::to_string(seconds));
    return steps;
}

// Optional `push:` block (PushParams). Each type takes its own keys, all
// required; unknown keys and the other type's keys throw, as for `motor:`.
static std::optional<PushParams> load_push(const YAML::Node& node, double dt)
{
    if (!node) return std::nullopt;

    PushParams push;
    const std::string type = node["type"] ? node["type"].as<std::string>() : "";
    if      (type == "horizontal_kick") push.type = PushType::HorizontalKick;
    else if (type == "down_force")      push.type = PushType::DownForce;
    else throw std::runtime_error("Field 'push.type': expected horizontal_kick or down_force, got '" + type + "'");

    const std::vector<std::string> keys = push.type == PushType::HorizontalKick
        ? std::vector<std::string>{"type", "interval", "max_vel_xy"}
        : std::vector<std::string>{"type", "interval", "max_force", "duration", "radius"};
    std::string expected;
    for (const std::string& key : keys) expected += (expected.empty() ? "" : ", ") + key;

    for (const auto& kv : node) {
        const std::string key = kv.first.as<std::string>();
        if (std::find(keys.begin(), keys.end(), key) == keys.end())
            throw std::runtime_error("Field 'push': unknown key '" + key + "' for " + type + " (expected " + expected + ")");
    }
    for (const std::string& key : keys)
        if (!node[key]) throw std::runtime_error("Field 'push." + key + "': required for " + type);

    push.interval = node["interval"].as<double>();
    push.steps    = control_steps(push.interval, dt, "push.interval");

    if (push.type == PushType::HorizontalKick) {
        push.max_vel_xy = node["max_vel_xy"].as<double>();
        if (!(push.max_vel_xy > 0.0))
            throw std::runtime_error("Field 'push.max_vel_xy': expected > 0");
        return push;
    }

    push.max_force = node["max_force"].as<double>();
    if (!(push.max_force > 0.0))
        throw std::runtime_error("Field 'push.max_force': expected > 0");

    push.duration   = node["duration"].as<double>();
    push.hold_steps = control_steps(push.duration, dt, "push.duration");
    if (push.hold_steps >= push.steps)
        throw std::runtime_error("Field 'push.duration': expected shorter than push.interval");

    push.radius = node["radius"].as<double>();
    if (!(push.radius >= 0.0))
        throw std::runtime_error("Field 'push.radius': expected >= 0");

    return push;
}

// Optional `policy:` block (PolicyParams). Every key is required and unknown
// keys throw. The policy outputs the plan's knots, so it needs cubic sampling.
static PolicyParams load_policy(const YAML::Node& node, const std::string& sample_type)
{
    PolicyParams policy;
    if (!node) return policy;

    for (const auto& kv : node) {
        const std::string key = kv.first.as<std::string>();
        if (key != "path" && key != "num_samples" && key != "warm_start" && key != "device")
            throw std::runtime_error("Field 'policy': unknown key '" + key
                                     + "' (expected path, num_samples, warm_start, device)");
    }
    for (const char* key : {"path", "num_samples", "warm_start", "device"})
        if (!node[key]) throw std::runtime_error(std::string("Field 'policy.") + key + "': required");

    policy.path        = repo_path(node["path"].as<std::string>());
    policy.num_samples = node["num_samples"].as<int>();
    policy.warm_start  = node["warm_start"].as<double>();

    const std::string device = node["device"].as<std::string>();
    if      (device == "cpu")  policy.device = PolicyDevice::Cpu;
    else if (device == "cuda") policy.device = PolicyDevice::Cuda;
    else throw std::runtime_error("Field 'policy.device': expected cpu or cuda, got '" + device + "'");

    if (policy.num_samples < 1)
        throw std::runtime_error("Field 'policy.num_samples': expected at least 1, got "
                                 + std::to_string(policy.num_samples));
    if (!(policy.warm_start >= 0.0 && policy.warm_start <= 1.0))
        throw std::runtime_error("Field 'policy.warm_start': expected a value in [0, 1], got "
                                 + std::to_string(policy.warm_start));
    if (sample_type != "cubic")
        throw std::runtime_error("Field 'policy': needs sample_type cubic (it outputs the plan's knots), got '"
                                 + sample_type + "'");
    return policy;
}

static TaskEnd load_end_on(const YAML::Node& node)
{
    if (!node) return TaskEnd::Success;

    const std::string end_on = node.as<std::string>();
    if (end_on == "success")  return TaskEnd::Success;
    if (end_on == "duration") return TaskEnd::Duration;
    throw std::runtime_error("Field 'end_on': expected success or duration, got '" + end_on + "'");
}

void load_task_base(const YAML::Node& t, TaskConfigBase& cfg)
{
    cfg.model_path    = repo_path(t["model_path"].as<std::string>());
    cfg.n_samples     = t["n_samples"].as<int>();
    cfg.horizon       = t["horizon"].as<int>();
    cfg.lambda        = t["lambda"].as<double>();
    cfg.dt            = t["dt"].as<double>();
    cfg.sample_type   = t["sample_type"] ? t["sample_type"].as<std::string>() : "normal";
    cfg.n_knots       = t["n_knots"]     ? t["n_knots"].as<int>()             : 4;
    cfg.num_threads   = t["num_threads"] ? t["num_threads"].as<int>()        : 0;
    cfg.sim_duration  = t["sim_duration"] ? t["sim_duration"].as<double>()   : 10.0;
    cfg.end_on        = load_end_on(t["end_on"]);
    cfg.spawn_height_offset =
        t["spawn_height_offset"] ? t["spawn_height_offset"].as<double>()    : 0.0;

    // noise_sigma_act is renamed noise_sigma. Loading skips unknown keys, so
    // the old one would otherwise leave the noise at 0.
    if (t["noise_sigma_act"])
        throw std::runtime_error("Field 'noise_sigma_act' is renamed noise_sigma");
    if (t["noise_sigma"])
        load_doubles(t["noise_sigma"], cfg.noise_sigma, NUM_JOINTS, "noise_sigma");

    load_motor(t["motor"], cfg.dt, cfg.motor);
    cfg.push = load_push(t["push"], cfg.dt);

    cfg.policy = load_policy(t["policy"], cfg.sample_type);
    if (cfg.n_samples < 0 || cfg.n_samples + cfg.policy.num_samples < 1)
        throw std::runtime_error("n_samples (" + std::to_string(cfg.n_samples) + ") plus policy.num_samples ("
                                 + std::to_string(cfg.policy.num_samples) + ") must be at least 1");

    if (t["phases"]) {
        const YAML::Node& phases = t["phases"];
        if (!phases.IsSequence())
            throw std::runtime_error("Field 'phases': expected a sequence");
        for (const auto& p : phases) {
            TaskPhase phase;
            load_doubles(p["goal_pos"], phase.goal_pos, 3, "phases[].goal_pos");
            if (p["cmd_vel"])
                load_doubles(p["cmd_vel"], phase.cmd_vel, 2, "phases[].cmd_vel");
            phase.desired_gait = p["desired_gait"] ? p["desired_gait"].as<std::string>() : "";
            phase.gait_path    = p["gait_path"]    ? repo_path(p["gait_path"].as<std::string>()) : "";
            if (phase.desired_gait.empty() && phase.gait_path.empty())
                throw std::runtime_error("phases[]: needs desired_gait or gait_path");
            phase.goal_thresh  = p["goal_thresh"]  ? p["goal_thresh"].as<double>()  : 0.2;
            phase.waiting_time = p["waiting_time"] ? p["waiting_time"].as<int>()    : 0;
            if (p["noise_sigma_act"])
                throw std::runtime_error("Field 'phases[].noise_sigma_act' is renamed noise_sigma");
            if (p["noise_sigma"]) {
                load_doubles(p["noise_sigma"], phase.noise_sigma, NUM_JOINTS, "phases[].noise_sigma");
                phase.has_noise_sigma = true;
            }
            cfg.phases.push_back(std::move(phase));
        }
    }
}
