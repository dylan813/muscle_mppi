#include "muscle_params.h"

#include <stdexcept>
#include <yaml-cpp/yaml.h>

MuscleParams load_muscle_params(const YAML::Node& task, const std::string& task_name)
{
    MuscleParams p;

    const YAML::Node& m = task["muscle"];
    p.act_bandwidth = m["act_bandwidth"].as<double>();
    load_doubles(m["peak_force"], p.peak_force,  NUM_JOINTS, "peak_force");
    load_doubles(m["lce_min"],    p.lce_min,     NUM_JOINTS, "lce_min");
    load_doubles(m["lce_max"],    p.lce_max,     NUM_JOINTS, "lce_max");
    load_doubles(m["phi_min"],    p.phi_min,     NUM_JOINTS, "phi_min");
    load_doubles(m["phi_max"],    p.phi_max,     NUM_JOINTS, "phi_max");
    load_doubles(m["vmax"],       p.vmax,        NUM_JOINTS, "vmax");
    load_doubles(m["FVmax"],      p.FVmax,       NUM_JOINTS, "FVmax");
    load_doubles(m["pFLmax"],     p.pFLmax,      NUM_JOINTS, "pFLmax");
    load_doubles(m["kd_sim"],     p.kd_sim,      NUM_JOINTS, "kd_sim");

    p.stiffness = m["stiffness"] ? m["stiffness"].as<double>() : 0.75;
    if (!(p.stiffness >= 0.0 && p.stiffness <= 1.0))
        throw std::runtime_error("Field 'muscle.stiffness': expected a value in [0, 1], got "
                                 + std::to_string(p.stiffness));

    // Ablation switches live at task level rather than inside `muscle:`, so one
    // task can be switched without touching the shared *default_muscle_quad
    // anchor (yaml-cpp has no merge keys, <<:). Each is optional and defaults to
    // true; run_breakdown.sh writes this block into per-condition YAMLs.
    // Unknown keys throw, so a typo can't silently run the full model.
    if (const YAML::Node& a = task["ablation"]) {
        for (const auto& kv : a) {
            const std::string key = kv.first.as<std::string>();
            if (key != "activation_dynamics" && key != "use_fl" && key != "use_fv" && key != "use_passive")
                throw std::runtime_error("Task '" + task_name + "': unknown ablation key '" + key
                                         + "' (expected activation_dynamics, use_fl, use_fv, use_passive)");
        }
        auto flag = [&a](const char* key, bool& dst) { if (a[key]) dst = a[key].as<bool>(); };
        flag("activation_dynamics", p.activation_dynamics);
        flag("use_fl",              p.use_fl);
        flag("use_fv",              p.use_fv);
        flag("use_passive",         p.use_passive);
    }

    return p;
}
