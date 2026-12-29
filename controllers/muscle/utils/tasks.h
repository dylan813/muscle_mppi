#pragma once

#include <string>
#include <vector>

#include "../../common/muscle_params.h"
#include "../../common/task_config.h"

// Default task file for every muscle-variant binary (absolute, see common/task_config.h).
inline const std::string kDefaultTasksYaml = repo_path("controllers/muscle/utils/tasks.yaml");

// Where the policy runs: on the CPU (one core), or on the GPU through ONNX
// Runtime's CUDA provider, leaving the cores to the rollouts.
enum class PolicyDevice { Cpu, Cuda };

// Learned policy (learning/) whose plans join MPPI's samples every update(),
// from the task's optional `policy:` block. Without the block, path is empty
// and there is no policy.
struct PolicyParams {
    std::string  path;                          // ONNX file (learning/policy.py: export_onnx), absolute
    int          num_samples = 0;               // policy samples per update, on top of n_samples
    double       warm_start  = 0.0;             // in [0, 1]; 0 flows from noise alone, as gpc trains
    PolicyDevice device      = PolicyDevice::Cpu;
};

// Shared task fields (model_path, phases, sampling, …) come from TaskConfigBase
// (common/task_config.h); this adds the muscle variant's own parameters.
struct TaskConfig : TaskConfigBase {
    MuscleParams muscle;
    PolicyParams policy;
};

TaskConfig load_task(const std::string& task_name,
                     const std::string& yaml_path = kDefaultTasksYaml);
