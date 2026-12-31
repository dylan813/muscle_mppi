#pragma once

#include <string>
#include <vector>

#include "../../common/muscle.h"
#include "../../common/task_config.h"

namespace muscle {

// Default task file for every muscle-variant binary (absolute, see common/task_config.h).
inline const std::string kDefaultTasksYaml = repo_path("controllers/muscle/utils/tasks.yaml");

// Shared task fields (model_path, phases, sampling, …) come from TaskConfigBase
// (common/task_config.h); this adds the muscle variant's own parameters.
struct TaskConfig : TaskConfigBase {
    MuscleParams muscle;
};

TaskConfig load_task(const std::string& task_name,
                     const std::string& yaml_path = kDefaultTasksYaml);

}  // namespace muscle
