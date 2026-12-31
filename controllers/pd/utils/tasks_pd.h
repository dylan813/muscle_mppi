#pragma once

#include <string>
#include <vector>

#include "../../common/task_config.h"

namespace pd {

// Default task file for every PD-variant binary (absolute, see common/task_config.h).
inline const std::string kDefaultTasksPdYaml = repo_path("controllers/pd/utils/tasks_pd.yaml");

// Direct joint-space PD gains — replaces MuscleParams in the muscle-actuated
// variant (see MuscleParams, common/muscle.h). tau[j] = kp[j]*(q_des[j]-q[j])
// - kd[j]*dq[j], matching RTWholeBodyMPPI's actuator-level PD law.
struct PDParams {
    double kp[NUM_JOINTS] = {};
    double kd[NUM_JOINTS] = {};

    // MuJoCo joint damping applied to the sim (model_->dof_damping), matching
    // RTWholeBodyMPPI's go1_mppi.xml default class (2.0, overridden to 1.0 for
    // the abduction/hip-roll joints) — go2.xml's own default (0.1 for every
    // joint) is far lighter, since it was tuned for the muscle-actuated
    // variant's kd_sim instead. Left at go2.xml's default this under-damps
    // the stiff kp=55 PD law and shows up as visible bouncing/jitter.
    double joint_damping[NUM_JOINTS] = {};

    // Activation dynamics on the joint targets, set from the task's optional
    // `activation_dynamics:` block (absent = plain PD). The PD law then acts on
    // q_des passed through the muscle variant's activation filter
    // (common/muscle.h):
    //   q_filt += alpha * (q_des - q_filt),   alpha = act_bandwidth * dt.
    bool   activation_dynamics = false;
    double act_bandwidth       = 0.0;   // filter rate (1/s); time constant 1/act_bandwidth
};

// Shared task fields (model_path, phases, sampling, …) come from TaskConfigBase
// (common/task_config.h); this adds the PD variant's own parameters.
struct TaskConfig : TaskConfigBase {
    PDParams     pd;

    // Joint targets the planner's initial q_des trajectory is filled with
    // (MPPILocomotionPD's constructor). PD-only: the muscle variant warm-starts
    // from the settled stand-up instead (settle_standing(), common/harness.h).
    double       nominal_pose[NUM_JOINTS] = {};
};

TaskConfig load_task(const std::string& task_name,
                     const std::string& yaml_path = kDefaultTasksPdYaml);

}  // namespace pd
