#pragma once

// The muscle variant's policy observation y: the terms both variants share
// (common/flow_policy.h), then the actuator state every rollout starts from.
//
//   index  term                                              count
//   0–35   build_base_observation()                          36
//   36–59  muscle activations, interleaved as act[]          24

#include "../utils/tasks.h"
#include "../../common/flow_policy.h"

namespace muscle {

static constexpr int OBS_ACT = OBS_BASE_DIM;
static constexpr int OBS_DIM = OBS_ACT + NUM_MUSCLES;

// act: muscle activations in hill_compute_torques' layout,
// [agonist_j0, antagonist_j0, agonist_j1, ...].
inline void build_observation(const RobotState& state, const double act[NUM_MUSCLES],
                              const double goal_pos[3], double y[OBS_DIM])
{
    build_base_observation(state, goal_pos, y);
    for (int m = 0; m < NUM_MUSCLES; ++m) y[OBS_ACT + m] = act[m];
}

}  // namespace muscle
