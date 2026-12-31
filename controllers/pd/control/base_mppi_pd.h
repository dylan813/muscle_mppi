#pragma once

#include <mujoco/mujoco.h>
#include <vector>
#include <random>
#include <string>
#include <algorithm>
#include "../utils/tasks_pd.h"
#include "../../common/control_utils.h"   // unitree_pd_torque

namespace pd {

// PD-actuated variant of BaseMPPI: action space is one desired joint position
// per joint (NUM_JOINTS-wide), not an interleaved antagonistic muscle pair
// (NUM_MUSCLES-wide). See muscle/control/base_mppi.h for the muscle-actuated original.
class BaseMPPIPD {
public:
    explicit BaseMPPIPD(const TaskConfig& task);
    virtual ~BaseMPPIPD();

    // Cubic sampling's plans (sample_type "cubic") are set by their values at
    // the knot steps (knot_x_). Layouts: knots [n_knots × NUM_JOINTS] as
    // [k * NUM_JOINTS + j]; plan [horizon × NUM_JOINTS] as [t * NUM_JOINTS + j].
    //   plan_from_knots()  per joint, the not-a-knot cubic through the knot
    //                      values, clamped to [action_lo_, action_hi_]: how
    //                      sample_actions_cubic() builds each sample from its noisy knots
    //   knots_from_plan()  the plan's values at the knot steps
    // Both throw for any other sample_type.
    void plan_from_knots(const double* knots, double* plan) const;
    void knots_from_plan(const double* plan, double* knots) const;

    // Recording of each update's MPPI samples (pd_sync_sim_controller --samples), off until
    // record_samples() (cubic sampling only; throws otherwise). After each update():
    //   sample_center()  [n_knots × NUM_JOINTS], trajectory_ at the knot steps the samples were drawn around
    //   sample_noise()   [n_samples × n_knots × NUM_JOINTS] as [(s * n_knots + k) * NUM_JOINTS + j],
    //                    the noise sample_actions_cubic() added at each knot
    //   sample_costs()   MPPI's cost of each sample, the first n_samples entries
    void record_samples();
    const std::vector<double>& sample_center() const { return sample_center_; }
    const std::vector<double>& sample_noise()  const { return sample_noise_; }
    const double*              sample_costs()  const { return costs_.data(); }

protected:
    // MPPI's cost of sample s (row s of actions_), rolled out from what the
    // update in progress plans from, which the subclass holds.
    virtual double rollout(int s) = 0;

    // Fills actions_[s][t][j], s < n_samples, with this iteration's per-sample, per-timestep
    // desired joint positions — already clamped to [action_lo_, action_hi_],
    // ready to use directly for both rollout and the weighted-average update
    // (mirrors RTWholeBodyMPPI's perturb_action(), which returns this same
    // "already resolved" actions array rather than a separate noise buffer —
    // see sample_actions_cubic()'s comment for why this distinction matters).
    void sample_actions();
    void sample_actions_cubic();
    void set_mj_state(mjData* d, const RobotState& state);

    // Samples per update: MPPI's n_samples, then the policy's num_samples
    // (task_.policy), as gpc's PolicyAugmentedController appends them.
    int total_samples() const { return task_.n_samples + task_.policy.num_samples; }

    TaskConfig task_;

    mjModel*             model_ = nullptr;
    std::vector<mjData*> data_;        // [total_samples() + 1]: rollout slots + prediction

    std::vector<double> trajectory_;
    std::vector<double> actions_;      // [total_samples() × horizon × NUM_JOINTS]
    std::vector<double> costs_;        // [total_samples()]

    // Knot timesteps (0..horizon-1) used by sample_actions_cubic() when
    // task_.sample_type == "cubic". Built once in the constructor.
    std::vector<double> knot_x_;

    bool                recording_ = false;          // record_samples()
    std::vector<double> sample_center_, sample_noise_;

    // Per-joint clamp bounds used by sample_actions() and MPPILocomotionPD::update().
    // Set from model_->jnt_range
    // in the constructor (see base_mppi_pd.cpp) — desired joint positions must
    // stay within the robot's actual joint limits.
    double action_lo_[NUM_JOINTS] = {};
    double action_hi_[NUM_JOINTS] = {};

    // Actuator → MuJoCo DOF addresses (built from the model — no hardcoded mapping)
    int  act_qpos_adr_[NUM_JOINTS] = {};
    int  act_qvel_adr_[NUM_JOINTS] = {};
    bool has_freejoint_ = false;

    std::mt19937 rng_;
    std::normal_distribution<double> normal_{0.0, 1.0};
};

}  // namespace pd
