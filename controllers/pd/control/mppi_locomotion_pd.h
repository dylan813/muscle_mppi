#pragma once

#include <future>
#include <limits>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "base_mppi_pd.h"
#include "../../common/activation_cost.h"
#include "../../common/flow_policy.h"
#include "../../common/gait.h"
#include "../../common/motor.h"
#include "../../common/muscle.h"

namespace pd {

struct CostWeights {
    double pos_x       = 0.0;  // L1 world-frame x-position error
    double pos_y       = 0.0;  // L1 world-frame y-position error
    double pos_z       = 0.0;  // L1 z-position error (height)
    double orientation = 0.0;  // (1 - |q · q_ref|)^2 distance from the goal-facing quaternion
                                // (dynamic yaw+pitch toward the current goal, zero roll — see
                                // RolloutContextPD::goal_quat). Still
                                // penalizes roll/pitch deviation exactly as strictly as a fixed
                                // identity target would; only the yaw target becomes dynamic.
    double vel_x       = 0.0;  // body-frame x-velocity tracking (forward)
    double vel_y       = 0.0;  // body-frame y-velocity tracking (lateral)
    double vel_z       = 0.0;  // body-frame z-velocity tracking (vertical)
    double ang_vel     = 0.0;  // body-frame angular velocity damping (x, y, z equally)

    // Per-joint weights. YAML keys drop the _weights suffix;
    // gait_ref_weights' key is joint, control_effort_weights' key is torque.

    // CostType::Activation
    double activation_weights[NUM_JOINTS]    = {};  // per-joint activation tracking (common/activation_cost.h)

    // CostType::Joint
    double gait_ref_weights[NUM_JOINTS]      = {};  // per-joint gait joint-angle tracking (Q_diag[7:19])
    double joint_vel_weights[NUM_JOINTS]     = {};  // per-joint gait joint-velocity tracking (Q_diag[25:37])
    double control_effort_weights[NUM_JOINTS] = {}; // per-joint penalty on the PD-implied torque (R_diag)
};

// MPPI's cost split by term, each summed over the horizon: the PD mirror of
// muscle/control/mppi_locomotion.h's CostTerms, with PD's own terms. The other
// cost type's terms stay 0.
struct CostTermsPD {
    double pos        = 0.0;   // pos_x, pos_y, pos_z
    double orient     = 0.0;   // orientation
    double vel        = 0.0;   // vel_x, vel_y, vel_z
    double ang_vel    = 0.0;   // ang_vel
    double activation = 0.0;   // activation_weights
    double gait       = 0.0;   // gait_ref_weights (joint angles)
    double joint_vel  = 0.0;   // joint_vel_weights
    double effort     = 0.0;   // control_effort_weights
};

// The terms a cost type records, in the order of pd_cost_metrics' ScoreTerms
// reply. cost_term_values() gives them from a CostTermsPD.
inline std::vector<const char*> cost_term_names(CostType type)
{
    if (type == CostType::Activation) return {"pos", "orientation", "vel", "ang_vel", "activation"};
    return {"pos", "orientation", "vel", "ang_vel", "joint", "joint_vel", "torque"};
}

inline std::vector<double> cost_term_values(CostType type, const CostTermsPD& c)
{
    if (type == CostType::Activation) return {c.pos, c.orient, c.vel, c.ang_vel, c.activation};
    return {c.pos, c.orient, c.vel, c.ang_vel, c.gait, c.joint_vel, c.effort};
}

// One rollout's cost: total is MPPI's (1e6 when the sum isn't finite; valid is
// then false), terms the same sum split by term (non-finite when invalid). The
// total is summed in step_cost()'s order, so the terms match it only to rounding.
struct RolloutCostPD {
    double      total = 0.0;
    bool        valid = true;
    CostTermsPD terms;
};

// Everything a rollout reads besides the plan it scores: the state and
// filtered targets it starts from, and what step_cost() compares against.
// update() fills one per solve and rolls every sample out from it
// (solve_context()); score_plans() rolls plans out from any. The PD mirror of
// muscle/control/mppi_locomotion.h's RolloutContext. The gait references are
// the cost type's, built from phase and column by fill_gait_refs(): the other
// type's stay empty.
struct RolloutContextPD {
    RobotState          state;
    double              q_filt[NUM_JOINTS] = {};   // filtered joint targets (real_q_filt_ at the solve)

    // CostType::Activation
    std::vector<double> gait_ref;                  // horizon × NUM_MUSCLES; zeros without an active gait
    std::vector<double> gait_forces;               // horizon × NUM_FOOT_FORCES: gait_ref's planned stance forces

    // CostType::Joint
    std::vector<double> gait_ref_q;                // horizon × NUM_JOINTS; zeros without an active gait
    std::vector<double> gait_ref_dq;               // horizon × NUM_JOINTS; zeros without an active gait

    // Where the references start: the active phase's index and its gait
    // column at horizon step 0, the same column in both cost types' gait
    // tables. -1 for a task without phases.
    int                 phase  = -1;
    int                 column = -1;

    // Goal-facing orientation target: identity when close to the goal or
    // dwelling, otherwise R_z(yaw)*R_y(pitch) built from the direction to
    // command.goal_pos (mirrors RTWholeBodyMPPI's calculate_orientation_quaternion).
    double              goal_quat[4] = {1.0, 0.0, 0.0, 0.0};
    MotionCommand       command;                   // goal_pos, vx, vy
};

// Direct joint-space PD MPPI locomotion controller — the PD-actuated mirror of
// muscle/control/mppi_locomotion.h's muscle-actuated MPPILocomotion.
//
// Search space: q_des[j] per joint per horizon step (NUM_JOINTS × horizon),
// bounded by each joint's actual MJCF range (see BaseMPPIPD::action_lo_/hi_).
// tau[j] = kp[j]*(q_des[j]-q[j]) - kd[j]*dq[j] (RTWholeBodyMPPI's PD law),
// with no implicit smoothing from a muscle model. The kp term is computed here
// and the motor (common/motor.h) applies the kd term as its velocity feedback,
// in the rollouts and on the robot alike. If the task has an
// `activation_dynamics:` block, the PD law acts on q_des passed through the
// muscle variant's first-order activation filter instead (see real_q_filt_).
//
// Storage layout for trajectory_ (size horizon × NUM_JOINTS):
//   [t * NUM_JOINTS + j] = q_des[t][j]
//
// With the task's `policy:` block, a learned policy's plans join MPPI's
// samples in every update() (sample_policy()).
class MPPILocomotionPD : public BaseMPPIPD {
public:
    // Weights from the task's cost block for cost_type (cost_activation or
    // cost_joint); throws if the task has none. Loads only the gaits that cost tracks.
    MPPILocomotionPD(const std::string& task_name, const std::string& yaml_path, CostType cost_type);

    CostType cost_type() const { return cost_type_; }

    // Run one MPPI solve. Step 0 of the chosen plan becomes the joint target
    // actuate() holds until the next update().
    void update(const RobotState& state);

    // One physics step of the actuators (task_.motor.substeps per update()):
    // target filter and PD law from state, then the motor (common/motor.h).
    // ctrl: what to write to the robot's ctrl for this step.
    void actuate(const RobotState& state, double ctrl[NUM_JOINTS]);

    // Joint damping the sim adds to its physical damping for the motor
    // (Motor::implicit_damping()).
    double motor_damping(int j) const { return motor_.implicit_damping(j); }

    // Call once per control tick, before update(). Advances through the task's
    // phases (see PhaseSequencer::advance() in common/gait.h).
    void advance_phase(const RobotState& state) {
        if (std::visit([&state](auto& p) { return p.advance(state); }, phases_)) apply_phase_noise();
    }

    void set_command(const MotionCommand& cmd) {
        std::visit([&cmd](auto& p) { p.set_command(cmd); }, phases_);
    }
    const MotionCommand& command() const {
        return std::visit([](const auto& p) -> const MotionCommand& { return p.command(); }, phases_);
    }

    // True once the final phase's dwell gate has passed (see advance_phase()).
    bool task_success() const {
        return std::visit([](const auto& p) { return p.task_success(); }, phases_);
    }

    // Active gait's current column (GaitTable::column()); -1 for a task without phases.
    int gait_column() const {
        return std::visit([](const auto& p) { return p.active_gait() ? p.active_gait()->column() : -1; }, phases_);
    }

    const PDParams&    pd_params() const { return pd_; }
    const TaskConfig&  task_ref()  const { return task_; }
    // Commanded joint targets at the most recently issued command — the
    // PD-variant analogue of MPPILocomotion::activation().
    const double*       q_des()     const { return real_q_des_; }
    // Joint targets the PD law acted on at that command: q_des() after the
    // activation-dynamics filter (equal to q_des() when it's off).
    const double*       q_des_filt() const { return real_q_filt_; }
    // Motor command of the most recent actuate(): the PD torque, before the
    // torque limit — the PD-variant analogue of
    // MPPILocomotion::torque().
    const double*       torque()    const { return last_tau_; }
    // Torque the motor applied over the most recent actuate()'s step, given
    // `after`, the state that step ended at.
    void applied_torque(const RobotState& after, double tau[NUM_JOINTS]) const {
        motor_.applied(last_ctrl_, after.dq, tau);
    }

    // Analysis only (pd_sync_sim_controller --contexts, pd_cost_metrics); the
    // controller never reads them. All refer to the most recent update().
    //
    // What it rolled every sample out from.
    const RolloutContextPD& solve_context() const { return solve_; }
    // The plan it chose, horizon × NUM_JOINTS as [t * NUM_JOINTS + j]; step 0
    // is the target actuate() holds.
    const std::vector<double>& plan() const { return trajectory_; }
    // MPPI's cost of that plan, rolled out over the horizon from the state it
    // started from (as each sample was).
    double plan_cost();
    // Effective sample size of the softmin weights, 1/Σw²: 1 when one sample
    // decides the plan, the number of samples when all count equally.
    double ess() const { return ess_; }
    // Lowest cost among MPPI's samples and among the policy's (gpc's J_spc and
    // J_policy, gpc/training.py:86-95); NaN when that group has no samples.
    double mppi_min()   const { return mppi_min_; }
    double policy_min() const { return policy_min_; }
    // Share of the softmin weight on the policy's samples, in [0, 1]: how much
    // of the plan comes from them. NaN without a policy.
    double policy_weight() const { return policy_weight_; }
    // Observation the policy conditions on (common/flow_policy.h), at the
    // state it planned from. PD has no actuator state to add to the shared terms.
    void observation(double y[OBS_BASE_DIM]) const;
    // MPPI's cost of each of n plans (n × horizon × NUM_JOINTS, laid out as
    // plan()) into out[0..n), rolled out from c as update() rolls out its
    // samples, on OpenMP's threads. Leaves the controller as it was.
    void score_plans(const RolloutContextPD& c, const double* plans, int n, RolloutCostPD* out);

    // Fill c's gait references for this cost type from c.phase and c.column:
    // that phase's gait over the horizon from that column; zeros when c.column
    // is -1. Throws if the task has no such phase or the gait no such column.
    void fill_gait_refs(RolloutContextPD& c) const;

private:
    double rollout(int s) override;   // sample s, from solve_

    // The policy's samples, rows n_samples onward of actions_, made in two parts
    // so update() can make them while MPPI's own samples roll out (as the
    // muscle variant's):
    //   policy_inputs()  on update()'s thread, after the shift: observation()'s
    //                    y, the plan MPPI samples around for every sample, and
    //                    noise from rng_
    //   sample_policy()  the policy on those inputs, on its own thread
    void policy_inputs();
    void sample_policy();

    // costs_[s] = rollout(s) for every sample, on OpenMP's threads: MPPI's, then
    // the policy's once policy_samples (sample_policy()) is done. One loop, so
    // the policy's take threads MPPI's last ones leave idle.
    void roll_out(const std::future<void>& policy_samples);

    // Roll plan (horizon × NUM_JOINTS) out on d from c: MPPI's cost of it,
    // summed over the horizon.
    RolloutCostPD rollout_plan(mjData* d, const double* plan, const RolloutContextPD& c);

    // Cost of d's state against c, and step t of c's gait references (the cost
    // type's). q_des[NUM_JOINTS]: this step's commanded joint targets (the raw MPPI
    // action), used for RTWholeBodyMPPI's u_error control-effort term — which
    // recomputes the PD expression with its own cost-shaping gains rather than
    // reusing the actuator's applied torque. See step_cost()'s definition.
    // c: the goal, command and orientation target the step is scored against.
    // Returns the step's cost; adds each of its terms to terms.
    double step_cost(mjData* d, int t, const double q_des[NUM_JOINTS],
                     const RolloutContextPD& c, CostTermsPD& terms) const;

    // Trunk-origin position (world frame) and trunk linear velocity
    // (body-frame axes), matching RTWholeBodyMPPI's cost reference — see the
    // definition in mppi_locomotion_pd.cpp.
    void base_state(mjData* d, double pos[3], double vel_body[3]) const;

    // Write the active phase's noise_sigma override (or the YAML baseline,
    // if it has none) into task_.noise_sigma, which sample_actions() reads.
    void apply_phase_noise();

    PDParams       pd_;
    CostType       cost_type_;
    CostWeights    cost_;

    // CostType::Activation: the muscles whose activations it compares, and the
    // foot geoms the gait's planned stance forces act at.
    MuscleParams   muscle_;
    FootGeoms      feet_;

    // Phase sequence, gaits and current command, with the gaits cost_type_
    // tracks: ActivationPhases for CostType::Activation, JointPhases for
    // CostType::Joint. The constructor builds that one.
    using ActivationPhases = PhaseSequencer<GaitScheduler>;
    using JointPhases      = PhaseSequencer<JointGaitScheduler>;
    std::variant<ActivationPhases, JointPhases> phases_;

    // task_.noise_sigma as loaded from YAML, snapshotted before any phase
    // override, so "no override" always restores the true baseline rather than
    // whatever a previous phase left behind.
    double base_noise_sigma_[NUM_JOINTS] = {};

    // What the most recent update() planned from: every rollout of that solve
    // started here (the goal-facing target held fixed across the batch), and
    // plan_cost() scores against it after update() returns.
    RolloutContextPD solve_;

    double last_compute_ms_ = 20.0;
    int    log_counter_     = 0;

    double ess_           = 0.0;
    double mppi_min_      = std::numeric_limits<double>::quiet_NaN();
    double policy_min_    = std::numeric_limits<double>::quiet_NaN();
    double policy_weight_ = std::numeric_limits<double>::quiet_NaN();

    std::unique_ptr<FlowPolicy> policy_;   // task_.policy; null without one

    // The policy's inputs for the update in progress (policy_inputs()).
    double              policy_y_[OBS_BASE_DIM] = {};
    std::vector<double> policy_prev_, policy_noise_;

    // Tracks the desired joint positions at the most recently issued command.
    // Seeds rollouts.
    double real_q_des_[NUM_JOINTS] = {};

    // Activation-dynamics state: the filtered joint targets the PD law acts on
    // (equal to real_q_des_ when the filter is off). Persists across actuate()
    // calls and seeds every rollout, as real_act_ does in the muscle variant.
    double real_q_filt_[NUM_JOINTS] = {};

    // The PD law's kp term, kp·(q_filt − q), first advancing q_filt one physics
    // step toward q_des (or setting it to q_des when the filter is off). The
    // motor adds the kd term.
    void proportional_torques(const double q_des[NUM_JOINTS], double q_filt[NUM_JOINTS],
                              const double q[NUM_JOINTS], double tau_out[NUM_JOINTS]) const;

    // Advance d one control step toward q_des: per physics step, target filter
    // and PD law from d's joint state, the motor, then mj_step(). q_filt
    // carries the filter state.
    void step_model(mjData* d, const double q_des[NUM_JOINTS], double q_filt[NUM_JOINTS]) const;

    // Motor command of the most recent actuate() (logged by pd_sync_sim_controller).
    double last_tau_[NUM_JOINTS] = {};

    // Motor between the PD law and the robot, and the ctrl the most recent
    // actuate() sent through it (applied_torque()).
    Motor  motor_;
    double last_ctrl_[NUM_JOINTS] = {};
};

}  // namespace pd
