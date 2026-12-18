#pragma once

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "base_mppi.h"
#include "gait_scheduler.h"
#include "muscle.h"
#include "observation.h"
#include "../../common/motor.h"

// Which cost MPPI plans with, picked per run (--cost) and read from the task's
// cost_activation or cost_joint block. Both score the base the same way; they
// differ in how they track the gait:
//   Activation  activation error against the activation gait
//               (gait_gen/activation_gaits/<label>.tsv, activation_gait.h)
//   Joint       PD's terms (pd/control/mppi_locomotion_pd.cpp): joint angle
//               and velocity error against the joint table
//               (gait_gen/gaits/<label>.tsv), and the Hill torque
enum class CostType { Activation, Joint };

// The --cost value naming a cost type ("activation", "joint"); nullopt for any other.
inline std::optional<CostType> parse_cost_type(const std::string& name)
{
    if (name == "activation") return CostType::Activation;
    if (name == "joint")      return CostType::Joint;
    return std::nullopt;
}

struct CostWeights {
    double pos_x       = 0.0;  // L1 world-frame x-position error
    double pos_y       = 0.0;  // L1 world-frame y-position error
    double pos_z       = 0.0;  // L1 z-position error (height)
    double orientation = 0.0;  // (1 - |q · q_ref|)^2 distance from the goal-facing quaternion
                                // (dynamic yaw+pitch toward the current goal, zero roll — see
                                // RolloutContext::goal_quat). Still
                                // penalizes roll/pitch deviation exactly as strictly as a fixed
                                // identity target would; only the yaw target becomes dynamic.
    double vel_x       = 0.0;  // body-frame x-velocity tracking (forward)
    double vel_y       = 0.0;  // body-frame y-velocity tracking (lateral)
    double vel_z       = 0.0;  // body-frame z-velocity tracking (vertical)
    double ang_vel     = 0.0;  // body-frame angular velocity damping (x, y, z equally)

    // Per-joint weights. YAML keys drop the _weights suffix;
    // control_effort_weights' key is torque.

    // CostType::Activation
    double activation_weights[NUM_JOINTS]     = {};  // per-joint activation tracking (replaces Q[7:19])

    // CostType::Joint
    double joint_weights[NUM_JOINTS]          = {};  // per-joint gait joint-angle tracking (Q_diag[7:19])
    double joint_vel_weights[NUM_JOINTS]      = {};  // per-joint gait joint-velocity tracking (Q_diag[25:37])
    double control_effort_weights[NUM_JOINTS] = {};  // per-joint penalty on the Hill torque (R_diag)
};

// Cost split by term: each is the weighted penalty step_cost() adds for the
// matching CostWeights fields. Summed over steps for a rollout. The other cost
// type's terms stay 0.
struct CostTerms {
    double pos        = 0.0;   // pos_x, pos_y, pos_z
    double orient     = 0.0;   // orientation
    double vel        = 0.0;   // vel_x, vel_y, vel_z
    double ang_vel    = 0.0;   // ang_vel
    double activation = 0.0;   // activation_weights
    double joint      = 0.0;   // joint_weights
    double joint_vel  = 0.0;   // joint_vel_weights
    double effort     = 0.0;   // control_effort_weights

    double total() const { return pos + orient + vel + ang_vel + activation + joint + joint_vel + effort; }

    CostTerms& operator+=(const CostTerms& o) {
        pos += o.pos; orient += o.orient; vel += o.vel; ang_vel += o.ang_vel;
        activation += o.activation; joint += o.joint; joint_vel += o.joint_vel; effort += o.effort;
        return *this;
    }
};

// The terms a cost type records, in the order every log writes them: the
// sims' cost_*, plan_*, mppi_best_* and policy_best_* columns, and
// cost_metrics' ScoreTerms reply. cost_term_values() gives them from a CostTerms.
inline std::vector<const char*> cost_term_names(CostType type)
{
    if (type == CostType::Activation) return {"pos", "orientation", "vel", "ang_vel", "activation"};
    return {"pos", "orientation", "vel", "ang_vel", "joint", "joint_vel", "torque"};
}

inline std::vector<double> cost_term_values(CostType type, const CostTerms& c)
{
    if (type == CostType::Activation) return {c.pos, c.orient, c.vel, c.ang_vel, c.activation};
    return {c.pos, c.orient, c.vel, c.ang_vel, c.joint, c.joint_vel, c.effort};
}

// One rollout's cost: total is MPPI's (1e6 when the sum isn't finite; valid is
// then false), terms the same sum split by term (non-finite when invalid).
struct RolloutCost {
    double    total = 0.0;
    bool      valid = true;
    CostTerms terms;
};

// Everything a rollout reads besides the plan it scores: the state and
// activations it starts from, and what step_cost() compares against.
// update() fills one per solve and rolls every sample out from it
// (solve_context()); score_plans() rolls plans out from any. The gait
// references are the cost type's, built from phase and column by
// fill_gait_refs(): the other type's stay empty.
struct RolloutContext {
    RobotState          state;
    double              activation[NUM_MUSCLES] = {};   // filtered activations (real_act_ at the solve)

    // CostType::Activation
    std::vector<double> gait_ref;                       // horizon × NUM_MUSCLES; zeros without an active gait
    std::vector<double> gait_forces;                    // horizon × NUM_FOOT_FORCES: gait_ref's planned stance forces

    // CostType::Joint
    std::vector<double> gait_ref_q;                     // horizon × NUM_JOINTS; zeros without an active gait
    std::vector<double> gait_ref_dq;                    // horizon × NUM_JOINTS; zeros without an active gait

    // Where the references start: the active phase's index and its gait
    // column at horizon step 0, the same column in both cost types' gait
    // tables. -1 for a task without phases.
    int                 phase  = -1;
    int                 column = -1;

    // Goal-facing orientation target: identity when close to the goal or
    // dwelling, otherwise R_z(yaw)*R_y(pitch) built from the direction to
    // command.goal_pos (mirrors RTWholeBodyMPPI's calculate_orientation_quaternion).
    double              goal_quat[4] = {1.0, 0.0, 0.0, 0.0};
    MotionCommand       command;                        // goal_pos, vx, vy
};

// MPPI locomotion with direct per-muscle activation (co-contraction capable),
// tracking the active phase's gait in step_cost() as its CostType says.
//
// Search space: act[m] ∈ [0, 1] per muscle per horizon step (NUM_MUSCLES × horizon).
// Layout: [agonist_j0, antagonist_j0, agonist_j1, ...] interleaved per joint.
// Activation dynamics in hill_compute_torques provide implicit trajectory smoothing.
//
// Storage layout for trajectory_ (size horizon × NUM_MUSCLES):
//   [t * NUM_MUSCLES + m] = act[t][m]
//
// With the task's `policy:` block, a learned policy's plans join MPPI's
// samples in every update() (sample_policy()).

class FlowPolicy;   // control/flow_policy.h

class MPPILocomotion : public BaseMPPI {
public:
    // Weights from the task's cost block for cost_type (cost_activation or
    // cost_joint); throws if the task has none. Loads only the gaits that cost tracks.
    MPPILocomotion(const std::string& task_name, const std::string& yaml_path, CostType cost_type);
    ~MPPILocomotion() override;

    CostType cost_type() const { return cost_type_; }

    // Run one MPPI solve. Step 0 of the chosen plan becomes the activation
    // command actuate() holds until the next update().
    void update(const RobotState& state);

    // One physics step of the actuators (task_.motor.substeps per update()):
    // activation dynamics and Hill torques from state, then the motor
    // (common/motor.h). ctrl: what to write to the robot's ctrl for this step.
    void actuate(const RobotState& state, double ctrl[NUM_JOINTS]);

    // Joint damping the sim adds to its physical damping for the physics step
    // the most recent actuate() commanded (Motor::implicit_damping(), with the
    // muscles' force-velocity damping at that step). Set it every step.
    double motor_damping(int j) const { return motor_.implicit_damping(j, last_damping_[j]); }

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

    const MuscleParams& muscle_params() const { return muscle_; }
    const TaskConfig&   task_ref()      const { return task_; }
    const double*       activation()    const { return real_act_; }
    // Motor command of the most recent actuate(): Hill torque minus driver
    // damping, before the torque limit.
    const double*       torque()        const { return last_tau_; }
    // The activation command the most recent update() issued, before the
    // activation filter — activation() is what that command became.
    const double*       act_cmd()       const { return last_act_cmd_; }
    // Torque the motor applied over the most recent actuate()'s step, given
    // `after`, the state that step ended at.
    void applied_torque(const RobotState& after, double tau[NUM_JOINTS]) const {
        motor_.applied(last_ctrl_, last_damping_, after.dq, tau);
    }

    // Analysis only: sync_sim_controller logs these; the controller never reads them.
    // All refer to the most recent update().
    //
    // Cost of `state`, the state after the executed step, scored as the
    // rollouts score their first step.
    CostTerms executed_cost(const RobotState& state);
    // The plan update() chose, rolled out over the horizon from the state
    // update() started from (as each sample was), summed over steps.
    CostTerms plan_cost();
    // Lowest sample cost, and the effective sample size of the softmin
    // weights, 1/Σw²: 1 when one sample decides the plan, n_samples when all count equally.
    double sample_min() const { return sample_min_; }
    double ess()        const { return ess_; }
    // Lowest cost among MPPI's samples and among the policy's (gpc's J_spc and
    // J_policy, gpc/training.py:86-95); NaN when that group has no samples.
    double mppi_min()   const { return mppi_min_; }
    double policy_min() const { return policy_min_; }
    // Share of the softmin weight on the policy's samples, in [0, 1]: how much
    // of the plan comes from them. NaN without a policy.
    double policy_weight() const { return policy_weight_; }
    // Cost terms of the lowest-cost sample among MPPI's and among the policy's,
    // each summed over the horizon as plan_cost() is; NaN when that group has
    // no samples. Shows which terms make one group's best sample cheaper.
    const CostTerms& mppi_best_terms()   const { return mppi_best_terms_; }
    const CostTerms& policy_best_terms() const { return policy_best_terms_; }
    // How far a plan's activation commands are from the gait reference: mean
    // |activation - reference| over the horizon and muscles. For the plan
    // update() chose, MPPI's best sample, and the policy's best sample (NaN
    // when that group has no samples). NaN with CostType::Joint, which loads
    // no activation gait.
    double ref_dev_plan()        const { return ref_dev_plan_; }
    double ref_dev_mppi_best()   const { return ref_dev_mppi_best_; }
    double ref_dev_policy_best() const { return ref_dev_policy_best_; }
    // Hill factors at the state update() started from: the ones the first
    // physics step's torque came from.
    HillFactors muscle_factors() const {
        HillFactors f;
        hill_factors(solve_.state.q, solve_.state.dq, muscle_, f);
        return f;
    }
    // What the most recent update() rolled every sample out from.
    const RolloutContext& solve_context() const { return solve_; }
    // MPPI's cost of each of n plans (n × horizon × NUM_MUSCLES, laid out as
    // plan()) into out[0..n), rolled out from c as update() rolls out its
    // samples, on OpenMP's threads. Leaves the controller as it was (cost_metrics).
    void score_plans(const RolloutContext& c, const double* plans, int n, RolloutCost* out);

    // Fill c's gait references for this cost type from c.phase and c.column:
    // that phase's gait over the horizon from that column; zeros when c.column
    // is -1. Throws if the task has no such phase or the gait no such column.
    void fill_gait_refs(RolloutContext& c) const;

    // Training data for the learned policy (learning/), from the most recent update():
    //   observation()  y at the state it planned from (control/observation.h)
    //   plan()         the plan it chose, horizon × NUM_MUSCLES as [t * NUM_MUSCLES + m];
    //                  step 0 is the command actuate() holds
    void observation(double y[OBS_DIM]);
    const std::vector<double>& plan() const { return trajectory_; }

private:
    double rollout(int s) override;   // sample s, from solve_

    // Roll plan (horizon × NUM_MUSCLES) out on d from c: MPPI's cost of it,
    // summed over the horizon.
    RolloutCost rollout_plan(mjData* d, const double* plan, const RolloutContext& c);

    // The policy's samples, rows n_samples onward of actions_, made in two parts
    // so update() can make them while MPPI's own samples roll out:
    //   policy_inputs()  on update()'s thread, after the shift: observation()'s
    //                    y, the plan MPPI samples around for every sample (as
    //                    gpc's BootstrappedPredictiveSampling passes its mean,
    //                    gpc/sampling.py:74), and noise from rng_
    //   sample_policy()  the policy on those inputs, on its own thread
    void policy_inputs();
    void sample_policy();

    // costs_[s] = rollout(s) for s in [begin, end), on OpenMP's threads.
    void roll_out(int begin, int end);

    // Mean |plan - solve_.gait_ref| over the horizon and muscles (ref_dev_*());
    // NaN with CostType::Joint.
    double ref_deviation(const double* plan) const;

    // Advance d one control step under activation command act_cmd: per physics
    // step, activation dynamics, Hill torques and the muscles' damping from d's
    // joint state, the motor, then mj_step() on this thread's rollout_model().
    // activation carries the activation state.
    void step_model(mjData* d, const double act_cmd[NUM_MUSCLES], double activation[NUM_MUSCLES]);

    // The model this thread steps rollouts with: its own copy when
    // damping_per_step_, else model_.
    mjModel* rollout_model();

    // Make a copy of model_ for every thread an OpenMP region can use
    // (omp_get_max_threads()); call before one starts. Only when damping_per_step_.
    void ensure_thread_models();

    // Cost of d's state against c's goal and command, and step t of c's gait
    // references (the cost type's). activation: the activation state d is at,
    // which the joint cost's torque term reads. Call after mj_step() or set_mj_state().
    CostTerms step_cost(mjData* d, int t, const double activation[NUM_MUSCLES], const RolloutContext& c) const;

    // step_cost()'s gait terms. Activation: activation error against
    // gait_ref, at the loaded torque of its planned stance forces gait_forces.
    // Joint: joint angle and velocity error against gait_ref_q and
    // gait_ref_dq, and the Hill torque at d's state and activation.
    void activation_cost(mjData* d, const double gait_ref[NUM_MUSCLES],
                         const double gait_forces[NUM_FOOT_FORCES], CostTerms& cost) const;
    void joint_cost(const mjData* d, const double gait_ref_q[NUM_JOINTS], const double gait_ref_dq[NUM_JOINTS],
                    const double activation[NUM_MUSCLES], CostTerms& cost) const;

    // Recompute what step_cost() reads for d's qpos/qvel (see definition).
    void refresh_derived(mjData* d) const;

    // Trunk-origin position (world frame) and trunk linear velocity (body-frame
    // axes), straight from the free joint: what mocap measures on the robot.
    void base_state(const mjData* d, double pos[3], double vel_body[3]) const;

    // Write the active phase's noise_sigma override (or the YAML baseline,
    // if it has none) into task_.noise_sigma, which sample_actions() reads.
    void apply_phase_noise();

    MuscleParams   muscle_;
    CostType       cost_type_;
    CostWeights    cost_;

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

    double last_compute_ms_ = 20.0;
    int    log_counter_     = 0;

    // Tracks the activation state at the most recently issued command.
    // Seeds rollouts — updated each actuate() by hill_compute_torques.
    double real_act_[NUM_MUSCLES] = {};

    // Motor command of the most recent actuate() (logged by sync_sim_controller).
    double last_tau_[NUM_JOINTS] = {};

    // Motor between the Hill model and the robot, and the step the most recent
    // actuate() sent through it (applied_torque(), motor_damping()).
    Motor  motor_;
    double last_ctrl_[NUM_JOINTS] = {};
    double last_damping_[NUM_JOINTS] = {};   // muscles' damping that step was commanded with

    // With the motor's damping implicit, the muscles' damping is MuJoCo joint
    // damping that changes every physics step, and joint damping lives in the
    // model. Rollouts running in parallel then can't share model_, so each
    // OpenMP thread steps its own copy, made once and reused (about 54 MB
    // each for go2). With it explicit, every thread steps model_.
    bool                  damping_per_step_ = false;
    std::vector<mjModel*> thread_models_;

    // The activation command that update() issued, i.e. what real_act_ filters
    // toward (logged by sync_sim_controller alongside the resulting activation).
    double last_act_cmd_[NUM_MUSCLES] = {};

    // What the most recent update() planned from: every rollout of that solve
    // started here (the goal-facing target held fixed across the batch), and
    // executed_cost() and plan_cost() score against it after update() returns.
    RolloutContext solve_;

    double sample_min_ = 0.0;
    double ess_        = 0.0;
    double mppi_min_   = std::numeric_limits<double>::quiet_NaN();
    double policy_min_ = std::numeric_limits<double>::quiet_NaN();
    double policy_weight_ = std::numeric_limits<double>::quiet_NaN();

    // Each rollout's cost terms, summed over the horizon ([total_samples()]),
    // and what the analysis getters above report from them.
    std::vector<CostTerms> sample_terms_;
    CostTerms mppi_best_terms_, policy_best_terms_;
    double ref_dev_plan_        = std::numeric_limits<double>::quiet_NaN();
    double ref_dev_mppi_best_   = std::numeric_limits<double>::quiet_NaN();
    double ref_dev_policy_best_ = std::numeric_limits<double>::quiet_NaN();

    std::unique_ptr<FlowPolicy> policy_;   // task_.policy; null without one

    // The policy's inputs for the update in progress (policy_inputs()).
    double              policy_y_[OBS_DIM] = {};
    std::vector<double> policy_prev_, policy_noise_;

    FootGeoms feet_;   // the gait cost's planned stance forces act at these (stance_load.h)
};
