#include "mppi_locomotion.h"
#include "activation_gait.h"
#include "flow_policy.h"
#include "../../common/control_utils.h"
#include "../../common/harness.h"   // settle_standing() for the warm start

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <future>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <omp.h>
#include <yaml-cpp/yaml.h>

// ============================================================================
// Constructor
// ============================================================================

// The task's YAML block of cost type `type`'s weights.
static const char* cost_block(CostType type)
{
    return type == CostType::Activation ? "cost_activation" : "cost_joint";
}

// Per-joint weights `key` of block c into w; left at 0 when c has no such key.
static void load_joint_weights(const YAML::Node& c, const char* key, double w[NUM_JOINTS])
{
    if (!c[key]) return;
    for (int j = 0; j < NUM_JOINTS; ++j) w[j] = c[key][j].as<double>();
}

// Cost block keys that were renamed, as (old, new). Loading skips unknown
// keys, so an old one would otherwise leave its weights at 0.
static const std::pair<const char*, const char*> kRenamedCostKeys[] = {
    {"activation_weights", "activation"}, {"joint_weights", "joint"},
    {"joint_vel_weights", "joint_vel"},   {"control_effort_weights", "torque"}};

MPPILocomotion::MPPILocomotion(const std::string& task_name, const std::string& yaml_path, CostType cost_type)
    : BaseMPPI(load_task(task_name, yaml_path)), cost_type_(cost_type)
{
    muscle_ = task_.muscle;
    if (cost_type_ == CostType::Activation) {
        solve_.gait_ref.assign(task_.horizon * NUM_MUSCLES, 0.0);
        solve_.gait_forces.assign(task_.horizon * NUM_FOOT_FORCES, 0.0);
    } else {
        solve_.gait_ref_q.assign(task_.horizon * NUM_JOINTS, 0.0);
        solve_.gait_ref_dq.assign(task_.horizon * NUM_JOINTS, 0.0);
    }
    sample_terms_.resize(total_samples());

    // BaseMPPI already initializes trajectory_, actions_, costs_ to the correct
    // sizes (horizon × NUM_MUSCLES). Activations are clamped to [0, 1] in
    // sample_actions() and update().

    feet_ = require_foot_geoms(model_);

    {
        YAML::Node root = YAML::LoadFile(yaml_path);
        const YAML::Node& c = root[task_name][cost_block(cost_type_)];
        if (!c)
            throw std::runtime_error("Task '" + task_name + "' has no " + cost_block(cost_type_)
                                     + " block in " + yaml_path);
        for (const auto& [old_key, new_key] : kRenamedCostKeys)
            if (c[old_key])
                throw std::runtime_error("Task '" + task_name + "': " + cost_block(cost_type_) + "." + old_key
                                         + " is renamed " + new_key + ". Update " + yaml_path);
        cost_.pos_x      = c["pos_x"]       ? c["pos_x"].as<double>()       : 0.0;
        cost_.pos_y       = c["pos_y"]       ? c["pos_y"].as<double>()       : 0.0;
        cost_.pos_z       = c["pos_z"]       ? c["pos_z"].as<double>()       : 0.0;
        cost_.orientation = c["orientation"] ? c["orientation"].as<double>() : 0.0;
        cost_.vel_x       = c["vel_x"]       ? c["vel_x"].as<double>()       : 0.0;
        cost_.vel_y       = c["vel_y"]       ? c["vel_y"].as<double>()       : 0.0;
        cost_.vel_z       = c["vel_z"]       ? c["vel_z"].as<double>()       : 0.0;
        cost_.ang_vel     = c["ang_vel"]     ? c["ang_vel"].as<double>()     : 0.0;
        if (cost_type_ == CostType::Activation) {
            load_joint_weights(c, "activation", cost_.activation_weights);
        } else {
            load_joint_weights(c, "joint",     cost_.joint_weights);
            load_joint_weights(c, "joint_vel", cost_.joint_vel_weights);
            load_joint_weights(c, "torque",    cost_.control_effort_weights);
        }
    }

    // A phase's desired_gait label is the joint-space table
    // gait_gen/gaits/<label>.tsv. The activation cost tracks its activation
    // version (muscle/control/activation_gait.h): make each one current for
    // this table and these muscle parameters (regenerating it if needed). A
    // gait_path override is an activation gait, used as is. The joint cost
    // tracks the table itself, so it takes no gait_path override.
    // Then load the task's gaits and activate phase 0 (see PhaseSequencer::init()),
    // then apply phase 0's noise override against the YAML baseline.
    std::memcpy(base_noise_sigma_, task_.noise_sigma, sizeof(base_noise_sigma_));
    if (cost_type_ == CostType::Activation) {
        for (const TaskPhase& p : task_.phases)
            if (p.gait_path.empty())
                ensure_activation_gait(p.desired_gait, muscle_);
        phases_.emplace<ActivationPhases>().init(task_.phases, activation_gait_path);
    } else {
        for (const TaskPhase& p : task_.phases)
            if (!p.gait_path.empty())
                throw std::runtime_error("Task '" + task_name + "': gait_path " + p.gait_path
                                         + " is an activation gait; the joint cost tracks desired_gait's joint table");
        phases_.emplace<JointPhases>().init(task_.phases, gait_table_path);
    }
    apply_phase_noise();

    // Warm start: seed trajectory_ and real_act_ with activations that hold the
    // robot's standing pose. The planner model is stood up exactly as the sims
    // do (settle_standing(), common/harness.h — same stand-up, timestep, joint
    // damping and spawn height), so the pose and holding torques are the ones
    // MPPI actually takes over from. Each joint's activation pair is then the
    // point on its torque-balance line at muscle.stiffness (hill_invert_torque,
    // static so FV = 1 — the same inversion the gait-tracking cost uses).
    {
        const StandingEquilibrium stand = settle_standing(model_, task_.spawn_height_offset);
        double seed[NUM_MUSCLES] = {};
        for (int j = 0; j < NUM_JOINTS; ++j)
            hill_invert_torque(stand.q[j], /*dq=*/0.0, stand.tau[j], j, muscle_,
                               muscle_.stiffness, seed[2 * j], seed[2 * j + 1]);
        for (int t = 0; t < task_.horizon; ++t)
            for (int m = 0; m < NUM_MUSCLES; ++m)
                trajectory_[t * NUM_MUSCLES + m] = seed[m];
        std::memcpy(real_act_, seed, NUM_MUSCLES * sizeof(double));

        // Motor (common/motor.h): its velocity feedback is the driver's
        // damping plus the muscles' force-velocity damping. From here on it
        // applies the torque limits; with implicit damping, step_model() adds
        // its share to the joint damping MuJoCo integrates, every physics step.
        double lo[NUM_JOINTS], hi[NUM_JOINTS];
        for (int j = 0; j < NUM_JOINTS; ++j) {
            lo[j] = model_->actuator_ctrlrange[2 * j];
            hi[j] = model_->actuator_ctrlrange[2 * j + 1];
        }
        motor_.init(task_.motor, task_.motor.driver_kd, lo, hi);
        for (int j = 0; j < NUM_JOINTS; ++j) model_->actuator_ctrllimited[j] = 0;
    }

    damping_per_step_ = task_.motor.damping == MotorDamping::Implicit;
    ensure_thread_models();

    if (!task_.policy.path.empty())
        policy_ = std::make_unique<FlowPolicy>(task_.policy.path, task_.horizon, knot_x_, task_.policy.device);
}

MPPILocomotion::~MPPILocomotion()
{
    for (mjModel* m : thread_models_) mj_deleteModel(m);
}

void MPPILocomotion::ensure_thread_models()
{
    if (!damping_per_step_) return;
    while (static_cast<int>(thread_models_.size()) < omp_get_max_threads()) {
        mjModel* m = mj_copyModel(nullptr, model_);
        if (!m) throw std::runtime_error("ensure_thread_models: mj_copyModel failed");
        thread_models_.push_back(m);
    }
}

mjModel* MPPILocomotion::rollout_model()
{
    return damping_per_step_ ? thread_models_[omp_get_thread_num()] : model_;
}

void MPPILocomotion::apply_phase_noise()
{
    // Per-phase noise_sigma override, falling back to the task-level
    // baseline — mirrors RTWholeBodyMPPI's next_goal(), which doubles thigh/
    // calf exploration noise specifically during trot phases.
    const TaskPhase* p = std::visit([](const auto& s) { return s.current_phase(); }, phases_);
    if (p && p->has_noise_sigma)
        std::memcpy(task_.noise_sigma, p->noise_sigma, sizeof(task_.noise_sigma));
    else
        std::memcpy(task_.noise_sigma, base_noise_sigma_, sizeof(task_.noise_sigma));
}

// ============================================================================
// Rollout
// ============================================================================

double MPPILocomotion::rollout(int s)
{
    const int stride = task_.horizon * NUM_MUSCLES;
    const RolloutCost cost = rollout_plan(data_[s], &actions_[s * stride], solve_);
    sample_terms_[s] = cost.terms;
    return cost.total;
}

RolloutCost MPPILocomotion::rollout_plan(mjData* d, const double* plan, const RolloutContext& c)
{
    set_mj_state(d, c.state);

    double activation[NUM_MUSCLES];
    std::memcpy(activation, c.activation, NUM_MUSCLES * sizeof(double));

    double total_cost = 0.0;
    CostTerms terms;

    for (int t = 0; t < task_.horizon; ++t) {
        step_model(d, &plan[t * NUM_MUSCLES], activation);

        const CostTerms step = step_cost(d, t, activation, c);
        total_cost += step.total();
        terms      += step;
    }

    const bool valid = std::isfinite(total_cost);
    return {valid ? total_cost : 1e6, valid, terms};
}

void MPPILocomotion::step_model(mjData* d, const double act_cmd[NUM_MUSCLES],
                                double activation[NUM_MUSCLES])
{
    mjModel* m = rollout_model();

    for (int i = 0; i < task_.motor.substeps; ++i) {
        double q[NUM_JOINTS], dq[NUM_JOINTS], tau[NUM_JOINTS], damping[NUM_JOINTS];
        double ctrl[NUM_JOINTS], tau_cmd[NUM_JOINTS];
        for (int j = 0; j < NUM_JOINTS; ++j) {
            q[j]  = d->qpos[act_qpos_adr_[j]];
            dq[j] = d->qvel[act_qvel_adr_[j]];
        }

        hill_compute_torques(act_cmd, q, dq, muscle_, task_.motor.physics_dt, activation, tau);
        hill_velocity_damping(activation, q, dq, muscle_, damping);
        motor_.command(tau, damping, dq, ctrl, tau_cmd);

        for (int j = 0; j < model_->nu; ++j) d->ctrl[j] = 0.0;
        for (int j = 0; j < NUM_JOINTS; ++j) d->ctrl[j] = ctrl[j];
        if (damping_per_step_)
            for (int j = 0; j < NUM_JOINTS; ++j)
                m->dof_damping[act_qvel_adr_[j]] = task_.muscle.kd_sim[j] + motor_.implicit_damping(j, damping[j]);

        mj_step(m, d);
    }
}

void MPPILocomotion::actuate(const RobotState& state, double ctrl[NUM_JOINTS])
{
    double tau[NUM_JOINTS];
    hill_compute_torques(last_act_cmd_, state.q, state.dq, muscle_, task_.motor.physics_dt, real_act_, tau);
    hill_velocity_damping(real_act_, state.q, state.dq, muscle_, last_damping_);
    motor_.command(tau, last_damping_, state.dq, ctrl, last_tau_);

    std::memcpy(last_ctrl_, ctrl, NUM_JOINTS * sizeof(double));
}

// ============================================================================
// Cost function
// ============================================================================

// mj_step() integrates qpos/qvel but leaves every derived quantity (geom_xpos,
// subtree_com, cvel, qfrc_bias, ...) at the PRE-step state. Recompute what the
// gait term reads for the new state — otherwise it would score the previous
// step while the base, orientation and joint terms (read straight from
// qpos/qvel) score this one:
//   mj_kinematics + mj_comPos   geom_xpos, subtree_com (foot points, Jacobians)
//   mj_comVel                   cvel
//   mj_rne without acceleration qfrc_bias, gravity + Coriolis; needs
//                               mj_comPos and mj_comVel first
// The next mj_step recomputes all of these anyway, so the dynamics are unaffected.
void MPPILocomotion::refresh_derived(mjData* d) const
{
    mj_kinematics(model_, d);
    mj_comPos(model_, d);
    mj_comVel(model_, d);
    mj_rne(model_, d, 0, d->qfrc_bias);
}

// The free joint's position (the trunk origin, world frame) and linear
// velocity, rotated from world into body axes, as MPPILocomotionPD::base_state()
// (pd/control/mppi_locomotion_pd.cpp). The rotation comes from qpos[3:7], so it
// is this step's orientation whether or not refresh_derived() has run.
void MPPILocomotion::base_state(const mjData* d, double pos[3], double vel_body[3]) const
{
    pos[0] = d->qpos[0];
    pos[1] = d->qpos[1];
    pos[2] = d->qpos[2];

    double rot[9];
    mju_quat2Mat(rot, d->qpos + 3);
    world_to_body(rot, d->qvel, vel_body);
}

CostTerms MPPILocomotion::step_cost(mjData* d, int t, const double activation[NUM_MUSCLES],
                                    const RolloutContext& c) const
{
    const CostWeights& w = cost_;
    CostTerms cost;

    double pos[3], vel_body[3];
    base_state(d, pos, vel_body);

    cost.pos = w.pos_x * std::abs(pos[0] - c.command.goal_pos[0])
             + w.pos_y * std::abs(pos[1] - c.command.goal_pos[1])
             + w.pos_z * std::abs(pos[2] - c.command.goal_pos[2]);

    const double q_dot  = d->qpos[3]*c.goal_quat[0] + d->qpos[4]*c.goal_quat[1]
                         + d->qpos[5]*c.goal_quat[2] + d->qpos[6]*c.goal_quat[3];
    const double q_dist = 1.0 - std::abs(q_dot);
    cost.orient = w.orientation * q_dist * q_dist;

    if (w.vel_x > 0.0 || w.vel_y > 0.0 || w.vel_z > 0.0) {
        const double ex = vel_body[0] - c.command.vx;
        const double ey = vel_body[1] - c.command.vy;
        cost.vel = w.vel_x * ex*ex + w.vel_y * ey*ey + w.vel_z * vel_body[2]*vel_body[2];
    }

    if (w.ang_vel > 0.0) {
        const double wx = d->qvel[3], wy = d->qvel[4], wz = d->qvel[5];
        cost.ang_vel = w.ang_vel * (wx*wx + wy*wy + wz*wz);
    }

    if (cost_type_ == CostType::Activation)
        activation_cost(d, &c.gait_ref[t * NUM_MUSCLES], &c.gait_forces[t * NUM_FOOT_FORCES], cost);
    else
        joint_cost(d, &c.gait_ref_q[t * NUM_JOINTS], &c.gait_ref_dq[t * NUM_JOINTS], activation, cost);

    return cost;
}

void MPPILocomotion::activation_cost(mjData* d, const double gait_ref[NUM_MUSCLES],
                                     const double gait_forces[NUM_FOOT_FORCES], CostTerms& cost) const
{
    refresh_derived(d);

    // The torque the rollout's state needs to carry the reference's planned
    // stance load, as the activation gait was generated (stance_load.h).
    double tau[NUM_JOINTS];
    loaded_joint_torques(model_, d, feet_, act_qvel_adr_, gait_forces, tau);

    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (cost_.activation_weights[j] == 0.0) continue;
        const double q_j   = d->qpos[act_qpos_adr_[j]];
        const double dq_j  = d->qvel[act_qvel_adr_[j]];
        double a1_imp, a2_imp;
        hill_invert_torque(q_j, dq_j, tau[j], j, muscle_, muscle_.stiffness, a1_imp, a2_imp);
        const double e1 = a1_imp - gait_ref[2 * j];
        const double e2 = a2_imp - gait_ref[2 * j + 1];
        cost.activation += cost_.activation_weights[j] * (e1*e1 + e2*e2);
    }
}

// PD's gait terms (MPPILocomotionPD::step_cost(), pd/control/mppi_locomotion_pd.cpp),
// with the muscles' own torque in place of PD's effort torque. PD scores
// kp·(q_des − q) − kd·q̇ at the post-step state, with cost-shaping gains;
// here it is the Hill torque at the post-step state (d's q, q̇) and
// activation: active, passive and force-velocity, before the motor's limits
// and driver damping.
void MPPILocomotion::joint_cost(const mjData* d, const double gait_ref_q[NUM_JOINTS],
                                const double gait_ref_dq[NUM_JOINTS], const double activation[NUM_MUSCLES],
                                CostTerms& cost) const
{
    const CostWeights& w = cost_;

    double q[NUM_JOINTS], dq[NUM_JOINTS];
    for (int j = 0; j < NUM_JOINTS; ++j) {
        q[j]  = d->qpos[act_qpos_adr_[j]];
        dq[j] = d->qvel[act_qvel_adr_[j]];
    }

    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (w.joint_weights[j] == 0.0) continue;
        const double e = q[j] - gait_ref_q[j];
        cost.joint += w.joint_weights[j] * e * e;
    }

    // Joint-velocity gait tracking (RTWholeBodyMPPI's Q_diag[25:37]).
    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (w.joint_vel_weights[j] == 0.0) continue;
        const double e = dq[j] - gait_ref_dq[j];
        cost.joint_vel += w.joint_vel_weights[j] * e * e;
    }

    // Torque (RTWholeBodyMPPI's R_diag term).
    double tau[NUM_JOINTS];
    hill_torques(activation, q, dq, muscle_, tau);
    for (int j = 0; j < NUM_JOINTS; ++j)
        cost.effort += w.control_effort_weights[j] * tau[j] * tau[j];
}

CostTerms MPPILocomotion::executed_cost(const RobotState& state)
{
    mjData* d = data_[total_samples()];
    set_mj_state(d, state);
    return step_cost(d, 0, real_act_, solve_);
}

CostTerms MPPILocomotion::plan_cost()
{
    return rollout_plan(data_[total_samples()], trajectory_.data(), solve_).terms;
}

void MPPILocomotion::score_plans(const RolloutContext& c, const double* plans, int n, RolloutCost* out)
{
    const int stride = task_.horizon * NUM_MUSCLES;
    const size_t joint_stride = static_cast<size_t>(task_.horizon * NUM_JOINTS);
    if (cost_type_ == CostType::Activation) {
        if (c.gait_ref.size() != static_cast<size_t>(stride))
            throw std::runtime_error("score_plans: the context's gait_ref is not horizon x NUM_MUSCLES");
        if (c.gait_forces.size() != static_cast<size_t>(task_.horizon * NUM_FOOT_FORCES))
            throw std::runtime_error("score_plans: the context's gait_forces is not horizon x NUM_FOOT_FORCES");
    } else if (c.gait_ref_q.size() != joint_stride || c.gait_ref_dq.size() != joint_stride) {
        throw std::runtime_error("score_plans: the context's joint gait references are not horizon x NUM_JOINTS");
    }

    // Each thread rolls out on its own mjData, so data_ stays as update() left it.
    ensure_thread_models();
    #pragma omp parallel
    {
        mjData* d = mj_makeData(model_);
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < n; ++i) out[i] = rollout_plan(d, plans + i * stride, c);
        mj_deleteData(d);
    }
}

void MPPILocomotion::observation(double y[OBS_DIM])
{
    build_observation(solve_.state, solve_.activation, command().goal_pos, y);
}

// ============================================================================
// Policy samples
// ============================================================================

void MPPILocomotion::policy_inputs()
{
    const int K      = task_.policy.num_samples;
    const int stride = task_.horizon * NUM_MUSCLES;

    observation(policy_y_);

    policy_prev_.resize(K * stride);
    for (int k = 0; k < K; ++k) std::copy(trajectory_.begin(), trajectory_.end(), policy_prev_.begin() + k * stride);
    policy_noise_.resize(K * task_.n_knots * NUM_MUSCLES);
    for (double& v : policy_noise_) v = normal_(rng_);
}

void MPPILocomotion::sample_policy()
{
    const int K      = task_.policy.num_samples;
    const int stride = task_.horizon * NUM_MUSCLES;

    // Clamped as every sample is (gpc: hydrax clips all samples, policy's included).
    double* plans = &actions_[task_.n_samples * stride];
    policy_->sample(policy_y_, K, policy_prev_.data(), policy_noise_.data(), task_.policy.warm_start, plans);
    for (int i = 0; i < K * stride; ++i) plans[i] = std::clamp(plans[i], 0.0, 1.0);
}

void MPPILocomotion::roll_out(int begin, int end)
{
    ensure_thread_models();
    #pragma omp parallel for schedule(dynamic)
    for (int s = begin; s < end; ++s)
        costs_[s] = rollout(s);
}

// Index of the lowest of costs[begin, end), or -1 for an empty range.
static int best_sample(const std::vector<double>& costs, int begin, int end)
{
    if (begin == end) return -1;
    return static_cast<int>(std::min_element(costs.begin() + begin, costs.begin() + end) - costs.begin());
}

double MPPILocomotion::ref_deviation(const double* plan) const
{
    if (cost_type_ != CostType::Activation) return std::numeric_limits<double>::quiet_NaN();

    const int size = task_.horizon * NUM_MUSCLES;
    double sum = 0.0;
    for (int i = 0; i < size; ++i) sum += std::abs(plan[i] - solve_.gait_ref[i]);
    return sum / size;
}

// Phase `phase`'s gait, after checking it has column `column`.
template <class Gait>
static const Gait& gait_at(const PhaseSequencer<Gait>& phases, int phase, int column)
{
    const Gait& gait = phases.gait(phase);
    if (column >= gait.n_phases())
        throw std::runtime_error("fill_gait_refs: column " + std::to_string(column) + " is past the "
                                 + std::to_string(gait.n_phases()) + " columns of phase "
                                 + std::to_string(phase) + "'s gait");
    return gait;
}

void MPPILocomotion::fill_gait_refs(RolloutContext& c) const
{
    const int horizon = task_.horizon;

    if (cost_type_ == CostType::Activation) {
        c.gait_ref.assign(horizon * NUM_MUSCLES, 0.0);
        c.gait_forces.assign(horizon * NUM_FOOT_FORCES, 0.0);
        if (c.column < 0) return;
        const GaitScheduler& gait = gait_at(std::get<ActivationPhases>(phases_), c.phase, c.column);
        for (int t = 0; t < horizon; ++t) {
            gait.get_phase(c.column, t, &c.gait_ref[t * NUM_MUSCLES]);
            gait.get_forces(c.column, t, &c.gait_forces[t * NUM_FOOT_FORCES]);
        }
        return;
    }

    c.gait_ref_q.assign(horizon * NUM_JOINTS, 0.0);
    c.gait_ref_dq.assign(horizon * NUM_JOINTS, 0.0);
    if (c.column < 0) return;
    const JointGaitScheduler& gait = gait_at(std::get<JointPhases>(phases_), c.phase, c.column);
    for (int t = 0; t < horizon; ++t)
        gait.get_phase(c.column, t, &c.gait_ref_q[t * NUM_JOINTS], &c.gait_ref_dq[t * NUM_JOINTS]);
}

// ============================================================================
// Main solve
// ============================================================================

void MPPILocomotion::update(const RobotState& state)
{
    const auto t_start = std::chrono::steady_clock::now();

    if (!state.valid) {
        std::fill(last_act_cmd_, last_act_cmd_ + NUM_MUSCLES, 0.0);
        return;
    }

    // What this solve plans from: every rollout below starts here, with the
    // goal-facing orientation target held fixed across the whole batch (see
    // common/control_utils.h).
    solve_.state = state;
    std::memcpy(solve_.activation, real_act_, NUM_MUSCLES * sizeof(double));
    solve_.column = gait_column();
    solve_.phase  = solve_.column < 0 ? -1 : std::visit([](const auto& p) { return p.phase_index(); }, phases_);
    fill_gait_refs(solve_);
    const bool dwelling = std::visit([](const auto& p) { return p.dwelling(); }, phases_);
    goal_facing_quat(command().goal_pos, state.pos, dwelling, solve_.goal_quat);
    solve_.command = command();

    // Warm-start: shift trajectory_ forward by 1 step (see common/control_utils.h).
    const int stride = task_.horizon * NUM_MUSCLES;
    shift_trajectory(trajectory_, task_.horizon, NUM_MUSCLES);

    sample_actions();

    // MPPI's and the policy's samples alike, as gpc's PolicyAugmentedController
    // rolls out and weighs them together. The policy makes its samples on its
    // own thread (on the GPU, or one core) while MPPI's roll out; then its
    // samples roll out.
    const int n = total_samples();
    std::future<void> policy_samples;
    if (policy_) {
        policy_inputs();
        policy_samples = std::async(std::launch::async, &MPPILocomotion::sample_policy, this);
    }
    roll_out(0, task_.n_samples);
    if (policy_) {
        policy_samples.get();   // rethrows the policy's errors
        roll_out(task_.n_samples, n);
    }

    // Softmin weights (normalised), scaled by the range of MPPI's own samples
    // so the policy's can't flatten them (see softmin_weights()); cmin, ESS and
    // the group minima are diagnostics only.
    std::vector<double> weights;
    const double cmin = softmin_weights(costs_, task_.lambda, weights, task_.n_samples);

    double w_sq = 0.0;
    for (double w : weights) w_sq += w * w;
    sample_min_ = cmin;
    ess_        = 1.0 / w_sq;
    policy_weight_ = policy_ ? std::accumulate(weights.begin() + task_.n_samples, weights.end(), 0.0)
                             : std::numeric_limits<double>::quiet_NaN();

    // Each group's best sample: its cost, cost terms, and distance from the gait reference.
    const double    nan = std::numeric_limits<double>::quiet_NaN();
    const CostTerms no_terms{nan, nan, nan, nan, nan, nan, nan, nan};
    const int mppi_best   = best_sample(costs_, 0, task_.n_samples);
    const int policy_best = best_sample(costs_, task_.n_samples, n);
    mppi_min_            = mppi_best   < 0 ? nan      : costs_[mppi_best];
    policy_min_          = policy_best < 0 ? nan      : costs_[policy_best];
    mppi_best_terms_     = mppi_best   < 0 ? no_terms : sample_terms_[mppi_best];
    policy_best_terms_   = policy_best < 0 ? no_terms : sample_terms_[policy_best];
    ref_dev_mppi_best_   = mppi_best   < 0 ? nan      : ref_deviation(&actions_[mppi_best * stride]);
    ref_dev_policy_best_ = policy_best < 0 ? nan      : ref_deviation(&actions_[policy_best * stride]);

    // Weighted average update. actions_ is already clamped (sample_actions(), sample_policy()).
    std::vector<double> new_traj(stride, 0.0);
    for (int s = 0; s < n; ++s) {
        const double w = weights[s];
        for (int idx = 0; idx < stride; ++idx)
            new_traj[idx] += w * actions_[s * stride + idx];
    }
    for (auto& v : new_traj) v = std::clamp(v, 0.0, 1.0);
    trajectory_ = std::move(new_traj);
    ref_dev_plan_ = ref_deviation(trajectory_.data());

    // Cost breakdown logging — every 50 updates (0.5 s of sim time at dt = 0.01).
    static constexpr int LOG_INTERVAL = 50;
    if (++log_counter_ % LOG_INTERVAL == 0) {
        const CostTerms c = plan_cost();
        const std::vector<const char*> names  = cost_term_names(cost_type_);
        const std::vector<double>      values = cost_term_values(cost_type_, c);
        std::printf("[cost]");
        for (size_t i = 0; i < names.size(); ++i) std::printf("  %s=%6.1f", names[i], values[i]);
        std::printf("  | sample_min=%6.1f  dt=%.1fms\n", cmin, last_compute_ms_);
    }

    // Output: step 0 of the weighted-mean trajectory, held by actuate() until the next update().
    std::memcpy(last_act_cmd_, trajectory_.data(), NUM_MUSCLES * sizeof(double));

    std::visit([](auto& p) { if (p.active_gait()) p.active_gait()->advance(); }, phases_);

    last_compute_ms_ = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
}

