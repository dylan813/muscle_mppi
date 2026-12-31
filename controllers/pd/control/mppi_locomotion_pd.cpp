#include "mppi_locomotion_pd.h"
#include "../../common/control_utils.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <future>
#include <limits>
#include <numeric>
#include <omp.h>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace pd {

// Cost-shaping PD gains for the control-effort term (RTWholeBodyMPPI's
// hardcoded kp = 50, kd = 3 — see step_cost() for why these differ from the
// actuator's own gains).
static constexpr double kCostKp = 50.0;
static constexpr double kCostKd = 3.0;

// ============================================================================
// Constructor
// ============================================================================

// Per-joint weights `key` of block c into w; left at 0 when c has no such key.
static void load_joint_weights(const YAML::Node& c, const char* key, double w[NUM_JOINTS])
{
    if (!c[key]) return;
    for (int j = 0; j < NUM_JOINTS; ++j) w[j] = c[key][j].as<double>();
}

// Cost block keys that were renamed, as (old, new). Loading skips unknown
// keys, so an old one would otherwise leave its weights at 0.
static const std::pair<const char*, const char*> kRenamedCostKeys[] = {
    {"gait_ref_weights", "joint"}, {"gait_ref", "joint"}, {"joint_vel_weights", "joint_vel"},
    {"control_effort_weights", "torque"}};

MPPILocomotionPD::MPPILocomotionPD(const std::string& task_name, const std::string& yaml_path, CostType cost_type)
    : BaseMPPIPD(load_task(task_name, yaml_path)), cost_type_(cost_type)
{
    pd_ = task_.pd;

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
        cost_.pos_x       = c["pos_x"]       ? c["pos_x"].as<double>()       : 0.0;
        cost_.pos_y       = c["pos_y"]       ? c["pos_y"].as<double>()       : 0.0;
        cost_.pos_z       = c["pos_z"]       ? c["pos_z"].as<double>()       : 0.0;
        cost_.orientation = c["orientation"] ? c["orientation"].as<double>() : 0.0;
        cost_.vel_x       = c["vel_x"]       ? c["vel_x"].as<double>()       : 0.0;
        cost_.vel_y       = c["vel_y"]       ? c["vel_y"].as<double>()       : 0.0;
        cost_.vel_z       = c["vel_z"]       ? c["vel_z"].as<double>()       : 0.0;
        cost_.ang_vel     = c["ang_vel"]     ? c["ang_vel"].as<double>()     : 0.0;

        if (cost_type_ == CostType::Activation) {
            load_joint_weights(c, "activation", cost_.activation_weights);

            // The muscles come from the muscle variant's task of the same
            // name, so both variants score with one set of parameters.
            if (!c["muscle_yaml"])
                throw std::runtime_error("Task '" + task_name + "': cost_activation needs muscle_yaml, the task file "
                                         "whose '" + task_name + "' task has the muscle parameters");
            const std::string muscle_yaml = repo_path(c["muscle_yaml"].as<std::string>());
            muscle_ = load_muscle_params(load_task_node(task_name, muscle_yaml), task_name);
            feet_   = require_foot_geoms(model_);
            std::printf("[pd] activation cost: muscle parameters %s from %s\n",
                        muscle_fingerprint(muscle_).c_str(), muscle_yaml.c_str());
        } else {
            load_joint_weights(c, "joint",     cost_.gait_ref_weights);
            load_joint_weights(c, "joint_vel", cost_.joint_vel_weights);
            load_joint_weights(c, "torque",    cost_.control_effort_weights);
        }
    }

    // Load the task's gaits and activate phase 0 (see PhaseSequencer::init()),
    // then apply phase 0's noise override against the YAML baseline. A phase's
    // desired_gait label is the joint-space table gait_gen/gaits/<label>.tsv
    // (gait_table_path(), common/gait.h). The joint cost tracks it as is; the
    // activation cost tracks its activation version, made current for this
    // table and these muscles first. A gait_path override is a joint-space
    // table, so only the joint cost takes one.
    std::memcpy(base_noise_sigma_, task_.noise_sigma, sizeof(base_noise_sigma_));
    if (cost_type_ == CostType::Activation) {
        for (const TaskPhase& p : task_.phases) {
            if (!p.gait_path.empty())
                throw std::runtime_error("Task '" + task_name + "': gait_path " + p.gait_path
                                         + " is a joint-space table; the activation cost tracks desired_gait's activation gait");
            ensure_activation_gait(p.desired_gait, muscle_);
        }
        phases_.emplace<ActivationPhases>().init(task_.phases, activation_gait_path);
    } else {
        phases_.emplace<JointPhases>().init(task_.phases, gait_table_path);
    }
    apply_phase_noise();

    // Seed trajectory_ and real_q_des_ with the task's nominal pose — sensible
    // cold-start for a joint-position action space (the nominal pose is already
    // a valid joint-angle target; the muscle variant instead inverts the settled
    // stand-up's holding torques into activations).
    for (int t = 0; t < task_.horizon; ++t)
        for (int j = 0; j < NUM_JOINTS; ++j)
            trajectory_[t * NUM_JOINTS + j] = task_.nominal_pose[j];
    std::memcpy(real_q_des_, task_.nominal_pose, sizeof(real_q_des_));
    std::memcpy(real_q_filt_, task_.nominal_pose, sizeof(real_q_filt_));

    // Motor (common/motor.h): its velocity feedback is the PD law's kd (plus
    // any driver kd). From here on it applies the torque limits, and its
    // implicit share joins the joint damping MuJoCo integrates.
    {
        double kd[NUM_JOINTS], lo[NUM_JOINTS], hi[NUM_JOINTS];
        for (int j = 0; j < NUM_JOINTS; ++j) {
            kd[j] = pd_.kd[j] + task_.motor.driver_kd[j];
            lo[j] = model_->actuator_ctrlrange[2 * j];
            hi[j] = model_->actuator_ctrlrange[2 * j + 1];
        }
        motor_.init(task_.motor, kd, lo, hi);
        for (int j = 0; j < NUM_JOINTS; ++j) {
            model_->dof_damping[act_qvel_adr_[j]] += motor_.implicit_damping(j);
            model_->actuator_ctrllimited[j] = 0;
        }
    }

    if (pd_.activation_dynamics)
        std::printf("[pd] activation dynamics on q_des: act_bandwidth %.4g /s (alpha %.4g per %.4g ms step, time constant %.4g ms)\n",
                    pd_.act_bandwidth, filter_alpha(pd_.act_bandwidth, task_.motor.physics_dt),
                    1000.0 * task_.motor.physics_dt, 1000.0 / pd_.act_bandwidth);

    if (!task_.policy.path.empty()) {
        const PolicyShape shape{task_.horizon, knot_x_, OBS_BASE_DIM, "num_joints", NUM_JOINTS};
        policy_ = std::make_unique<FlowPolicy>(task_.policy.path, shape, task_.policy.device);
        policy_->warm_up(task_.policy.num_samples);
    }
}

void MPPILocomotionPD::proportional_torques(const double q_des[NUM_JOINTS], double q_filt[NUM_JOINTS],
                                            const double q[NUM_JOINTS], double tau_out[NUM_JOINTS]) const
{
    // Plain PD copies q_des rather than filtering with alpha = 1, which can
    // differ from q_des in the last bit.
    if (pd_.activation_dynamics)
        activation_dynamics(q_des, q_filt, NUM_JOINTS, filter_alpha(pd_.act_bandwidth, task_.motor.physics_dt));
    else
        std::memcpy(q_filt, q_des, NUM_JOINTS * sizeof(double));

    for (int j = 0; j < NUM_JOINTS; ++j)
        tau_out[j] = pd_.kp[j] * (q_filt[j] - q[j]);
}

void MPPILocomotionPD::step_model(mjData* d, const double q_des[NUM_JOINTS], double q_filt[NUM_JOINTS]) const
{
    for (int i = 0; i < task_.motor.substeps; ++i) {
        double q[NUM_JOINTS], dq[NUM_JOINTS], tau[NUM_JOINTS], ctrl[NUM_JOINTS], tau_cmd[NUM_JOINTS];
        for (int j = 0; j < NUM_JOINTS; ++j) {
            q[j]  = d->qpos[act_qpos_adr_[j]];
            dq[j] = d->qvel[act_qvel_adr_[j]];
        }

        proportional_torques(q_des, q_filt, q, tau);
        motor_.command(tau, dq, ctrl, tau_cmd);

        for (int j = 0; j < model_->nu; ++j) d->ctrl[j] = 0.0;
        for (int j = 0; j < NUM_JOINTS; ++j) d->ctrl[j] = ctrl[j];

        mj_step(model_, d);
    }
}

void MPPILocomotionPD::actuate(const RobotState& state, double ctrl[NUM_JOINTS])
{
    double tau[NUM_JOINTS];
    proportional_torques(real_q_des_, real_q_filt_, state.q, tau);
    motor_.command(tau, state.dq, ctrl, last_tau_);

    std::memcpy(last_ctrl_, ctrl, NUM_JOINTS * sizeof(double));
}

void MPPILocomotionPD::apply_phase_noise()
{
    // Per-phase noise_sigma override, falling back to the task-level
    // baseline.
    const TaskPhase* p = std::visit([](const auto& s) { return s.current_phase(); }, phases_);
    if (p && p->has_noise_sigma)
        std::memcpy(task_.noise_sigma, p->noise_sigma, sizeof(task_.noise_sigma));
    else
        std::memcpy(task_.noise_sigma, base_noise_sigma_, sizeof(task_.noise_sigma));
}

// ============================================================================
// Rollout
// ============================================================================

double MPPILocomotionPD::rollout(int s)
{
    const int stride = task_.horizon * NUM_JOINTS;
    return rollout_plan(data_[s], &actions_[s * stride], solve_).total;
}

RolloutCostPD MPPILocomotionPD::rollout_plan(mjData* d, const double* plan, const RolloutContextPD& c)
{
    set_mj_state(d, c.state);

    double q_filt[NUM_JOINTS];
    std::memcpy(q_filt, c.q_filt, NUM_JOINTS * sizeof(double));

    double total_cost = 0.0;
    CostTermsPD terms;

    for (int t = 0; t < task_.horizon; ++t) {
        const double* q_des = &plan[t * NUM_JOINTS];
        step_model(d, q_des, q_filt);
        total_cost += step_cost(d, t, q_des, c, terms);
    }

    const bool valid = std::isfinite(total_cost);
    return {valid ? total_cost : 1e6, valid, terms};
}

double MPPILocomotionPD::plan_cost()
{
    return rollout_plan(data_[total_samples()], trajectory_.data(), solve_).total;
}

void MPPILocomotionPD::score_plans(const RolloutContextPD& c, const double* plans, int n, RolloutCostPD* out)
{
    const int stride = task_.horizon * NUM_JOINTS;
    if (cost_type_ == CostType::Activation) {
        if (c.gait_ref.size() != static_cast<size_t>(task_.horizon * NUM_MUSCLES))
            throw std::runtime_error("score_plans: the context's gait_ref is not horizon x NUM_MUSCLES");
        if (c.gait_forces.size() != static_cast<size_t>(task_.horizon * NUM_FOOT_FORCES))
            throw std::runtime_error("score_plans: the context's gait_forces is not horizon x NUM_FOOT_FORCES");
    } else if (c.gait_ref_q.size() != static_cast<size_t>(stride) || c.gait_ref_dq.size() != static_cast<size_t>(stride)) {
        throw std::runtime_error("score_plans: the context's joint gait references are not horizon x NUM_JOINTS");
    }

    // Each thread rolls out on its own mjData, so data_ stays as update() left it.
    #pragma omp parallel
    {
        mjData* d = mj_makeData(model_);
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < n; ++i) out[i] = rollout_plan(d, plans + i * stride, c);
        mj_deleteData(d);
    }
}

// ============================================================================
// Cost function
// ============================================================================

// Trunk-origin position (world frame) and trunk linear velocity (body-frame axes).
void MPPILocomotionPD::base_state(mjData* d, double pos[3], double vel_body[3]) const
{
    // Track the raw free-joint trunk origin, matching RTWholeBodyMPPI:
    // quadruped_cost_np's x[:, :3] is qpos[0:3] and x[:, 19:22] is qvel[0:3]
    // (mppi_locomotion.py:240, 287-288), taken straight out of the rollout
    // state — never a center-of-mass quantity. MuJoCo's free joint reports
    // qvel[0:3] in world axes, so rotate into the body frame by R^T, which is
    // what RTWholeBodyMPPI's batch_world_to_local_velocity does via
    // rotation.inv().apply() on the rollout state's own quaternion.
    //
    // The rotation is built from qpos[3:7], not d->xmat: step_cost() runs right
    // after mj_step(), which integrates qpos but leaves xmat at the pre-step
    // orientation, so xmat would rotate this step's velocity by last step's
    // orientation.
    pos[0] = d->qpos[0];
    pos[1] = d->qpos[1];
    pos[2] = d->qpos[2];

    double rot[9];
    mju_quat2Mat(rot, d->qpos + 3);
    world_to_body(rot, d->qvel, vel_body);
}

double MPPILocomotionPD::step_cost(mjData* d, int t, const double q_des[NUM_JOINTS],
                                   const RolloutContextPD& c, CostTermsPD& terms) const
{
    const CostWeights& w = cost_;
    double cost = 0.0;

    // Each term goes into cost in the original order (the total must not change)
    // and into its own entry of terms.
    const auto add = [&cost](double& term, double value) { cost += value; term += value; };

    double pos[3], vel_body[3];
    base_state(d, pos, vel_body);

    add(terms.pos, w.pos_x * std::abs(pos[0] - c.command.goal_pos[0]));
    add(terms.pos, w.pos_y * std::abs(pos[1] - c.command.goal_pos[1]));
    add(terms.pos, w.pos_z * std::abs(pos[2] - c.command.goal_pos[2]));

    const double q_dot  = d->qpos[3]*c.goal_quat[0] + d->qpos[4]*c.goal_quat[1]
                         + d->qpos[5]*c.goal_quat[2] + d->qpos[6]*c.goal_quat[3];
    const double q_dist = 1.0 - std::abs(q_dot);
    add(terms.orient, w.orientation * q_dist * q_dist);

    if (w.vel_x > 0.0 || w.vel_y > 0.0 || w.vel_z > 0.0) {
        const double ex = vel_body[0] - c.command.vx;
        const double ey = vel_body[1] - c.command.vy;
        add(terms.vel, w.vel_x * ex*ex + w.vel_y * ey*ey + w.vel_z * vel_body[2]*vel_body[2]);
    }

    if (w.ang_vel > 0.0) {
        const double wx = d->qvel[3], wy = d->qvel[4], wz = d->qvel[5];
        add(terms.ang_vel, w.ang_vel * (wx*wx + wy*wy + wz*wz));
    }

    if (cost_type_ == CostType::Activation) {
        add(terms.activation, activation_gait_cost(model_, d, feet_, act_qpos_adr_, act_qvel_adr_, muscle_,
                                                   w.activation_weights, &c.gait_ref[t * NUM_MUSCLES],
                                                   &c.gait_forces[t * NUM_FOOT_FORCES]));
        return cost;
    }

    const double* gait_ref_q  = &c.gait_ref_q[t * NUM_JOINTS];
    const double* gait_ref_dq = &c.gait_ref_dq[t * NUM_JOINTS];

    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (w.gait_ref_weights[j] == 0.0) continue;
        const double q_j = d->qpos[act_qpos_adr_[j]];
        const double e   = q_j - gait_ref_q[j];
        add(terms.gait, w.gait_ref_weights[j] * e * e);
    }

    // Joint-velocity gait tracking (mirrors RTWholeBodyMPPI's Q_diag[25:37]).
    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (w.joint_vel_weights[j] == 0.0) continue;
        const double dq_j = d->qvel[act_qvel_adr_[j]];
        const double e    = dq_j - gait_ref_dq[j];
        add(terms.joint_vel, w.joint_vel_weights[j] * e * e);
    }

    // Control-effort regularization (RTWholeBodyMPPI's R_diag term), computed
    // exactly as quadruped_cost_np does it (mppi_locomotion.py:220-221, 236):
    //     kp = 50; kd = 3
    //     u_error = kp * (u - x_joint) - kd * v_joint
    // Two deliberate details, both matching the reference rather than this
    // task's own actuator: (1) the cost uses kp=50, NOT the 55 the physical
    // actuator applies — RTWholeBodyMPPI hardcodes a separate cost-shaping
    // gain pair and we mirror it rather than "correcting" it; (2) x_joint /
    // v_joint are the POST-step joint state (Python scores the rollout state
    // recorded after the control was applied), which is what d holds here
    // since step_cost() runs after mj_step().
    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (w.control_effort_weights[j] == 0.0) continue;
        const double u_error = kCostKp * (q_des[j] - d->qpos[act_qpos_adr_[j]])
                             - kCostKd * d->qvel[act_qvel_adr_[j]];
        add(terms.effort, w.control_effort_weights[j] * u_error * u_error);
    }

    return cost;
}

// ============================================================================
// Policy samples
// ============================================================================

void MPPILocomotionPD::observation(double y[OBS_BASE_DIM]) const
{
    build_base_observation(solve_.state, command().goal_pos, y);
}

void MPPILocomotionPD::policy_inputs()
{
    const int K      = task_.policy.num_samples;
    const int stride = task_.horizon * NUM_JOINTS;

    observation(policy_y_);

    policy_prev_.resize(K * stride);
    for (int k = 0; k < K; ++k) std::copy(trajectory_.begin(), trajectory_.end(), policy_prev_.begin() + k * stride);
    policy_noise_.resize(K * task_.n_knots * NUM_JOINTS);
    for (double& v : policy_noise_) v = normal_(rng_);
}

void MPPILocomotionPD::sample_policy()
{
    const int K      = task_.policy.num_samples;
    const int stride = task_.horizon * NUM_JOINTS;

    // Clamped as every sample is (gpc: hydrax clips all samples, policy's included).
    double* plans = &actions_[task_.n_samples * stride];
    policy_->sample(policy_y_, K, policy_prev_.data(), policy_noise_.data(), task_.policy.warm_start, plans);
    for (int i = 0; i < K * stride; ++i) {
        const int j = i % NUM_JOINTS;
        plans[i] = std::clamp(plans[i], action_lo_[j], action_hi_[j]);
    }
}

void MPPILocomotionPD::roll_out(const std::future<void>& policy_samples)
{
    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < total_samples(); ++s) {
        if (s >= task_.n_samples) policy_samples.wait();
        costs_[s] = rollout(s);
    }
}

// Lowest of costs[begin, end), or NaN for an empty range.
static double lowest(const std::vector<double>& costs, int begin, int end)
{
    if (begin == end) return std::numeric_limits<double>::quiet_NaN();
    return *std::min_element(costs.begin() + begin, costs.begin() + end);
}

// ============================================================================
// Main solve
// ============================================================================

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

void MPPILocomotionPD::fill_gait_refs(RolloutContextPD& c) const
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

void MPPILocomotionPD::update(const RobotState& state)
{
    const auto t_start = std::chrono::steady_clock::now();

    // Invalid state: actuate() keeps holding the last joint target.
    if (!state.valid) return;

    // What this solve plans from: every rollout below starts here, with the
    // goal-facing orientation target held fixed across the whole batch (see
    // common/control_utils.h).
    solve_.state = state;
    std::memcpy(solve_.q_filt, real_q_filt_, NUM_JOINTS * sizeof(double));
    solve_.column = gait_column();
    solve_.phase  = solve_.column < 0 ? -1 : std::visit([](const auto& p) { return p.phase_index(); }, phases_);
    fill_gait_refs(solve_);
    const bool dwelling = std::visit([](const auto& p) { return p.dwelling(); }, phases_);
    goal_facing_quat(command().goal_pos, state.pos, dwelling, solve_.goal_quat);
    solve_.command = command();

    // Warm-start: shift trajectory_ forward by 1 step (see common/control_utils.h).
    const int stride = task_.horizon * NUM_JOINTS;
    shift_trajectory(trajectory_, task_.horizon, NUM_JOINTS);

    sample_actions();

    // MPPI's and the policy's samples alike, as gpc's PolicyAugmentedController
    // rolls out and weighs them together. The policy makes its samples on its
    // own thread (on the GPU, or one core) while MPPI's roll out; its samples
    // roll out after them.
    const int n = total_samples();
    std::future<void> policy_samples;
    if (policy_) {
        policy_inputs();
        policy_samples = std::async(std::launch::async, &MPPILocomotionPD::sample_policy, this);
    }
    roll_out(policy_samples);
    if (policy_) policy_samples.get();   // rethrows the policy's errors

    // Softmin weights (normalised), scaled by the range of MPPI's own samples
    // so the policy's can't flatten them (see softmin_weights()); cmin, ESS and
    // the group minima are diagnostics only.
    std::vector<double> weights;
    const double cmin = softmin_weights(costs_, task_.lambda, weights, task_.n_samples);

    double w_sq = 0.0;
    for (double w : weights) w_sq += w * w;
    ess_           = 1.0 / w_sq;
    mppi_min_      = lowest(costs_, 0, task_.n_samples);
    policy_min_    = lowest(costs_, task_.n_samples, n);
    policy_weight_ = policy_ ? std::accumulate(weights.begin() + task_.n_samples, weights.end(), 0.0)
                             : std::numeric_limits<double>::quiet_NaN();

    // Weighted average update. actions_ is already clamped (built in
    // sample_actions()/sample_actions_cubic() and sample_policy()), so no per-sample re-clamp
    // here — matches RTWholeBodyMPPI's perturb_action() clipping once and
    // reusing that same array for both rollout and this weighted average.
    std::vector<double> new_traj(stride, 0.0);
    for (int s = 0; s < n; ++s) {
        const double w = weights[s];
        for (int t = 0; t < task_.horizon; ++t)
            for (int j = 0; j < NUM_JOINTS; ++j) {
                const int idx = t * NUM_JOINTS + j;
                new_traj[idx] += w * actions_[s * stride + idx];
            }
    }
    for (int t = 0; t < task_.horizon; ++t)
        for (int j = 0; j < NUM_JOINTS; ++j) {
            const int idx = t * NUM_JOINTS + j;
            new_traj[idx] = std::clamp(new_traj[idx], action_lo_[j], action_hi_[j]);
        }
    trajectory_ = std::move(new_traj);

    // Cost breakdown logging — every 50 updates (0.5 s of sim time at dt = 0.01).
    static constexpr int LOG_INTERVAL = 50;
    if (++log_counter_ % LOG_INTERVAL == 0) {
        const CostTermsPD c = rollout_plan(data_[n], trajectory_.data(), solve_).terms;
        std::printf("[cost]  pos=%6.1f  orientation=%6.1f  vel=%6.1f  ang_vel=%6.1f", c.pos, c.orient, c.vel, c.ang_vel);
        if (cost_type_ == CostType::Activation)
            std::printf("  activation=%6.1f", c.activation);
        else
            std::printf("  joint=%6.1f  joint_vel=%6.1f  torque=%6.1f", c.gait, c.joint_vel, c.effort);
        std::printf("  | sample_min=%6.1f  dt=%.1fms\n", cmin, last_compute_ms_);
    }

    // Output: step 0 of the weighted-mean trajectory, held by actuate() until the next update().
    for (int j = 0; j < NUM_JOINTS; ++j) real_q_des_[j] = trajectory_[j];

    std::visit([](auto& p) { if (p.active_gait()) p.active_gait()->advance(); }, phases_);

    last_compute_ms_ = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
}

}  // namespace pd
