#include "mppi_locomotion_pd.h"
#include "../../common/activation_dynamics.h"
#include "../../common/control_utils.h"
#include "../../common/harness.h"   // settle_standing() for the motor's holding torque

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <omp.h>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

// Cost-shaping PD gains for the control-effort term (RTWholeBodyMPPI's
// hardcoded kp = 50, kd = 3 — see step_cost() for why these differ from the
// actuator's own gains). Shared by step_cost() and the [cost] log in update().
static constexpr double kCostKp = 50.0;
static constexpr double kCostKd = 3.0;

// ============================================================================
// Constructor
// ============================================================================

MPPILocomotionPD::MPPILocomotionPD(const std::string& task_name, const std::string& yaml_path)
    : BaseMPPIPD(load_task(task_name, yaml_path))
{
    pd_ = task_.pd;

    {
        YAML::Node root = YAML::LoadFile(yaml_path);
        const YAML::Node& c = root[task_name]["cost"];
        cost_.pos_x       = c["pos_x"]       ? c["pos_x"].as<double>()       : 0.0;
        cost_.pos_y       = c["pos_y"]       ? c["pos_y"].as<double>()       : 0.0;
        cost_.pos_z       = c["pos_z"]       ? c["pos_z"].as<double>()       : 0.0;
        cost_.orientation = c["orientation"] ? c["orientation"].as<double>() : 0.0;
        cost_.vel_x       = c["vel_x"]       ? c["vel_x"].as<double>()       : 0.0;
        cost_.vel_y       = c["vel_y"]       ? c["vel_y"].as<double>()       : 0.0;
        cost_.vel_z       = c["vel_z"]       ? c["vel_z"].as<double>()       : 0.0;
        cost_.ang_vel     = c["ang_vel"]     ? c["ang_vel"].as<double>()     : 0.0;
        if (c["gait_ref_weights"]) {
            const auto& gw = c["gait_ref_weights"];
            for (int j = 0; j < NUM_JOINTS; ++j)
                cost_.gait_ref_weights[j] = gw[j].as<double>();
        }
        if (c["joint_vel_weights"]) {
            const auto& jv = c["joint_vel_weights"];
            for (int j = 0; j < NUM_JOINTS; ++j)
                cost_.joint_vel_weights[j] = jv[j].as<double>();
        }
        if (c["control_effort_weights"]) {
            const auto& ce = c["control_effort_weights"];
            for (int j = 0; j < NUM_JOINTS; ++j)
                cost_.control_effort_weights[j] = ce[j].as<double>();
        }
    }

    // Load the task's gaits and activate phase 0 (see PhaseSequencer::init()),
    // then apply phase 0's noise override against the YAML baseline. A phase's
    // desired_gait label is the joint-space table gait_gen/gaits/<label>.tsv
    // (gait_table_path(), common/gait.h), tracked as is.
    std::memcpy(base_noise_sigma_act_, task_.noise_sigma_act, sizeof(base_noise_sigma_act_));
    phases_.init(task_.phases, gait_table_path);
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

    solve_.gait_ref_q.assign(task_.horizon * NUM_JOINTS, 0.0);
    solve_.gait_ref_dq.assign(task_.horizon * NUM_JOINTS, 0.0);

    // Motor (common/motor.h): its velocity feedback is the PD law's kd (plus
    // any driver kd), and it starts out applying the torque that holds the
    // settled stand-up. From here on it applies the torque limits, and its
    // implicit share joins the joint damping MuJoCo integrates.
    {
        const StandingEquilibrium stand = settle_standing(model_, task_.spawn_height_offset);
        double kd[NUM_JOINTS], lo[NUM_JOINTS], hi[NUM_JOINTS];
        for (int j = 0; j < NUM_JOINTS; ++j) {
            kd[j] = pd_.kd[j] + task_.motor.driver_kd[j];
            lo[j] = model_->actuator_ctrlrange[2 * j];
            hi[j] = model_->actuator_ctrlrange[2 * j + 1];
        }
        motor_.init(task_.motor, kd, lo, hi);
        motor_.settle(stand.tau, real_motor_);
        for (int j = 0; j < NUM_JOINTS; ++j) {
            model_->dof_damping[act_qvel_adr_[j]] += motor_.implicit_damping(j);
            model_->actuator_ctrllimited[j] = 0;
        }
    }

    if (pd_.activation_dynamics)
        std::printf("[pd] activation dynamics on q_des: act_bandwidth %.4g /s (alpha %.4g per %.4g ms step, time constant %.4g ms)\n",
                    pd_.act_bandwidth, filter_alpha(pd_.act_bandwidth, task_.motor.physics_dt),
                    1000.0 * task_.motor.physics_dt, 1000.0 / pd_.act_bandwidth);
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

void MPPILocomotionPD::step_model(mjData* d, const double q_des[NUM_JOINTS], double q_filt[NUM_JOINTS],
                                  MotorState& motor) const
{
    for (int i = 0; i < task_.motor.substeps; ++i) {
        double q[NUM_JOINTS], dq[NUM_JOINTS], tau[NUM_JOINTS], ctrl[NUM_JOINTS], tau_cmd[NUM_JOINTS];
        for (int j = 0; j < NUM_JOINTS; ++j) {
            q[j]  = d->qpos[act_qpos_adr_[j]];
            dq[j] = d->qvel[act_qvel_adr_[j]];
        }

        proportional_torques(q_des, q_filt, q, tau);
        motor_.command(tau, dq, motor, ctrl, tau_cmd);

        for (int j = 0; j < model_->nu; ++j) d->ctrl[j] = 0.0;
        for (int j = 0; j < NUM_JOINTS; ++j) d->ctrl[j] = ctrl[j];

        mj_step(model_, d);

        for (int j = 0; j < NUM_JOINTS; ++j) dq[j] = d->qvel[act_qvel_adr_[j]];
        motor_.applied(ctrl, dq, motor);
    }
}

void MPPILocomotionPD::actuate(const RobotState& state, double ctrl[NUM_JOINTS])
{
    settle_motor(state);

    double tau[NUM_JOINTS];
    proportional_torques(real_q_des_, real_q_filt_, state.q, tau);
    motor_.command(tau, state.dq, real_motor_, ctrl, last_tau_);

    std::memcpy(pending_ctrl_, ctrl, NUM_JOINTS * sizeof(double));
    pending_ = true;
}

void MPPILocomotionPD::settle_motor(const RobotState& state)
{
    if (!pending_) return;
    motor_.applied(pending_ctrl_, state.dq, real_motor_);
    pending_ = false;
}

void MPPILocomotionPD::apply_phase_noise()
{
    // Per-phase noise_sigma_act override, falling back to the task-level
    // baseline.
    const TaskPhase* p = phases_.current_phase();
    if (p && p->has_noise_sigma_act)
        std::memcpy(task_.noise_sigma_act, p->noise_sigma_act, sizeof(task_.noise_sigma_act));
    else
        std::memcpy(task_.noise_sigma_act, base_noise_sigma_act_, sizeof(task_.noise_sigma_act));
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
    MotorState motor = c.motor;

    double total_cost = 0.0;
    CostTermsPD terms;

    for (int t = 0; t < task_.horizon; ++t) {
        const double* q_des = &plan[t * NUM_JOINTS];
        step_model(d, q_des, q_filt, motor);
        total_cost += step_cost(d, &c.gait_ref_q[t * NUM_JOINTS], &c.gait_ref_dq[t * NUM_JOINTS], q_des, c, terms);
    }

    const bool valid = std::isfinite(total_cost);
    return {valid ? total_cost : 1e6, valid, terms};
}

double MPPILocomotionPD::plan_cost()
{
    return rollout_plan(data_[task_.n_samples], trajectory_.data(), solve_).total;
}

void MPPILocomotionPD::score_plans(const RolloutContextPD& c, const double* plans, int n, RolloutCostPD* out)
{
    const int stride = task_.horizon * NUM_JOINTS;
    if (c.gait_ref_q.size() != static_cast<size_t>(stride) || c.gait_ref_dq.size() != static_cast<size_t>(stride))
        throw std::runtime_error("score_plans: the context's gait references are not horizon x NUM_JOINTS");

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

double MPPILocomotionPD::step_cost(mjData* d, const double gait_ref_q[NUM_JOINTS],
                                   const double gait_ref_dq[NUM_JOINTS],
                                   const double q_des[NUM_JOINTS], const RolloutContextPD& c,
                                   CostTermsPD& terms) const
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
    // since step_cost() runs after mj_step(). kCostKp/kCostKd are defined at
    // the top of this file so the [cost] log in update() uses the same pair.
    for (int j = 0; j < NUM_JOINTS; ++j) {
        if (w.control_effort_weights[j] == 0.0) continue;
        const double u_error = kCostKp * (q_des[j] - d->qpos[act_qpos_adr_[j]])
                             - kCostKd * d->qvel[act_qvel_adr_[j]];
        add(terms.effort, w.control_effort_weights[j] * u_error * u_error);
    }

    return cost;
}

// ============================================================================
// Main solve
// ============================================================================

void MPPILocomotionPD::update(const RobotState& state)
{
    const auto t_start = std::chrono::steady_clock::now();

    settle_motor(state);

    // Invalid state: actuate() keeps holding the last joint target.
    if (!state.valid) return;

    // What this solve plans from: every rollout below starts here, with the
    // goal-facing orientation target held fixed across the whole batch (see
    // common/control_utils.h).
    solve_.state = state;
    std::memcpy(solve_.q_filt, real_q_filt_, NUM_JOINTS * sizeof(double));
    solve_.motor = real_motor_;
    for (int t = 0; t < task_.horizon; ++t) {
        double* ref_q  = &solve_.gait_ref_q[t * NUM_JOINTS];
        double* ref_dq = &solve_.gait_ref_dq[t * NUM_JOINTS];
        std::fill(ref_q, ref_q + NUM_JOINTS, 0.0);
        std::fill(ref_dq, ref_dq + NUM_JOINTS, 0.0);
        if (phases_.active_gait()) phases_.active_gait()->get_phase(t, ref_q, ref_dq);
    }
    goal_facing_quat(command().goal_pos, state.pos, phases_.dwelling(), solve_.goal_quat);
    solve_.command = command();

    // Warm-start: shift trajectory_ forward by 1 step (see common/control_utils.h).
    const int stride = task_.horizon * NUM_JOINTS;
    shift_trajectory(trajectory_, task_.horizon, NUM_JOINTS);

    sample_actions();

    #pragma omp parallel for schedule(dynamic)
    for (int s = 0; s < task_.n_samples; ++s)
        costs_[s] = rollout(s);

    // Softmin weights (normalised); cmin logged below as a diagnostic only.
    std::vector<double> weights;
    const double cmin = softmin_weights(costs_, task_.lambda, weights);

    // Weighted average update. actions_ is already clamped (built in
    // sample_actions()/sample_actions_cubic()), so no per-sample re-clamp
    // here — matches RTWholeBodyMPPI's perturb_action() clipping once and
    // reusing that same array for both rollout and this weighted average.
    std::vector<double> new_traj(stride, 0.0);
    for (int s = 0; s < task_.n_samples; ++s) {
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
        mjData* dl = data_[task_.n_samples];
        set_mj_state(dl, state);
        double q_filt_l[NUM_JOINTS];
        std::memcpy(q_filt_l, real_q_filt_, NUM_JOINTS * sizeof(double));
        MotorState motor_l = real_motor_;

        double c_pos = 0, c_orient = 0, c_vel = 0, c_gait = 0, c_jvel = 0, c_effort = 0;

        for (int t = 0; t < task_.horizon; ++t) {
            double q_l[NUM_JOINTS], dq_l[NUM_JOINTS];
            for (int j = 0; j < NUM_JOINTS; ++j) {
                q_l[j]  = dl->qpos[act_qpos_adr_[j]];
                dq_l[j] = dl->qvel[act_qvel_adr_[j]];
            }
            step_model(dl, &trajectory_[t * NUM_JOINTS], q_filt_l, motor_l);

            double lpos[3], lvel[3];
            base_state(dl, lpos, lvel);
            c_pos += cost_.pos_x * std::abs(lpos[0] - command().goal_pos[0]);
            c_pos += cost_.pos_y * std::abs(lpos[1] - command().goal_pos[1]);
            c_pos += cost_.pos_z * std::abs(lpos[2] - command().goal_pos[2]);

            const double q_dot_l  = dl->qpos[3]*solve_.goal_quat[0] + dl->qpos[4]*solve_.goal_quat[1]
                                   + dl->qpos[5]*solve_.goal_quat[2] + dl->qpos[6]*solve_.goal_quat[3];
            const double q_dist = 1.0 - std::abs(q_dot_l);
            c_orient += cost_.orientation * q_dist * q_dist;

            if (cost_.vel_x > 0.0 || cost_.vel_y > 0.0 || cost_.vel_z > 0.0) {
                c_vel += cost_.vel_x * (lvel[0] - command().vx)*(lvel[0] - command().vx)
                       + cost_.vel_y * (lvel[1] - command().vy)*(lvel[1] - command().vy)
                       + cost_.vel_z * lvel[2]*lvel[2];
            }

            if (cost_.ang_vel > 0.0) {
                const double wx = dl->qvel[3], wy = dl->qvel[4], wz = dl->qvel[5];
                c_vel += cost_.ang_vel * (wx*wx + wy*wy + wz*wz);
            }

            if (phases_.active_gait()) {
                double gref_q[NUM_JOINTS] = {}, gref_dq[NUM_JOINTS] = {};
                phases_.active_gait()->get_phase(t, gref_q, gref_dq);
                for (int j = 0; j < NUM_JOINTS; ++j) {
                    if (cost_.gait_ref_weights[j] == 0.0) continue;
                    const double e = q_l[j] - gref_q[j];
                    c_gait += cost_.gait_ref_weights[j] * e * e;
                }
                for (int j = 0; j < NUM_JOINTS; ++j) {
                    if (cost_.joint_vel_weights[j] == 0.0) continue;
                    const double e = dq_l[j] - gref_dq[j];
                    c_jvel += cost_.joint_vel_weights[j] * e * e;
                }
            }

            for (int j = 0; j < NUM_JOINTS; ++j) {
                if (cost_.control_effort_weights[j] == 0.0) continue;
                // Same cost-shaping gains + post-step state as step_cost().
                const double u_error = kCostKp * (trajectory_[t * NUM_JOINTS + j]
                                                  - dl->qpos[act_qpos_adr_[j]])
                                     - kCostKd * dl->qvel[act_qvel_adr_[j]];
                c_effort += cost_.control_effort_weights[j] * u_error * u_error;
            }
        }

        std::printf("[cost] pos=%6.1f  orient=%6.1f  vel=%6.1f  gait=%6.1f  jvel=%6.1f  effort=%6.1f  | sample_min=%6.1f  dt=%.1fms\n",
                    c_pos, c_orient, c_vel, c_gait, c_jvel, c_effort, cmin, last_compute_ms_);
    }

    // Output: step 0 of the weighted-mean trajectory, held by actuate() until the next update().
    for (int j = 0; j < NUM_JOINTS; ++j) real_q_des_[j] = trajectory_[j];

    if (phases_.active_gait()) phases_.active_gait()->advance();

    last_compute_ms_ = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
}
