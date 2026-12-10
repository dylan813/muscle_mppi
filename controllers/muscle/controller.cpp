// Real-time controller: MPPILocomotion driving a robot over DDS, either the
// unitree_mujoco simulator on this PC (interface "lo") or the Go2.
//
//   ./controller [interface] [task] [yaml] --cost <activation|joint> [--name <run>] [--plan-cost] [--tick-log] [--no-gif]
//
// --cost (required) picks the cost MPPI plans with, as sync_sim_controller's.
//
// After Enter it stands the robot up (common/harness.h), then runs one control
// step per task dt of the robot's clock (LowState tick, ms): read the state,
// advance_phase(), update(), read the newest state, actuate() on it, send. A
// grid point reached before the previous step's command went out is skipped,
// not made up. It stops as run_sim() does — a fall, then (end_on: success) the
// task complete, then sim_duration — or on Ctrl-C, and leaves the robot a safe
// command (RunEnd). The robot reports the IMU's position and velocity; the
// controller works with the trunk origin's (imu_to_trunk()).
//
// The command is actuate()'s ctrl as LowCmd tau and motor_damping() as kd, so
// the robot's motor applies ctrl − kd·q̇ at its own rate with its current
// velocity: the damping sync_sim_controller adds to MuJoCo's joint damping
// instead (run_sim() in common/harness.h). The joint's physical damping
// (kd_sim) is the robot's own and is not sent.
//
// Refuses what it can't run as sync_sim_controller does: motor.substeps other
// than 1, a push: block (pushes act on the simulator's state), kd_sim unlike
// the model's joint damping (the robot's own; DDS can't change it), and a dt
// in fractions of a millisecond (the robot clock's unit).
//
// Logs one CSV row per control step to analysis/data/online_sim/<run>.csv
// (default online_sim.csv; columns at write_header()) and the robot's full
// state to <run>_qpos.csv, rendered to <run>.gif afterwards unless --no-gif,
// as sync_sim_controller does. --plan-cost adds the
// plan_* columns, one extra rollout per step, off by default so the timing
// columns measure the controller alone. --tick-log also writes
// <run>_ticks.csv, one row per LowState message (TickRecord): how the robot's
// clock advances, and its joint velocities and torques against the command
// in effect, at the rate the robot reports them.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/SportModeState_.hpp>

#include "control/mppi_locomotion.h"
#include "../common/harness.h"

using namespace unitree::robot;
using Clock = std::chrono::steady_clock;

static constexpr const char* kTopicLowCmd    = "rt/lowcmd";
static constexpr const char* kTopicLowState  = "rt/lowstate";
static constexpr const char* kTopicSportMode = "rt/sportmodestate";

// LowCmd values that switch a motor's position and velocity loops off (unitree_sdk2's Go2 examples).
static constexpr double kPosStopF = 2.146E+9f;
static constexpr double kVelStopF = 16000.0f;

static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// Set by Ctrl-C: the control loop finishes its row and exits.
static std::atomic<bool> g_stop{false};

static double ms_between(Clock::time_point from, Clock::time_point to)
{
    return std::chrono::duration<double, std::milli>(to - from).count();
}

static uint32_t crc32_core(uint32_t* ptr, uint32_t len)
{
    uint32_t xbit, data, crc = 0xFFFFFFFF;
    const uint32_t poly = 0x04c11db7;
    for (uint32_t i = 0; i < len; ++i) {
        xbit = 1u << 31; data = ptr[i];
        for (int b = 0; b < 32; ++b) {
            if (crc & 0x80000000) { crc <<= 1; crc ^= poly; } else crc <<= 1;
            if (data & xbit) crc ^= poly;
            xbit >>= 1;
        }
    }
    return crc;
}

// ============================================================================
// Robot link (DDS)
// ============================================================================

// Joint-velocity jitter between two take() calls: per joint, the RMS of the
// second difference q̇ₖ₊₁ − 2q̇ₖ + q̇ₖ₋₁ over successive robot ticks (rad/s).
// About zero for smooth motion, large for step-to-step oscillation, which a
// control-rate log can't show. NaN when no difference completed in between.
class VelocityJitter {
public:
    void add(const double dq[NUM_JOINTS])
    {
        if (seen_ == 2) {
            for (int j = 0; j < NUM_JOINTS; ++j) {
                const double d2 = dq[j] - 2.0 * prev1_[j] + prev2_[j];
                sumsq_[j] += d2 * d2;
            }
            ++count_;
        }
        std::copy(prev1_, prev1_ + NUM_JOINTS, prev2_);
        std::copy(dq, dq + NUM_JOINTS, prev1_);
        seen_ = std::min(seen_ + 1, 2);
    }

    void take(double rms[NUM_JOINTS])
    {
        for (int j = 0; j < NUM_JOINTS; ++j) {
            rms[j]    = count_ > 0 ? std::sqrt(sumsq_[j] / count_) : kNaN;
            sumsq_[j] = 0.0;
        }
        count_ = 0;
    }

private:
    double prev1_[NUM_JOINTS] = {}, prev2_[NUM_JOINTS] = {};
    double sumsq_[NUM_JOINTS] = {};
    int    seen_ = 0, count_ = 0;
};

// What the robot last reported. RobotLink::latest() gives state.pos and
// state.vel at the trunk origin (imu_to_trunk()), as the controller expects.
struct Reading {
    RobotState        state;                     // valid once both messages have arrived
    double            tau_sim[NUM_JOINTS] = {};  // LowState tau_est: the robot's own actuator torque
    int64_t           tick = 0;                  // LowState's clock (ms); the position message has none
    Clock::time_point low_arrival, sport_arrival;
};

// SportModeState reports the IMU's position and world-frame velocity. Move
// them to the trunk origin, the free joint's position and velocity that the
// controller's cost scores: p = p_imu − R·r and v = v_imu − R·(ω × r), with r
// the IMU's offset in the trunk frame, R the trunk orientation and ω the
// trunk-frame angular velocity (the gyro). Orientation and gyro need no change:
// the IMU site is not rotated against the trunk (load_robot_model()).
static void imu_to_trunk(RobotState& s, const double r[3])
{
    double R[9], Rr[3], w_x_r[3], v_rot[3];
    mju_quat2Mat(R, s.quat);
    mju_mulMatVec(Rr, R, r, 3, 3);
    mju_cross(w_x_r, s.gyro, r);
    mju_mulMatVec(v_rot, R, w_x_r, 3, 3);
    for (int k = 0; k < 3; ++k) {
        s.pos[k] -= Rr[k];
        s.vel[k] -= v_rot[k];
    }
}

// What the control loop is doing, for the tick log.
enum class LoopPhase { Waiting, StandUp, Idle, Solving };

static const char* phase_name(LoopPhase p)
{
    switch (p) {
        case LoopPhase::Waiting: return "waiting";    // before Enter: no commands sent
        case LoopPhase::StandUp: return "stand_up";   // stand-up PD, no solves
        case LoopPhase::Idle:    return "idle";       // MPPI running, between solves
        case LoopPhase::Solving: return "solving";    // advance_phase() through the send
    }
    return "";
}

// One LowState message: when it arrived (wall ms since the link opened), its
// tick, the loop's phase then, the joint velocities and actuator torques it
// reports, and the torque command (LowCmd tau, kd) last sent before it
// arrived; NaN until the first one (the stand-up sends position targets).
struct TickRecord {
    double    wall_ms;
    int64_t   tick;
    LoopPhase phase;
    double    dq[NUM_JOINTS];
    double    tau_sim[NUM_JOINTS];
    double    tau_sent[NUM_JOINTS];
    double    kd_sent[NUM_JOINTS];
};

// LowState and SportModeState in, LowCmd out. The handlers run on DDS's
// threads; everything else on the caller's.
class RobotLink {
public:
    // Call after ChannelFactory::Init(). tick_log: keep a TickRecord per LowState
    // message. imu_offset: the IMU's position in the trunk frame (imu_to_trunk()).
    RobotLink(bool tick_log, const double imu_offset[3]) : tick_log_(tick_log), opened_(Clock::now())
    {
        std::copy(imu_offset, imu_offset + 3, imu_offset_);
        if (tick_log_) ticks_.reserve(1 << 15);
        std::fill(last_tau_, last_tau_ + NUM_JOINTS, kNaN);
        std::fill(last_kd_, last_kd_ + NUM_JOINTS, kNaN);
        init_cmd();

        publisher_.reset(new ChannelPublisher<unitree_go::msg::dds_::LowCmd_>(kTopicLowCmd));
        publisher_->InitChannel();

        low_sub_.reset(new ChannelSubscriber<unitree_go::msg::dds_::LowState_>(kTopicLowState));
        low_sub_->InitChannel([this](const void* msg) { on_low_state(msg); }, 1);

        sport_sub_.reset(new ChannelSubscriber<unitree_go::msg::dds_::SportModeState_>(kTopicSportMode));
        sport_sub_->InitChannel([this](const void* msg) { on_sport_mode(msg); }, 1);
    }

    // Newest reading, position and velocity at the trunk origin.
    Reading latest()
    {
        Reading r;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            r = reading_;
        }
        imu_to_trunk(r.state, imu_offset_);
        return r;
    }

    // Wait for a valid reading at tick >= min_tick. False once Ctrl-C is pressed.
    bool wait_for_tick(int64_t min_tick)
    {
        std::unique_lock<std::mutex> lk(mutex_);
        while (!(reading_.state.valid && reading_.tick >= min_tick)) {
            if (g_stop) return false;
            cv_.wait_for(lk, std::chrono::milliseconds(100));
        }
        return !g_stop;
    }

    // Joint-velocity jitter since the previous call (VelocityJitter).
    void take_jitter(double rms[NUM_JOINTS])
    {
        std::lock_guard<std::mutex> lk(mutex_);
        jitter_.take(rms);
    }

    void set_phase(LoopPhase p) { phase_ = p; }

    // The tick log so far, as CSV. False if the file can't be opened.
    bool write_tick_log(const std::string& path)
    {
        std::ofstream out;
        if (!open_output(path, out)) return false;
        std::lock_guard<std::mutex> lk(mutex_);
        out << "wall_ms,tick,phase";
        for (const char* name : {"dq_j", "tau_sim_j", "tau_sent_j", "kd_sent_j"})
            for (int j = 0; j < NUM_JOINTS; ++j) out << "," << name << j;
        out << "\n";

        for (const TickRecord& r : ticks_) {
            out << r.wall_ms << "," << r.tick << "," << phase_name(r.phase);
            for (const double* v : {r.dq, r.tau_sim, r.tau_sent, r.kd_sent})
                for (int j = 0; j < NUM_JOINTS; ++j) out << "," << v[j];
            out << "\n";
        }
        return true;
    }

    // Position targets: the motor applies kp·(q_des − q) − kd·q̇.
    void send_pd(const double q_des[NUM_JOINTS], double kp, double kd)
    {
        for (int j = 0; j < NUM_JOINTS; ++j) {
            auto& m = cmd_.motor_cmd()[j];
            m.q() = q_des[j]; m.kp() = kp; m.dq() = 0.0; m.kd() = kd; m.tau() = 0.0;
        }
        write();
    }

    // Torques: the motor applies tau − kd·q̇.
    void send_torque(const double tau[NUM_JOINTS], const double kd[NUM_JOINTS])
    {
        for (int j = 0; j < NUM_JOINTS; ++j) {
            auto& m = cmd_.motor_cmd()[j];
            m.q() = kPosStopF; m.kp() = 0.0; m.dq() = 0.0; m.kd() = kd[j]; m.tau() = tau[j];
        }
        write();

        std::lock_guard<std::mutex> lk(mutex_);
        std::copy(tau, tau + NUM_JOINTS, last_tau_);
        std::copy(kd, kd + NUM_JOINTS, last_kd_);
    }

private:
    void init_cmd()
    {
        cmd_.head()[0]    = 0xFE;
        cmd_.head()[1]    = 0xEF;
        cmd_.level_flag() = 0xFF;
        cmd_.gpio()       = 0;
        for (int i = 0; i < 20; ++i) {
            auto& m = cmd_.motor_cmd()[i];
            m.mode() = 0x01; m.q() = kPosStopF; m.kp() = 0.0; m.dq() = kVelStopF; m.kd() = 0.0; m.tau() = 0.0;
        }
    }

    void write()
    {
        cmd_.crc() = crc32_core(reinterpret_cast<uint32_t*>(&cmd_),
                                (sizeof(unitree_go::msg::dds_::LowCmd_) >> 2) - 1);
        publisher_->Write(cmd_);
    }

    void on_low_state(const void* msg)
    {
        const auto* s = static_cast<const unitree_go::msg::dds_::LowState_*>(msg);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            RobotState& st = reading_.state;
            for (int j = 0; j < NUM_JOINTS; ++j) {
                st.q[j]              = s->motor_state()[j].q();
                st.dq[j]             = s->motor_state()[j].dq();
                reading_.tau_sim[j]  = s->motor_state()[j].tau_est();
            }
            for (int k = 0; k < 4; ++k) st.quat[k] = s->imu_state().quaternion()[k];
            for (int k = 0; k < 3; ++k) st.gyro[k] = s->imu_state().gyroscope()[k];
            reading_.low_arrival = Clock::now();
            low_seen_ = true;
            st.valid  = low_seen_ && sport_seen_;

            // A new tick is a new physics step; repeats of one carry the same values.
            const int64_t tick = s->tick();
            if (tick != jitter_tick_) jitter_.add(st.dq);
            jitter_tick_   = tick;
            reading_.tick  = tick;

            if (tick_log_) {
                TickRecord& r = ticks_.emplace_back();
                r.wall_ms = ms_between(opened_, reading_.low_arrival);
                r.tick    = tick;
                r.phase   = phase_.load();
                std::copy(st.dq, st.dq + NUM_JOINTS, r.dq);
                std::copy(reading_.tau_sim, reading_.tau_sim + NUM_JOINTS, r.tau_sim);
                std::copy(last_tau_, last_tau_ + NUM_JOINTS, r.tau_sent);
                std::copy(last_kd_, last_kd_ + NUM_JOINTS, r.kd_sent);
            }
        }
        cv_.notify_all();
    }

    void on_sport_mode(const void* msg)
    {
        const auto* s = static_cast<const unitree_go::msg::dds_::SportModeState_*>(msg);
        {
            std::lock_guard<std::mutex> lk(mutex_);
            RobotState& st = reading_.state;
            for (int k = 0; k < 3; ++k) {
                st.pos[k] = s->position()[k];
                st.vel[k] = s->velocity()[k];
            }
            reading_.sport_arrival = Clock::now();
            sport_seen_ = true;
            st.valid    = low_seen_ && sport_seen_;
        }
        cv_.notify_all();
    }

    double                  imu_offset_[3];

    std::mutex              mutex_;
    std::condition_variable cv_;
    Reading                 reading_;   // as reported: position and velocity at the IMU
    bool                    low_seen_ = false, sport_seen_ = false;
    VelocityJitter          jitter_;
    int64_t                 jitter_tick_ = -1;

    const bool              tick_log_;
    const Clock::time_point opened_;
    std::vector<TickRecord> ticks_;
    std::atomic<LoopPhase>  phase_{LoopPhase::Waiting};
    double                  last_tau_[NUM_JOINTS], last_kd_[NUM_JOINTS];   // last torque command sent

    unitree_go::msg::dds_::LowCmd_ cmd_{};
    ChannelPublisherPtr<unitree_go::msg::dds_::LowCmd_>          publisher_;
    ChannelSubscriberPtr<unitree_go::msg::dds_::LowState_>       low_sub_;
    ChannelSubscriberPtr<unitree_go::msg::dds_::SportModeState_> sport_sub_;
};

// ============================================================================
// Robot model, task checks, stand-up and run end
// ============================================================================

// The task's model standing in for the robot: where its IMU sits, the joint
// damping it has, and a state rebuilt from each reading (rebuild()).
struct RobotModel {
    mjModel*  m = nullptr;
    mjData*   d = nullptr;
    int       qa[NUM_JOINTS] = {}, qv[NUM_JOINTS] = {};
    FootGeoms feet;
    FallGeoms fall;
    double    imu_offset[3] = {};   // the IMU site in the trunk frame

    ~RobotModel() { if (d) mj_deleteData(d); if (m) mj_deleteModel(m); }
};

// False, after printing why, if the model lacks what the controller relies on:
// an unrotated "imu" site on the trunk, and collision geoms on the trunk for
// the fall check.
static bool load_robot_model(const std::string& path, RobotModel& rm)
{
    char err[1000];
    rm.m = mj_loadXML(path.c_str(), nullptr, err, sizeof(err));
    if (!rm.m) { fprintf(stderr, "mj_loadXML: %s\n", err); return false; }
    rm.d = mj_makeData(rm.m);
    joint_addresses(rm.m, rm.qa, rm.qv);
    rm.feet = find_foot_geoms(rm.m);

    const int base = find_base_body(rm.m);
    rm.fall = find_fall_geoms(rm.m, base);
    if (rm.fall.gid.empty()) {
        fprintf(stderr, "The trunk has no collision geoms, so falls can't be detected.\n");
        return false;
    }

    const int imu = mj_name2id(rm.m, mjOBJ_SITE, "imu");
    if (imu < 0 || rm.m->site_bodyid[imu] != base) {
        fprintf(stderr, "The model needs an \"imu\" site on the trunk; SportModeState reports its position.\n");
        return false;
    }
    const mjtNum* q = rm.m->site_quat + 4 * imu;
    if (q[0] != 1.0 || q[1] != 0.0 || q[2] != 0.0 || q[3] != 0.0) {
        fprintf(stderr, "The \"imu\" site is rotated against the trunk; its readings would need rotating too.\n");
        return false;
    }
    mju_copy3(rm.imu_offset, rm.m->site_pos + 3 * imu);
    return true;
}

// Write a reading into rm.d as the robot's full state, with the robot's
// reported actuator torques as ctrl, and run mj_forward(): rm.d's contacts then
// carry the forces that state implies (fn_est/ft_est columns, has_fallen()).
// Estimates: the robot reports no contacts.
static void rebuild(RobotModel& rm, const Reading& r)
{
    const RobotState& s = r.state;
    mju_copy3(rm.d->qpos, s.pos);
    mju_copy4(rm.d->qpos + 3, s.quat);
    mju_copy3(rm.d->qvel, s.vel);
    mju_copy3(rm.d->qvel + 3, s.gyro);
    for (int j = 0; j < NUM_JOINTS; ++j) {
        rm.d->qpos[rm.qa[j]] = s.q[j];
        rm.d->qvel[rm.qv[j]] = s.dq[j];
        rm.d->ctrl[j]        = r.tau_sim[j];
    }
    mj_forward(rm.m, rm.d);
}

static bool supported(const TaskConfig& task, const RobotModel& rm)
{
    bool ok = true;

    if (task.motor.substeps != 1) {
        fprintf(stderr, "motor.substeps is %d; the real-time controller runs one physics step per control step.\n",
                task.motor.substeps);
        ok = false;
    }
    if (task.push) {
        fprintf(stderr, "The task has a push: block; pushes act on the simulator's state, which DDS can't reach.\n");
        ok = false;
    }
    const double dt_ms = task.dt * 1000.0;
    if (std::abs(dt_ms - std::round(dt_ms)) > 1e-9) {
        fprintf(stderr, "dt %.6g s is not whole milliseconds, the robot clock's unit.\n", task.dt);
        ok = false;
    }

    for (int j = 0; j < NUM_JOINTS; ++j) {
        const double damping = rm.m->dof_damping[rm.qv[j]];
        if (std::abs(damping - task.muscle.kd_sim[j]) <= 1e-12) continue;
        fprintf(stderr, "muscle.kd_sim[%d] is %g but the model's joint damping is %g; "
                        "the robot's own damping can't be changed over DDS.\n",
                j, task.muscle.kd_sim[j], damping);
        ok = false;
        break;
    }

    return ok;
}

// The stand-up ramp and hold (common/harness.h), one PD target per new robot
// tick. Sets handover_tick to the tick it ended at; false if stopped first.
static bool stand_up(RobotLink& link, int64_t& handover_tick)
{
    if (!link.wait_for_tick(0)) return false;
    const int64_t start = link.latest().tick;
    const int64_t end   = start + std::lround((kStandupSecs + kHoldSecs) * 1000.0);

    int64_t tick = start;
    while (tick < end) {
        double kp, q_des[NUM_JOINTS];
        standup_targets((tick - start) / 1000.0, kp, q_des);
        link.send_pd(q_des, kp, kStandupKd);
        if (!link.wait_for_tick(tick + 1)) return false;
        tick = link.latest().tick;
    }

    handover_tick = tick;
    return true;
}

// How a run ended. The robot keeps applying the last command it received
// after this program exits, so each end leaves it with a safe one:
//   TaskComplete, Duration  the stand-up controller holding the standing pose
//   Fell, Stopped (Ctrl-C)  damped: zero torque and the stand-up's damping, so
//                           the robot settles instead of being driven
enum class RunEnd { TaskComplete, Duration, Fell, Stopped };

static void send_end_command(RobotLink& link, RunEnd end)
{
    double kp, q_stand[NUM_JOINTS], zero[NUM_JOINTS] = {}, damping[NUM_JOINTS];
    standup_targets(kStandupSecs + kHoldSecs, kp, q_stand);
    std::fill(damping, damping + NUM_JOINTS, kStandupKd);

    for (int i = 0; i < 20; ++i) {   // repeated: one LowCmd can be lost
        if (end == RunEnd::TaskComplete || end == RunEnd::Duration) link.send_pd(q_stand, kp, kStandupKd);
        else                                                         link.send_torque(zero, damping);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// ============================================================================
// CSV log
// ============================================================================

// One CSV row: a control step, from its update() to the reading its command
// held the robot to (the next step's first reading, or the last one at exit),
// as sync_sim_controller's rows end at the state after their step.
struct StepRow {
    // The step, recorded once its command is sent.
    int64_t   state_tick = 0;
    double    act_state_sim_ms = 0.0;
    double    low_age_wall_ms = 0.0, sport_age_wall_ms = 0.0;
    double    solve_ms = 0.0, pre_solve_wall_ms = 0.0, send_wall_ms = 0.0, send_sim_ms = 0.0;
    double    period_wall_ms = kNaN, period_sim_ms = kNaN;
    int       missed = 0, gait_col = -1;
    long      gait_lag = 0;
    double    act[NUM_MUSCLES] = {}, act_cmd[NUM_MUSCLES] = {};
    HillFactors factors{};
    double    tau_cmd[NUM_JOINTS] = {}, tau_sent[NUM_JOINTS] = {}, kd_sent[NUM_JOINTS] = {};
    CostTerms plan;
    double    sample_min = 0.0, ess = 0.0, mppi_min = 0.0, policy_min = 0.0, policy_weight = 0.0;
    CostTerms mppi_best, policy_best;
    double    ref_dev_plan = 0.0, ref_dev_mppi_best = 0.0, ref_dev_policy_best = 0.0;

    // The reading the step ended at.
    Reading   after;
    double    wall_t = 0.0;
    double    tau_pred[NUM_JOINTS] = {};
    CostTerms cost;
    double    dq_jitter[NUM_JOINTS] = {};
    double    fn_est[4] = {}, ft_est[4] = {};
};

// Columns. Those named as in sync_sim_controller mean the same (the cost terms
// too: the --cost type's), except:
//   px/py/pz, vx/vy/vz    trunk origin, moved from the IMU the robot reports (imu_to_trunk())
//   fn_est_*, ft_est_*    per-foot normal and tangential force (N), estimated from
//                         the reading (rebuild()); sync_sim_controller's fn_*/ft_* are the simulator's own
//   fl_active, fv,        Hill factors at the reading actuate() used, which the
//   fl_passive            torque came from (sync_sim_controller: the solve's state)
// Torque (N·m):
//   tau_cmd_j*    controller: Hill torque minus driver damping, before the
//                 limit (sync_sim_controller's tau_j*)
//   tau_pred_j*   predicted: what the motor model says was applied over the
//                 step (sync_sim_controller's tau_applied_j*)
//   tau_sent_j*   LowCmd tau, with kd_sent_j* its kd: the robot applies tau − kd·q̇
//   tau_sim_j*    reported by the robot (LowState tau_est) in the row's reading
// Timing. *_sim_* from robot ticks (ms, measured; the simulator's in 2 ms
// steps), *_wall_* from this PC's clock (measured). No column estimates how old
// a reading's values are: the simulator computes them one physics step before
// its tick, and the position message carries no tick at all.
//   t                 robot time of the row's reading since handover (s)
//   sim_t, wall_t     robot time of the reading (s); wall time since handover at its use (s)
//   rtf               t / wall_t: real-time factor since handover
//   solve_ms          advance_phase() + update() (wall)
//   pre_solve_wall_ms grid point seen → update() starts (reads, previous row's cost)
//   send_wall_ms      grid point seen → command sent
//   send_sim_ms       robot ticks from the grid point to the send
//   period_*_ms       since the previous step's send
//   missed            grid points skipped because this command went out at or after them
//   gait_col          gait column update() tracked as its step 0
//   gait_lag          grid points elapsed minus solves run (columns the gait is behind)
//   state_tick_ms     tick of the reading update() planned from
//   act_state_sim_ms  tick of actuate()'s reading minus state_tick_ms
//   low/sport_age_wall_ms  wall time from each message's arrival to update()
//   dq_jitter_j*      VelocityJitter over the step's ticks (rad/s)
static void write_header(std::ostream& csv, bool plan_cost, CostType cost)
{
    const std::vector<const char*> terms = cost_term_names(cost);
    csv << "t,px,py,pz,vx,vy,vz,qw,roll_deg,wx,wy,wz";
    for (int j = 0; j < NUM_JOINTS; ++j) csv << ",dq_j" << j;
    for (const char* name : {"fn_est_", "ft_est_"})
        for (const char* leg : {"FR", "FL", "RR", "RL"}) csv << "," << name << leg;
    csv << ",solve_ms";
    for (const char* name : {"act_m", "act_cmd_m", "fl_active_m", "fv_m", "fl_passive_m"})
        for (int m = 0; m < NUM_MUSCLES; ++m) csv << "," << name << m;
    for (const char* name : {"tau_cmd_j", "tau_pred_j", "tau_sent_j", "kd_sent_j", "tau_sim_j"})
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << name << j;

    std::vector<const char*> prefixes = {"cost_"};
    if (plan_cost) prefixes.push_back("plan_");
    for (const char* prefix : prefixes)
        for (const char* term : terms)
            csv << "," << prefix << term;
    csv << ",sample_min,ess,mppi_min,policy_min,policy_weight";
    for (const char* prefix : {"mppi_best_", "policy_best_"})
        for (const char* term : terms)
            csv << "," << prefix << term;
    csv << ",ref_dev_plan,ref_dev_mppi_best,ref_dev_policy_best";

    csv << ",sim_t,wall_t,rtf,pre_solve_wall_ms,send_wall_ms,send_sim_ms,period_wall_ms,period_sim_ms"
        << ",missed,gait_col,gait_lag,state_tick_ms,act_state_sim_ms,low_age_wall_ms,sport_age_wall_ms";
    for (int j = 0; j < NUM_JOINTS; ++j) csv << ",dq_jitter_j" << j;
    csv << "\n";
}

static void write_terms(std::ostream& csv, CostType cost, const CostTerms& c)
{
    for (double v : cost_term_values(cost, c)) csv << "," << v;
}

static void write_row(std::ostream& csv, const StepRow& row, int64_t handover_tick, bool plan_cost, CostType cost)
{
    // State columns as write_csv_row_base() (common/log.h) writes them.
    const RobotState& s = row.after.state;
    const double t    = (row.after.tick - handover_tick) / 1000.0;
    const double roll = 2.0 * std::acos(std::clamp(std::abs(s.quat[0]), 0.0, 1.0)) * 180.0 / M_PI;
    double xmat[9], v_body[3];
    mju_quat2Mat(xmat, s.quat);
    world_to_body(xmat, s.vel, v_body);

    csv << t << "," << s.pos[0] << "," << s.pos[1] << "," << s.pos[2] << ","
        << v_body[0] << "," << v_body[1] << "," << v_body[2] << ","
        << s.quat[0] << "," << roll << "," << s.gyro[0] << "," << s.gyro[1] << "," << s.gyro[2];
    for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << s.dq[j];
    for (const double* v : {row.fn_est, row.ft_est})
        for (int i = 0; i < 4; ++i) csv << "," << v[i];
    csv << "," << row.solve_ms;

    for (const double* v : {row.act, row.act_cmd, row.factors.fl_active, row.factors.fv, row.factors.fl_passive})
        for (int m = 0; m < NUM_MUSCLES; ++m) csv << "," << v[m];
    for (const double* v : {row.tau_cmd, row.tau_pred, row.tau_sent, row.kd_sent, row.after.tau_sim})
        for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << v[j];

    write_terms(csv, cost, row.cost);
    if (plan_cost) write_terms(csv, cost, row.plan);
    csv << "," << row.sample_min << "," << row.ess << "," << row.mppi_min << "," << row.policy_min
        << "," << row.policy_weight;
    write_terms(csv, cost, row.mppi_best);
    write_terms(csv, cost, row.policy_best);
    csv << "," << row.ref_dev_plan << "," << row.ref_dev_mppi_best << "," << row.ref_dev_policy_best;

    csv << "," << row.after.tick / 1000.0 << "," << row.wall_t << "," << t / row.wall_t
        << "," << row.pre_solve_wall_ms << "," << row.send_wall_ms << "," << row.send_sim_ms
        << "," << row.period_wall_ms << "," << row.period_sim_ms
        << "," << row.missed << "," << row.gait_col << "," << row.gait_lag
        << "," << row.state_tick << "," << row.act_state_sim_ms
        << "," << row.low_age_wall_ms << "," << row.sport_age_wall_ms;
    for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << row.dq_jitter[j];
    csv << "\n";
}

// What the controller reports about the step just sent; read before the next
// update() replaces it. actuated: the reading actuate() used.
static void record_step(StepRow& row, MPPILocomotion& mppi, const RobotState& actuated,
                        const double tau_sent[NUM_JOINTS], const double kd_sent[NUM_JOINTS], bool plan_cost)
{
    std::copy(mppi.activation(), mppi.activation() + NUM_MUSCLES, row.act);
    std::copy(mppi.act_cmd(), mppi.act_cmd() + NUM_MUSCLES, row.act_cmd);
    hill_factors(actuated.q, actuated.dq, mppi.muscle_params(), row.factors);
    std::copy(mppi.torque(), mppi.torque() + NUM_JOINTS, row.tau_cmd);
    std::copy(tau_sent, tau_sent + NUM_JOINTS, row.tau_sent);
    std::copy(kd_sent, kd_sent + NUM_JOINTS, row.kd_sent);

    if (plan_cost) row.plan = mppi.plan_cost();
    row.sample_min          = mppi.sample_min();
    row.ess                 = mppi.ess();
    row.mppi_min            = mppi.mppi_min();
    row.policy_min          = mppi.policy_min();
    row.policy_weight       = mppi.policy_weight();
    row.mppi_best           = mppi.mppi_best_terms();
    row.policy_best         = mppi.policy_best_terms();
    row.ref_dev_plan        = mppi.ref_dev_plan();
    row.ref_dev_mppi_best   = mppi.ref_dev_mppi_best();
    row.ref_dev_policy_best = mppi.ref_dev_policy_best();
}

// Write a finished row: rebuild its reading for the estimated foot forces,
// then the CSV row and the qpos row (analysis/render_gif.py). Returns whether
// that reading is a fall, as sync_sim_controller defines it (has_fallen()).
// Off the time-critical path: after the next step's command is sent.
static bool finish_row(StepRow& row, RobotModel& rm, std::ostream& csv, std::ostream& qpos_log,
                       int64_t handover_tick, bool plan_cost, CostType cost)
{
    rebuild(rm, row.after);
    foot_contact_forces(rm.m, rm.d, rm.feet, row.fn_est, row.ft_est);
    write_row(csv, row, handover_tick, plan_cost, cost);
    write_qpos_row(qpos_log, rm.m, rm.d);
    return has_fallen(rm.m, rm.d, rm.fall);
}

// The step ends at reading `after`: what its command led to. Call before the
// next update(), whose state these read.
static void end_step(StepRow& row, const Reading& after, double wall_t, MPPILocomotion& mppi, RobotLink& link)
{
    row.after  = after;
    row.wall_t = wall_t;
    mppi.applied_torque(after.state, row.tau_pred);
    row.cost = mppi.executed_cost(after.state);
    link.take_jitter(row.dq_jitter);
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, const char** argv)
{
    std::vector<std::string> positional;
    std::string run_name, cost_name;
    bool plan_cost = false, tick_log = false, make_gif = true;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--cost") {
            if (i + 1 >= argc) { fprintf(stderr, "--cost needs activation or joint\n"); return 1; }
            cost_name = argv[++i];
        } else if (arg.rfind("--cost=", 0) == 0) {
            cost_name = arg.substr(7);
        } else if (arg == "--plan-cost") {
            plan_cost = true;
        } else if (arg == "--no-gif") {
            make_gif = false;
        } else if (arg == "--tick-log") {
            tick_log = true;
        } else if (arg == "--name") {
            if (i + 1 >= argc) { fprintf(stderr, "--name needs a run name\n"); return 1; }
            run_name = argv[++i];
        } else if (arg.rfind("--name=", 0) == 0) {
            run_name = arg.substr(7);
        } else if (arg.rfind("--", 0) == 0) {
            fprintf(stderr, "Unknown flag %s\n", arg.c_str());
            return 1;
        } else {
            positional.push_back(arg);
        }
    }
    const std::optional<CostType> cost = parse_cost_type(cost_name);
    if (positional.size() > 3 || !cost) {
        fprintf(stderr, "Usage: controller [interface] [task] [yaml] --cost <activation|joint> [--name <run>] "
                        "[--plan-cost] [--tick-log] [--no-gif]\n");
        return 1;
    }
    if (run_name.find("..") != std::string::npos || std::filesystem::path(run_name).is_absolute()) {
        fprintf(stderr, "--name '%s' must be a plain name (optionally a subfolder), "
                        "not a path outside the output folder.\n", run_name.c_str());
        return 1;
    }

    const std::string iface     = positional.size() >= 1 ? positional[0] : "lo";
    const std::string task_name = positional.size() >= 2 ? positional[1] : "walk";
    const std::string yaml_path = positional.size() >= 3 ? positional[2] : kDefaultTasksYaml;
    const std::string csv_path  = with_csv_extension(
        repo_path("analysis/data/online_sim/" + (run_name.empty() ? std::string("online_sim") : run_name)));
    printf("Task: %s  |  YAML: %s  |  CSV: %s  |  interface: %s\n",
           task_name.c_str(), yaml_path.c_str(), csv_path.c_str(), iface.c_str());

    MPPILocomotion mppi(task_name, yaml_path, *cost);
    const TaskConfig& task = mppi.task_ref();
    RobotModel rm;
    if (!load_robot_model(task.model_path, rm) || !supported(task, rm)) return 1;

    std::ofstream csv, qpos_log;
    const std::string qpos_path = qpos_path_for(csv_path);
    if (!open_output(csv_path, csv) || !open_output(qpos_path, qpos_log)) return 1;
    write_header(csv, plan_cost, *cost);

    ChannelFactory::Instance()->Init(1, iface);
    RobotLink link(tick_log, rm.imu_offset);

    const std::string tick_log_path = output_stem(csv_path) + "_ticks.csv";
    const auto save_tick_log = [&] {
        if (tick_log && link.write_tick_log(tick_log_path)) printf("Tick log: %s\n", tick_log_path.c_str());
    };

    printf("Press Enter to stand up and start.\n");
    std::cin.get();
    std::signal(SIGINT, [](int) { g_stop = true; });

    // ── stand-up, then hand over to MPPI on the next tick ───────────────────
    printf("Standing up (%.1f s)...\n", kStandupSecs + kHoldSecs);
    link.set_phase(LoopPhase::StandUp);
    int64_t handover_tick = 0;
    if (!stand_up(link, handover_tick)) {
        printf("Stopped during stand-up.\n");
        save_tick_log();
        return 0;
    }
    link.set_phase(LoopPhase::Idle);
    const Clock::time_point handover_wall = Clock::now();
    printf("Stand-up complete. Body height: %.3f m\n", link.latest().state.pos[2]);
    double discard[NUM_JOINTS];
    link.take_jitter(discard);   // rows start from handover

    // ── control loop: one step per grid point ───────────────────────────────
    const int64_t dt_ms = std::lround(task.dt * 1000.0);
    printf("Running MPPI every %lld ms of robot time. Ctrl-C to stop.\n", static_cast<long long>(dt_ms));

    int64_t grid = handover_tick;
    long    solves = 0, missed_total = 0, rows_written = 0;
    double  solve_sum_ms = 0.0, solve_max_ms = 0.0;

    StepRow               row;
    bool                  row_open = false;
    Clock::time_point     prev_send_wall;
    int64_t               prev_send_tick = -1;
    std::optional<RunEnd> run_end;   // unset while running; Ctrl-C leaves it unset

    while (link.wait_for_tick(grid)) {
        const Clock::time_point t_grid = Clock::now();
        const Reading r0 = link.latest();

        // The previous step ends at this reading.
        if (row_open) end_step(row, r0, ms_between(handover_wall, t_grid) / 1000.0, mppi, link);

        // Plan from r0, then actuate on the newest reading.
        const int gait_col = mppi.gait_column();
        link.set_phase(LoopPhase::Solving);
        const Clock::time_point t_solve = Clock::now();
        mppi.advance_phase(r0.state);
        mppi.update(r0.state);
        const double solve_ms = ms_between(t_solve, Clock::now());

        const Reading r1 = link.latest();
        double tau_sent[NUM_JOINTS], kd_sent[NUM_JOINTS];
        mppi.actuate(r1.state, tau_sent);
        for (int j = 0; j < NUM_JOINTS; ++j) kd_sent[j] = mppi.motor_damping(j);
        link.send_torque(tau_sent, kd_sent);
        const Clock::time_point t_send = Clock::now();
        const int64_t send_tick = link.latest().tick;
        link.set_phase(LoopPhase::Idle);

        // Grid points this command went out at or after are skipped, not made up.
        const int64_t step_grid = grid;
        int missed = 0;
        grid += dt_ms;
        while (send_tick >= grid) { grid += dt_ms; ++missed; }
        missed_total += missed;

        ++solves;
        solve_sum_ms += solve_ms;
        solve_max_ms  = std::max(solve_max_ms, solve_ms);

        // Off the time-critical path from here to the next grid point. The
        // previous step's row ends at r0, which also decides whether to stop.
        bool fell = false;
        if (row_open) {
            fell = finish_row(row, rm, csv, qpos_log, handover_tick, plan_cost, *cost);
            if (++rows_written % 100 == 0) { csv.flush(); qpos_log.flush(); }
        }

        row = StepRow{};
        row.state_tick        = r0.tick;
        row.act_state_sim_ms  = static_cast<double>(r1.tick - r0.tick);
        row.low_age_wall_ms   = ms_between(r0.low_arrival, t_solve);
        row.sport_age_wall_ms = ms_between(r0.sport_arrival, t_solve);
        row.solve_ms          = solve_ms;
        row.pre_solve_wall_ms = ms_between(t_grid, t_solve);
        row.send_wall_ms      = ms_between(t_grid, t_send);
        row.send_sim_ms       = static_cast<double>(send_tick - step_grid);
        if (prev_send_tick >= 0) {
            row.period_wall_ms = ms_between(prev_send_wall, t_send);
            row.period_sim_ms  = static_cast<double>(send_tick - prev_send_tick);
        }
        row.missed   = missed;
        row.gait_col = gait_col;
        row.gait_lag = missed_total;
        record_step(row, mppi, r1.state, tau_sent, kd_sent, plan_cost);
        row_open = true;

        prev_send_wall = t_send;
        prev_send_tick = send_tick;

        if (solves % 100 == 0) {
            const double sim_s  = (send_tick - handover_tick) / 1000.0;
            const double wall_s = ms_between(handover_wall, t_send) / 1000.0;
            printf("[rt] t=%.1f s  solve avg %.2f ms (max %.2f)  missed %ld  rtf %.3f\n",
                   sim_s, solve_sum_ms / solves, solve_max_ms, missed_total, sim_s / wall_s);
        }

        // Stop as run_sim() does: a fall, then (end_on: success) the task's
        // final phase reached and held, then sim_duration of robot time.
        const double t = (r0.tick - handover_tick) / 1000.0;
        if (fell) {
            printf("Robot fell at t=%.2f s — stopping.\n", t);
            run_end = RunEnd::Fell;
        } else if (task.end_on == TaskEnd::Success && mppi.task_success()) {
            printf("Task complete at t=%.2f s — stopping.\n", t);
            run_end = RunEnd::TaskComplete;
        } else if (t >= task.sim_duration) {
            printf("Reached sim_duration (%.1f s) — stopping.\n", task.sim_duration);
            run_end = RunEnd::Duration;
        }
        if (run_end) break;
    }

    // ── exit: leave the robot a safe command first, then the logs ───────────
    const RunEnd end = run_end.value_or(RunEnd::Stopped);
    send_end_command(link, end);
    if (end == RunEnd::Stopped) printf("Stopped by Ctrl-C.\n");
    printf("Left the robot %s; it keeps that command after this program exits.\n",
           end == RunEnd::TaskComplete || end == RunEnd::Duration ? "holding the standing pose" : "damped");

    // The last step ends at the last reading.
    if (row_open) {
        const Clock::time_point t_end = Clock::now();
        end_step(row, link.latest(), ms_between(handover_wall, t_end) / 1000.0, mppi, link);
        finish_row(row, rm, csv, qpos_log, handover_tick, plan_cost, *cost);
        ++rows_written;
    }
    csv.close();
    qpos_log.close();
    save_tick_log();

    printf("Done. Logged %ld rows to %s and %s\n", rows_written, csv_path.c_str(), qpos_path.c_str());
    if (solves > 0)
        printf("Avg MPPI solve: %.1f ms over %ld solves\n", solve_sum_ms / solves, solves);
    printf("Missed grid points: %ld\n", missed_total);

    // Rollout GIF, as sync_sim_controller makes one; an old GIF of this name goes either way.
    const std::string gif_path = gif_path_for(csv_path);
    std::error_code ec;
    std::filesystem::remove(gif_path, ec);
    if (make_gif && rows_written > 0) {
        printf("Rendering rollout GIF...\n");
        if (render_rollout_gif(qpos_path, gif_path, task_name, yaml_path))
            printf("GIF saved to %s\n", gif_path.c_str());
        else
            fprintf(stderr, "GIF rendering failed (set MUSCLE_MPPI_PYTHON to a Python with "
                            "mujoco, numpy, pyyaml and Pillow) — logs are unaffected.\n");
    }
    return 0;
}
