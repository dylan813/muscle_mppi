#pragma once

// Gait-reference plumbing shared by both variants: reading and cycling through
// a rows × N gait TSV (rows set by the variant), resolving a task phase to the gait it uses, and
// sequencing through a task's phases (PhaseSequencer). What the gait rows mean
// depends on the cost type, so each has its own scheduler with a get_phase()
// for its layout (JointGaitScheduler here, GaitScheduler in activation_cost.h).
//
// Shared on purpose: phase sequencing (goal thresholds, dwell timing) is identical for the muscle and PD variants so their
// results stay comparable, and editing it changes both. If one variant needs
// different behavior, fork that piece into the variant's own folder first
// rather than changing it here (e.g. settle_standing() is muscle-only and PD
// never calls it; nominal_pose lives in PD's task config).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "task_config.h"

// Thread-safety: reading the table (the derived get_phase()) is read-only and
// safe to call from parallel MPPI rollouts. advance() must only be called from
// the main thread after all rollouts complete.
class GaitTable {
public:
    // `name` prefixes load errors, so they say which scheduler failed.
    // n_rows: the rows the variant's layout has (its get_phase() reads them).
    GaitTable(const char* name, int n_rows) : name_(name), n_rows_(n_rows) {}

    void load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error(name_ + ": cannot open: " + path);

        std::vector<std::vector<double>> rows;
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<double> row;
            std::istringstream ss(line);
            double v;
            while (ss >> v) row.push_back(v);
            if (!row.empty()) rows.push_back(std::move(row));
        }

        if ((int)rows.size() != n_rows_)
            throw std::runtime_error(name_ + ": expected "
                + std::to_string(n_rows_) + " rows in " + path + ", got "
                + std::to_string(rows.size()));
        n_phases_ = (int)rows[0].size();
        for (auto& r : rows)
            if ((int)r.size() != n_phases_)
                throw std::runtime_error(name_ + ": inconsistent row lengths");

        gait_    = std::move(rows);
        phase_   = 0;
        loaded_  = true;
    }

    bool loaded()   const { return loaded_; }
    int  n_phases() const { return n_phases_; }

    // Current column: the one the next update() tracks as its step 0.
    int  column()   const { return phase_; }

    // Advance one phase step. Call once per update() from the main thread.
    void advance() {
        if (loaded_) phase_ = (phase_ + 1) % n_phases_;
    }

protected:
    // Column index `t_offset` steps ahead of column `start`.
    int    column(int start, int t_offset) const { return (start + t_offset) % n_phases_; }
    double value(int row, int column)      const { return gait_[row][column]; }

private:
    std::string name_;
    int  n_rows_;
    std::vector<std::vector<double>> gait_;
    int  n_phases_ = 0;
    int  phase_    = 0;
    bool loaded_   = false;
};

// Repo-relative path of the joint-space gait table labelled `label`, as
// gait_gen/generate.py writes it (one per entry under `gaits:` in
// gait_gen/config.yaml). A phase asks for it with desired_gait: "<label>".
inline std::string gait_table_path(const std::string& label)
{
    return "gait_gen/gaits/" + label + ".tsv";
}

// Repo-relative path of the planned stance forces gait_gen writes beside the
// table labelled `label` (forces_path() in gait_gen/config.py; used by
// activation_cost.h).
inline std::string gait_forces_path(const std::string& label)
{
    return "gait_gen/gaits/" + label + "_forces.tsv";
}

// Cycles through a joint-space gait table (gait_table_path()):
// rows 0..11 = joint positions, rows 12..23 = joint velocities. The joint
// cost's reference (CostType::Joint, task_config.h) in both variants.
class JointGaitScheduler : public GaitTable {
public:
    JointGaitScheduler() : GaitTable("JointGaitScheduler", 2 * NUM_JOINTS) {}

    // Fill q_ref[NUM_JOINTS]/dq_ref[NUM_JOINTS] with joint position/velocity
    // references at column (start + t_offset) % n_phases_.
    void get_phase(int start, int t_offset, double q_ref[NUM_JOINTS], double dq_ref[NUM_JOINTS]) const {
        const int ph = column(start, t_offset);
        for (int j = 0; j < NUM_JOINTS; ++j) {
            q_ref[j]  = value(j, ph);
            dq_ref[j] = value(NUM_JOINTS + j, ph);
        }
    }
};

// How a cost type turns a gait label into the repo-relative file it loads: the
// joint-space table itself (joint: gait_table_path) or its activation version
// (activation: activation_gait_path, activation_cost.h).
using GaitPathOf = std::string (*)(const std::string& label);

// The key a phase's gait is loaded and stored under: its gait_path override
// (if set), otherwise its desired_gait label.
inline std::string resolve_gait_key(const TaskPhase& p)
{
    return p.gait_path.empty() ? p.desired_gait : p.gait_path;
}

// Load every gait the task's phases use, once each, keyed as resolve_gait_key()
// expects: labelled gaits from path_of(label), gait_path overrides from their
// own path. Loading them all here reports a missing table at startup rather
// than when its phase is reached.
template <class Gait>
void load_gaits(std::unordered_map<std::string, Gait>& gaits, GaitPathOf path_of,
                const std::vector<TaskPhase>& phases)
{
    for (const auto& p : phases) {
        const std::string key = resolve_gait_key(p);
        if (gaits.count(key)) continue;
        gaits[key].load(p.gait_path.empty() ? repo_path(path_of(key)) : p.gait_path);
    }
}

// ============================================================================
// Phase sequencing
// ============================================================================

// Walks a task's ordered phase (waypoint) sequence, matching RTWholeBodyMPPI's
// next_goal(). Owns the task's gaits and exposes, for the controller's cost:
// the current phase and MotionCommand, the active gait, and whether the robot
// is dwelling at a waypoint. Gait is the cost type's scheduler (GaitScheduler /
// JointGaitScheduler). Anything that depends on the variant's action space (e.g.
// the per-phase noise_sigma override) is applied by the controller, using
// current_phase() whenever init()/advance() report a new phase.
//
// Thread-safety: the accessors are read-only and safe from parallel rollouts;
// advance() and set_command() must only be called from the main thread.
template <class Gait>
class PhaseSequencer {
public:
    PhaseSequencer() = default;
    // Holds pointers into its own gait map and the controller's task, so a
    // copy would point at the wrong data.
    PhaseSequencer(const PhaseSequencer&)            = delete;
    PhaseSequencer& operator=(const PhaseSequencer&) = delete;

    // Load the gaits and activate phase 0. phases must outlive the sequencer.
    // A task with no phases keeps an all-zero command.
    void init(const std::vector<TaskPhase>& phases, GaitPathOf path_of)
    {
        phases_ = &phases;

        // Load every gait the phases use (labelled gaits and gait_path overrides).
        load_gaits(gaits_, path_of, phases);

        if (!phases.empty())
            activate(0);
    }

    // Call once per control tick, before the controller's update(). Advances to
    // the next task phase once the robot has been within the current phase's
    // goal_thresh for more than waiting_time ticks (waiting_time + 1 in-threshold
    // ticks; cumulative, not reset if it drifts back out in between — see the
    // dwell gate below). Keeps running (updating dwelling) even after the
    // task's final phase is reached — matches RTWholeBodyMPPI's next_goal(),
    // which the driver keeps calling every in-threshold tick forever. No-op
    // only if the task has no phases at all.
    //
    // Returns true when this call moved to a new phase.
    bool advance(const RobotState& state)
    {
        const std::vector<TaskPhase>& phases = *phases_;
        if (phases.empty()) return false;

        const TaskPhase& cur = phases[phase_index_];
        const double dx = state.pos[0] - cur.goal_pos[0];
        const double dy = state.pos[1] - cur.goal_pos[1];
        const double dz = state.pos[2] - cur.goal_pos[2];
        if (std::sqrt(dx*dx + dy*dy + dz*dz) >= cur.goal_thresh) return false;  // distance gate; dwelling_ untouched

        // Dwell gate: counts ticks spent within goal_thresh, not reset when the
        // robot drifts back out in between — matches RTWholeBodyMPPI's next_goal(),
        // whose Timer only ever increments on calls the driver's distance check let
        // through, and is never reset on a failed check. Kept running even after
        // task_success_ (matches the original driver still calling next_goal()
        // every in-threshold tick forever) so dwelling_ keeps tracking correctly.
        //
        // <= (not <): RTWholeBodyMPPI's Timer.increment() only flips `done` once
        // elapsed_time (pre-incremented) reaches end_time, and that `done` check
        // happens inside the SAME next_goal() call that performed the increment —
        // so it takes waiting_time+1 in-threshold calls to advance a phase, not
        // waiting_time. Advancing on `dwell_ticks_ < waiting_time` fires one tick
        // early on every phase transition. No effect on any task with
        // waiting_time: 0.
        if (++dwell_ticks_ <= cur.waiting_time) {
            dwelling_ = true;   // mid-dwell: settled, not yet cleared to advance
            return false;
        }

        if (phase_index_ + 1 < static_cast<int>(phases.size())) {
            ++phase_index_;
            activate(phase_index_);
            dwell_ticks_ = 0;
            dwelling_ = false;  // resumed traveling toward the new phase's goal
            const TaskPhase& next = phases[phase_index_];
            std::printf("[phase] -> %d (goal=%.2f,%.2f,%.2f gait=%s)\n",
                        phase_index_, next.goal_pos[0], next.goal_pos[1], next.goal_pos[2],
                        next.gait_path.empty() ? next.desired_gait.c_str() : next.gait_path.c_str());
            return true;
        } else if (!task_success_) {
            task_success_ = true;  // dwelling_ untouched here — matches the original
            std::printf("[phase] task complete.\n");
        } else {
            dwelling_ = true;  // settled at the final goal, post-success
        }
        return false;
    }

    // Active phase (nullptr only for a task with no phases).
    const TaskPhase* current_phase() const {
        return phases_->empty() ? nullptr : &(*phases_)[phase_index_];
    }

    const MotionCommand& command() const { return cmd_; }
    void set_command(const MotionCommand& cmd) { cmd_ = cmd; }

    // Active phase's gait (nullptr only for a task with no phases). Non-const
    // so the controller can advance() it once per tick.
    Gait* active_gait() const { return active_gait_; }

    // Phase `index`'s gait; throws if the task has no such phase.
    const Gait& gait(int index) const { return gaits_.at(resolve_gait_key(phases_->at(index))); }

    int  phase_index()  const { return phase_index_; }

    // True once the final phase's dwell gate has passed (see advance()).
    bool task_success() const { return task_success_; }

    // True while settled at a waypoint (mid-dwell, or holding after
    // task_success) — mirrors RTWholeBodyMPPI's Timer.waiting. Controllers
    // disable goal-facing heading tracking while true, matching update()'s
    // `not self.timer.waiting` check in the original.
    bool dwelling()     const { return dwelling_; }

private:
    // Point the command and active gait at phases[idx].
    void activate(int idx)
    {
        const TaskPhase& p = (*phases_)[idx];
        cmd_.goal_pos[0] = p.goal_pos[0];
        cmd_.goal_pos[1] = p.goal_pos[1];
        cmd_.goal_pos[2] = p.goal_pos[2];
        cmd_.vx = p.cmd_vel[0];
        cmd_.vy = p.cmd_vel[1];
        active_gait_ = &gaits_.at(resolve_gait_key(p));
    }

    const std::vector<TaskPhase>* phases_ = nullptr;

    // All gaits a task can use, keyed by resolve_gait_key() so both the
    // labels and any per-phase gait_path override share one map.
    // active_gait_ points at the current phase's entry.
    std::unordered_map<std::string, Gait> gaits_;
    Gait* active_gait_ = nullptr;

    MotionCommand cmd_;

    int  phase_index_  = 0;
    int  dwell_ticks_  = 0;      // cumulative ticks spent within goal_thresh
    bool task_success_ = false;  // true once the final phase's dwell gate passes
    bool dwelling_     = false;
};
