#pragma once

// What one solve planned from (RolloutContext, mppi_locomotion.h) and the plan
// it chose, one row per solve, as float64 .npy files: sync_sim_controller --contexts
// writes them (ContextWriter), cost_metrics reads rows back (ContextReader)
// and rolls plans out from them exactly as those solves' update() did.
//
//   <prefix>_state.npy       (N, 37)                    RobotState: pos 3, quat 4, vel 3, gyro 3, q 12, dq 12
//   <prefix>_activation.npy  (N, NUM_MUSCLES)           filtered activations
//   <prefix>_goal.npy        (N, 9)                     goal_quat 4, command goal_pos 3, vx, vy
//   <prefix>_plan.npy        (N, horizon, NUM_MUSCLES)  the plan update() chose
// and the gait references of the run's cost type (gait_ref_files()):
//   CostType::Activation
//   <prefix>_gait_ref.npy    (N, horizon, NUM_MUSCLES)  activation reference per horizon step
//   <prefix>_gait_forces.npy (N, horizon, NUM_FOOT_FORCES) its planned stance forces per horizon step
//   CostType::Joint
//   <prefix>_gait_ref_q.npy  (N, horizon, NUM_JOINTS)   joint angle reference per horizon step
//   <prefix>_gait_ref_dq.npy (N, horizon, NUM_JOINTS)   joint velocity reference per horizon step

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "mppi_locomotion.h"
#include "../../common/npy_reader.h"
#include "../../common/npy_writer.h"

constexpr int kContextStateSize = 3 + 4 + 3 + 3 + 2 * NUM_JOINTS;
constexpr int kContextGoalSize  = 4 + 3 + 2;

// A gait reference file: the RolloutContext vector it holds, `width` values
// per horizon step.
struct GaitRefFile {
    const char*                          suffix;
    int                                  width;
    std::vector<double> RolloutContext::* field;
};

inline std::vector<GaitRefFile> gait_ref_files(CostType type)
{
    if (type == CostType::Activation)
        return {{"_gait_ref.npy",    NUM_MUSCLES,     &RolloutContext::gait_ref},
                {"_gait_forces.npy", NUM_FOOT_FORCES, &RolloutContext::gait_forces}};
    return {{"_gait_ref_q.npy",  NUM_JOINTS, &RolloutContext::gait_ref_q},
            {"_gait_ref_dq.npy", NUM_JOINTS, &RolloutContext::gait_ref_dq}};
}

// Every file either cost type writes, to clear a prefix before a run.
inline std::vector<std::string> context_file_suffixes()
{
    std::vector<std::string> suffixes = {"_state.npy", "_activation.npy", "_goal.npy", "_plan.npy"};
    for (CostType type : {CostType::Activation, CostType::Joint})
        for (const GaitRefFile& f : gait_ref_files(type)) suffixes.push_back(f.suffix);
    return suffixes;
}

class ContextWriter {
public:
    ContextWriter(const std::string& prefix, int horizon, CostType type)
        : state_(prefix + "_state.npy", {kContextStateSize}, NpyDtype::Float64),
          activation_(prefix + "_activation.npy", {NUM_MUSCLES}, NpyDtype::Float64),
          goal_(prefix + "_goal.npy", {kContextGoalSize}, NpyDtype::Float64),
          plan_(prefix + "_plan.npy", {horizon, NUM_MUSCLES}, NpyDtype::Float64),
          gait_ref_files_(gait_ref_files(type))
    {
        gait_refs_.reserve(gait_ref_files_.size());
        for (const GaitRefFile& f : gait_ref_files_)
            gait_refs_.emplace_back(prefix + f.suffix, std::vector<int>{horizon, f.width}, NpyDtype::Float64);
    }

    void append(const RolloutContext& c, const std::vector<double>& plan)
    {
        const RobotState& s = c.state;
        std::vector<double> state;
        auto add = [&state](const double* values, int n) { state.insert(state.end(), values, values + n); };
        add(s.pos, 3);
        add(s.quat, 4);
        add(s.vel, 3);
        add(s.gyro, 3);
        add(s.q, NUM_JOINTS);
        add(s.dq, NUM_JOINTS);

        std::vector<double> goal(c.goal_quat, c.goal_quat + 4);
        goal.insert(goal.end(), c.command.goal_pos, c.command.goal_pos + 3);
        goal.push_back(c.command.vx);
        goal.push_back(c.command.vy);

        state_.append(state.data());
        activation_.append(c.activation);
        goal_.append(goal.data());
        plan_.append(plan.data());
        for (size_t i = 0; i < gait_refs_.size(); ++i)
            gait_refs_[i].append((c.*gait_ref_files_[i].field).data());
    }

private:
    NpyWriter state_, activation_, goal_, plan_;
    std::vector<GaitRefFile> gait_ref_files_;
    std::vector<NpyWriter>   gait_refs_;   // one per gait_ref_files_ entry
};

// The files at prefix, written under cost type `type`, loaded once; read()
// gives any row's context and the plan it chose. The constructor throws if a
// file is missing, or its shape doesn't match horizon or the other files' row count.
class ContextReader {
public:
    ContextReader(const std::string& prefix, int horizon, CostType type)
        : state_(load(prefix, "_state.npy", {kContextStateSize})),
          activation_(load(prefix, "_activation.npy", {NUM_MUSCLES})),
          goal_(load(prefix, "_goal.npy", {kContextGoalSize})),
          plan_(load(prefix, "_plan.npy", {horizon, NUM_MUSCLES})),
          gait_ref_files_(gait_ref_files(type))
    {
        for (const GaitRefFile& f : gait_ref_files_)
            gait_refs_.push_back(load(prefix, f.suffix, {horizon, f.width}));

        std::vector<const NpyArray*> arrays = {&activation_, &goal_, &plan_};
        for (const NpyArray& a : gait_refs_) arrays.push_back(&a);
        for (const NpyArray* a : arrays)
            if (a->shape[0] != rows())
                throw std::runtime_error("ContextReader: the files at " + prefix + " hold different row counts");
    }

    int rows() const { return state_.shape[0]; }

    // Row `row`'s context, and in plan the plan it chose. Throws if there's no such row.
    RolloutContext read(int row, std::vector<double>& plan) const;

private:
    // The file at prefix + suffix, after checking its rows are row_shape.
    static NpyArray load(const std::string& prefix, const std::string& suffix, const std::vector<int>& row_shape)
    {
        NpyArray a = read_npy(prefix + suffix);
        std::vector<int> expected = {a.shape.empty() ? 0 : a.shape[0]};
        expected.insert(expected.end(), row_shape.begin(), row_shape.end());
        if (a.shape != expected)
            throw std::runtime_error("ContextReader: unexpected shape in " + prefix + suffix);
        return a;
    }

    // Values in one row of file a, and where row `row` starts (load() checked
    // every row has the shape the layout above says).
    static size_t row_size(const NpyArray& a) { return a.values.size() / static_cast<size_t>(a.shape[0]); }
    static const double* row_start(const NpyArray& a, int row)
    {
        return a.values.data() + static_cast<size_t>(row) * row_size(a);
    }

    NpyArray state_, activation_, goal_, plan_;
    std::vector<GaitRefFile> gait_ref_files_;
    std::vector<NpyArray>    gait_refs_;   // one per gait_ref_files_ entry
};

inline RolloutContext ContextReader::read(int row, std::vector<double>& plan) const
{
    if (row < 0 || row >= rows())
        throw std::runtime_error("ContextReader: no row " + std::to_string(row) + " (" + std::to_string(rows())
                                 + " rows)");

    RolloutContext c;

    const double* next = row_start(state_, row);
    auto take = [&next](double* values, int n) { std::copy(next, next + n, values); next += n; };
    take(c.state.pos, 3);
    take(c.state.quat, 4);
    take(c.state.vel, 3);
    take(c.state.gyro, 3);
    take(c.state.q, NUM_JOINTS);
    take(c.state.dq, NUM_JOINTS);
    c.state.valid = true;

    const double* activation = row_start(activation_, row);
    std::copy(activation, activation + NUM_MUSCLES, c.activation);

    for (size_t i = 0; i < gait_refs_.size(); ++i) {
        const double* ref = row_start(gait_refs_[i], row);
        (c.*gait_ref_files_[i].field).assign(ref, ref + row_size(gait_refs_[i]));
    }

    const double* goal = row_start(goal_, row);
    std::copy(goal, goal + 4, c.goal_quat);
    std::copy(goal + 4, goal + 7, c.command.goal_pos);
    c.command.vx = goal[7];
    c.command.vy = goal[8];

    const double* chosen = row_start(plan_, row);
    plan.assign(chosen, chosen + row_size(plan_));
    return c;
}
