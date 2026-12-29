#pragma once

// Run logging for the standalone sims (used by run_sim() in harness.h): output
// file naming, the shared CSV and qpos log rows, and rendering a logged rollout
// to a GIF, and copying a finished run into a trial directory (--save).
//
// Output only — nothing here feeds back into the controller or the simulation.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <string>
#include <system_error>
#include <vector>

#include <mujoco/mujoco.h>

#include "control_utils.h"
#include "task_config.h"

// ============================================================================
// Output files
// ============================================================================

// Open an output log for writing. The output directory only holds gitignored
// CSVs, so a fresh checkout may not have it — create it rather than let
// ofstream fail silently. Prints an error and returns false on failure.
inline bool open_output(const std::string& path, std::ofstream& out)
{
    const std::filesystem::path dir = std::filesystem::path(path).parent_path();
    if (!dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    out.open(path);
    if (!out) { fprintf(stderr, "Cannot open %s for writing\n", path.c_str()); return false; }
    return true;
}

// An output CSV path with a guaranteed ".csv" extension (appended if missing),
// so every companion file name below can be derived from it reliably.
inline std::string with_csv_extension(const std::string& path)
{
    return std::filesystem::path(path).extension() == ".csv" ? path : path + ".csv";
}

// An output CSV path without its ".csv" — the base every run file is named from.
inline std::string output_stem(const std::string& csv_path)
{
    std::filesystem::path p(csv_path);
    if (p.extension() == ".csv") p.replace_extension();
    return p.string();
}

// Companion qpos log path: <name>.csv -> <name>_qpos.csv.
inline std::string qpos_path_for(const std::string& csv_path)
{
    return output_stem(csv_path) + "_qpos.csv";
}

// Rollout GIF path for a CSV: <name>.csv -> <name>.gif.
inline std::string gif_path_for(const std::string& csv_path)
{
    return output_stem(csv_path) + ".gif";
}

// ============================================================================
// CSV and qpos rows
// ============================================================================

// Foot geoms in the usual leg order (FR, FL, RR, RL — the order the joint
// columns use), resolved by the names go2.xml gives the class="foot" geoms.
// gid < 0 for a model without that geom, whose foot then logs zero force.
struct FootGeoms {
    int gid[4] = {-1, -1, -1, -1};
};

inline FootGeoms find_foot_geoms(const mjModel* m)
{
    static const char* kNames[4] = {"FR", "FL", "RR", "RL"};
    FootGeoms feet;
    for (int i = 0; i < 4; ++i) feet.gid[i] = mj_name2id(m, mjOBJ_GEOM, kNames[i]);
    return feet;
}

// Per-foot ground reaction force, summed over that foot's contacts: fn along
// the contact normal, ft the magnitude of the two tangential (friction)
// components. Call right after mj_step(), where d->contact and d->efc_force
// still describe the contacts of the step just taken — i.e. the forces that
// produced this row's state, matching the torque convention in run_sim().
//
// A foot can hold several contacts at once (the foot geom is a sphere on a
// mesh, and rough terrain adds more), so the sum is the total the foot carried,
// not one contact point's share.
inline void foot_contact_forces(const mjModel* m, const mjData* d, const FootGeoms& feet,
                               double fn[4], double ft[4])
{
    for (int i = 0; i < 4; ++i) { fn[i] = 0.0; ft[i] = 0.0; }

    for (int c = 0; c < d->ncon; ++c) {
        const mjContact& con = d->contact[c];
        int foot = -1;
        for (int i = 0; i < 4; ++i)
            if (feet.gid[i] >= 0 && (con.geom[0] == feet.gid[i] || con.geom[1] == feet.gid[i])) {
                foot = i;
                break;
            }
        if (foot < 0) continue;

        // Contact-frame wrench: [0] normal, [1..2] tangential, [3..5] torques.
        mjtNum f[6] = {};
        mj_contactForce(m, d, c, f);
        fn[foot] += f[0];
        ft[foot] += std::sqrt(f[1] * f[1] + f[2] * f[2]);
    }
}

// Columns every sim logs; each variant appends its own and then writes "\n".
inline void write_csv_header_base(std::ostream& csv)
{
    csv << "t,px,py,pz,vx,vy,vz,qw,roll_deg,wx,wy,wz";
    for (int j = 0; j < NUM_JOINTS; ++j) csv << ",dq_j" << j;
    static const char* kLegs[4] = {"FR", "FL", "RR", "RL"};
    for (int i = 0; i < 4; ++i) csv << ",fn_" << kLegs[i];
    for (int i = 0; i < 4; ++i) csv << ",ft_" << kLegs[i];
    csv << ",solve_ms";
}

// One row of the shared columns. `pos` is whichever position the variant's
// cost scores (the trunk origin, for both); velocity is
// the free joint's linear velocity in body-frame axes.
//
// wx/wy/wz are the free joint's angular velocity, which MuJoCo keeps in the
// body frame — the same values a gyro reads and RobotState::gyro carries.
// solve_ms is the compute time of the solve whose command this step ran. It is a
// diagnostic only: the sims are lock-step, so it never affects the dynamics, and
// it moves with machine load and contact count.
inline void write_csv_row_base(std::ostream& csv, double t, const double pos[3],
                               const mjModel* m, const mjData* d, const int qv[NUM_JOINTS],
                               const FootGeoms& feet, double solve_ms)
{
    const double qw  = d->qpos[3];
    const double roll = 2.0 * std::acos(std::clamp(std::abs(qw), 0.0, 1.0))
                        * 180.0 / M_PI;

    // Rotate world-frame free-joint velocity into body frame (xmat
    // is the body->world rotation, so its transpose maps world->body).
    double xmat[9], v_body[3];
    mju_quat2Mat(xmat, d->qpos + 3);
    world_to_body(xmat, d->qvel, v_body);

    double fn[4], ft[4];
    foot_contact_forces(m, d, feet, fn, ft);

    csv << t << ","
        << pos[0] << "," << pos[1] << "," << pos[2] << ","
        << v_body[0] << "," << v_body[1] << "," << v_body[2] << ","
        << qw << "," << roll << ","
        << d->qvel[3] << "," << d->qvel[4] << "," << d->qvel[5];
    for (int j = 0; j < NUM_JOINTS; ++j) csv << "," << d->qvel[qv[j]];
    for (int i = 0; i < 4; ++i) csv << "," << fn[i];
    for (int i = 0; i < 4; ++i) csv << "," << ft[i];
    csv << "," << solve_ms;
}

// Full qpos row, used by analysis/render_gif.py.
inline void write_qpos_row(std::ostream& out, const mjModel* m, const mjData* d)
{
    for (int i = 0; i < m->nq; ++i)
        out << d->qpos[i] << (i < m->nq - 1 ? "," : "\n");
}

// ============================================================================
// Rollout GIF
// ============================================================================

// Single-quote a string for /bin/sh.
inline std::string shell_quote(const std::string& s)
{
    std::string out = "'";
    for (char c : s) out += (c == '\'') ? std::string("'\\''") : std::string(1, c);
    return out + "'";
}

// Render a qpos log to a GIF with analysis/render_gif.py, replacing any existing
// GIF at gif_path first so a failed render can't leave a stale one behind under
// the new run's name. Uses $MUSCLE_MPPI_PYTHON if set (a Python with mujoco,
// numpy, pyyaml and Pillow), else python3, and headless EGL rendering unless
// MUJOCO_GL is already set. Returns true if the GIF was written.
inline bool render_rollout_gif(const std::string& qpos_path, const std::string& gif_path,
                               const std::string& task_name, const std::string& yaml_path)
{
    std::error_code ec;
    std::filesystem::remove(gif_path, ec);

    const char* py = std::getenv("MUSCLE_MPPI_PYTHON");
    const std::string cmd =
        std::string("MUJOCO_GL=\"${MUJOCO_GL:-egl}\" ") + shell_quote(py && *py ? py : "python3")
        + " " + shell_quote(repo_path("analysis/render_gif.py"))
        + " " + shell_quote(qpos_path) + " " + shell_quote(gif_path)
        + " " + shell_quote(task_name) + " " + shell_quote(yaml_path);

    std::fflush(stdout);   // keep our console lines ahead of the script's output
    const int rc = std::system(cmd.c_str());
    return rc == 0 && std::filesystem::exists(gif_path, ec);
}

// ============================================================================
// Saved trials (--save)
// ============================================================================

// By default both sims overwrite a single working CSV pair each run
// (analysis/data/sync_sim/sync_sim.csv + _qpos.csv, and the pd_sync_sim_controller
// equivalents under analysis/data/pd_sync_sim/).
// That is fine for a one-off look, but destroys the previous run — no good for
// running the same task N times and analysing the spread.
//
// Passing `--save <name>` copies the run's logs, after the run finishes, into
//   <repo>/analysis/log/trials/<name>/trial_NNN/
// where NNN is the next free index under that name. The working CSVs are still
// written where they always were, so render_gif.py / plot_walk_leg.py keep
// working unchanged against the latest run.
//
// Nothing here touches the positional [task] [yaml] [output.csv] interface —
// muscle_params_opt/objective.py drives sync_sim_controller that way and must keep working.
namespace trial_log {

namespace fs = std::filesystem;

// Pull "--save <name>" / "--save=<name>" out of argv, leaving the positional
// arguments (argv[0] included, at index 0) so callers can index them exactly as
// they did before this flag existed. `name` is left empty when the flag is
// absent.
inline std::vector<std::string> parse_args(int argc, char** argv, std::string& name)
{
    std::vector<std::string> positional;
    name.clear();

    for (int i = 0; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i > 0 && arg.rfind("--save=", 0) == 0) {
            name = arg.substr(7);
        } else if (i > 0 && arg == "--save") {
            if (i + 1 < argc) {
                name = argv[++i];
            } else {
                fprintf(stderr, "--save needs a trial name; ignoring.\n");
            }
        } else {
            positional.push_back(arg);
        }
    }
    return positional;
}

// Repo root, found by walking up from the running executable until a directory
// holding analysis/log turns up. Resolved from /proc/self/exe rather than the
// CWD so --save behaves the same whether the binary is launched from build/ or
// from a CMA-ES worker's scratch directory.
inline std::string repo_root()
{
    std::error_code ec;
    fs::path exe = fs::canonical("/proc/self/exe", ec);
    if (ec) return {};

    for (fs::path dir = exe.parent_path(); !dir.empty(); dir = dir.parent_path()) {
        if (fs::is_directory(dir / "analysis" / "log", ec)) return dir.string();
        if (dir == dir.root_path()) break;
    }
    return {};
}

// Copy `files` into the next free trial directory under `name`. Returns the
// directory used, or "" if the trial could not be saved (the sim's own output
// is already on disk either way, so callers just warn and carry on).
inline std::string save(const std::string& name, const std::vector<std::string>& files)
{
    if (name.empty()) return {};
    if (name.find("..") != std::string::npos) {
        fprintf(stderr, "Trial name '%s' must not contain '..' — not saving.\n", name.c_str());
        return {};
    }

    const std::string root = repo_root();
    if (root.empty()) {
        fprintf(stderr, "Could not locate the repo root (no analysis/log above the "
                        "executable) — not saving trial.\n");
        return {};
    }

    std::error_code ec;
    const fs::path trial_root = fs::path(root) / "analysis" / "log" / "trials" / name;
    fs::create_directories(trial_root, ec);
    if (ec) {
        fprintf(stderr, "Could not create %s: %s\n", trial_root.c_str(), ec.message().c_str());
        return {};
    }

    // Claim the next index by creating the directory: create_directory returns
    // false for one that already exists, so concurrent trials under the same
    // name (parallel workers) each land on a distinct index instead of
    // overwriting one another.
    fs::path trial_dir;
    for (int i = 1; i <= 9999; ++i) {
        char buf[16];
        snprintf(buf, sizeof(buf), "trial_%03d", i);
        const fs::path candidate = trial_root / buf;
        if (fs::create_directory(candidate, ec) && !ec) {
            trial_dir = candidate;
            break;
        }
    }
    if (trial_dir.empty()) {
        fprintf(stderr, "No free trial index under %s — not saving trial.\n", trial_root.c_str());
        return {};
    }

    for (const std::string& file : files) {
        if (!fs::exists(file, ec)) continue;
        const fs::path dst = trial_dir / fs::path(file).filename();
        fs::copy_file(file, dst, fs::copy_options::overwrite_existing, ec);
        if (ec)
            fprintf(stderr, "Could not copy %s: %s\n", file.c_str(), ec.message().c_str());
    }
    return trial_dir.string();
}

}  // namespace trial_log
