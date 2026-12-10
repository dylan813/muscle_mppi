"""What the C++ controller defines and writes, mirrored for Python. gpc has no
counterpart: its planner runs inside its own JAX program.

  observation layout   controllers/muscle/control/observation.h
  repo_path()          controllers/common/task_config.h
  KnotSpline           the knot steps and not_a_knot_cubic_spline() of
                       controllers/muscle/control/base_mppi.cpp
  load_round()         the files sync_sim_controller --dataset writes (controllers/muscle/sync_sim_controller.cpp)
  episodes             running sync_sim_controller with a policy (gpc's simulate_episode), and
                       what its runs report
"""

import os
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

# ── Observation layout (observation.h; see it for what each term is) ─────────

NUM_JOINTS  = 12
NUM_MUSCLES = 2 * NUM_JOINTS   # antagonistic pair per joint

# Start index of each term in y.
OBS_GOAL    = 0
OBS_GRAVITY = OBS_GOAL + 3
OBS_LIN_VEL = OBS_GRAVITY + 3
OBS_ANG_VEL = OBS_LIN_VEL + 3
OBS_Q       = OBS_ANG_VEL + 3
OBS_DQ      = OBS_Q + NUM_JOINTS
OBS_ACT     = OBS_DQ + NUM_JOINTS
OBS_DIM     = OBS_ACT + NUM_MUSCLES

# ── Repo paths (task_config.h) ───────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(path: str | Path) -> Path:
    """A repo-relative path made absolute (absolute paths pass through), as the
    C++ side's repo_path() does."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


# ── Knots (base_mppi.cpp) ────────────────────────────────────────────────────
#
# The policy outputs n_knots values per muscle, and a plan's horizon steps are
# the spline through them, built exactly as the controller builds its cubic
# noise. Knots replace whole-horizon plans because gpc's network sees only a
# short window of a plan. gpc's own plans are 3-4 steps, which the window
# covers. On 40-step plans the network mixed two modes within one plan; on
# 4 knots it doesn't.

def knot_steps(horizon: int, n_knots: int) -> list[int]:
    """BaseMPPI's knot steps: round(k · (horizon - 1) / (n_knots - 1)), with
    halves rounded up as std::round rounds them."""
    steps = [int(np.floor(k * (horizon - 1) / (n_knots - 1) + 0.5)) for k in range(n_knots)]
    if len(set(steps)) != n_knots:
        raise ValueError(f"{n_knots} knots don't fit distinct steps of a {horizon}-step horizon")
    return steps


def not_a_knot_cubic_spline(xk: np.ndarray, yk: np.ndarray, horizon: int) -> np.ndarray:
    """base_mppi.cpp's not_a_knot_cubic_spline(), evaluated at steps 0..horizon-1."""
    n = len(xk)
    t = np.arange(horizon, dtype=float)
    if n == 2:
        span = xk[1] - xk[0]
        frac = (t - xk[0]) / span if span > 0 else np.zeros(horizon)
        return yk[0] + frac * (yk[1] - yk[0])

    h = np.diff(xk)
    A, rhs = np.zeros((n, n)), np.zeros(n)
    if n == 3:
        # One interior knot: the two not-a-knot conditions are the same equation,
        # so the C++ falls back to a natural spline (S'' = 0 at both ends).
        A[0, 0] = 1.0
        A[1] = [h[0], 2 * (h[0] + h[1]), h[1]]
        rhs[1] = 3 * ((yk[2] - yk[1]) / h[1] - (yk[1] - yk[0]) / h[0])
        A[2, 2] = 1.0
    else:
        A[0, :3] = [-h[1], h[0] + h[1], -h[0]]                         # not-a-knot at x1
        for i in range(1, n - 1):
            A[i, i - 1:i + 2] = [h[i - 1], 2 * (h[i - 1] + h[i]), h[i]]
            rhs[i] = 3 * ((yk[i + 1] - yk[i]) / h[i] - (yk[i] - yk[i - 1]) / h[i - 1])
        A[n - 1, n - 3:] = [-h[n - 2], h[n - 3] + h[n - 2], -h[n - 3]]   # not-a-knot at x(n-2)

    c = np.linalg.solve(A, rhs)
    b = (yk[1:] - yk[:-1]) / h - h * (c[1:] + 2 * c[:-1]) / 3
    d = (c[1:] - c[:-1]) / (3 * h)

    out = np.empty(horizon)
    seg = 0
    for i, x in enumerate(t):
        while seg < n - 2 and x > xk[seg + 1]:
            seg += 1
        dx = x - xk[seg]
        out[i] = yk[seg] + b[seg] * dx + c[seg] * dx**2 + d[seg] * dx**3
    return out


class KnotSpline:
    """Maps between knots [N, n_knots, A] and plans [N, horizon, A]."""

    def __init__(self, horizon: int, n_knots: int):
        n_knots = min(max(n_knots, 2), horizon)   # BaseMPPI clamps it the same way
        self.horizon = horizon
        self.steps = knot_steps(horizon, n_knots)

        # The spline is linear in its knot values: column j is the spline of knot j alone.
        xk = np.array(self.steps, dtype=float)
        columns = [not_a_knot_cubic_spline(xk, np.eye(n_knots)[j], horizon) for j in range(n_knots)]
        self.basis = torch.tensor(np.stack(columns, axis=1), dtype=torch.float32)   # [horizon, n_knots]

    @classmethod
    def from_task(cls, name: str, tasks_yaml: str | Path) -> "KnotSpline":
        """The knots of a sync_sim_controller task (controllers/muscle/utils/tasks.yaml):
        its horizon and n_knots, which it must sample with (sample_type: cubic)."""
        task = yaml.safe_load(Path(tasks_yaml).read_text())[name]
        sample_type = task.get("sample_type", "normal")   # BaseMPPI's defaults
        if sample_type != "cubic":
            raise ValueError(f"task {name!r} samples {sample_type!r} noise, not cubic knots")
        return cls(task["horizon"], task.get("n_knots", 4))

    @property
    def n_knots(self) -> int:
        return len(self.steps)

    def to_plan(self, knots: torch.Tensor) -> torch.Tensor:
        """The spline through each muscle's knots, at every horizon step."""
        return torch.einsum("hk,nka->nha", self.basis.to(knots), knots)

    def from_plan(self, plans: torch.Tensor) -> torch.Tensor:
        """A plan's knots: its values at the knot steps, as the controller defines
        a knot spline (and as RTWholeBodyMPPI's perturb_action takes them).

        The controller samples cubics through the plan's knots (RTWholeBodyMPPI's
        form, base_mppi.cpp: sample_actions_cubic()), so its plans are the
        spline through these knots, apart from where clamped samples were
        averaged: on the regenerated stage-3 run, within 5e-4 for the median
        plan and muscle.
        """
        if plans.shape[1] != self.horizon:
            raise ValueError(f"plans have {plans.shape[1]} steps, the task's horizon is {self.horizon}")
        return plans[:, self.steps, :]


# ── Dataset files (sync_sim_controller --dataset) ────────────────────────────

OBS_SUFFIX  = "_obs.npy"    # sync_sim_controller.cpp's Dataset::kObsSuffix
PLAN_SUFFIX = "_plan.npy"   # sync_sim_controller.cpp's Dataset::kPlanSuffix


def load_round(prefixes: Sequence[str | Path]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Join the episodes at prefixes into one round.

    Returns observations [N, OBS_DIM], plans [N, horizon, NUM_MUSCLES] in
    activations (both float32, episodes in order), and the prefixes skipped
    because they have neither file: sync_sim_controller writes none for an episode that
    falls before logging starts.
    """
    obs, plans, skipped = [], [], []
    for prefix in prefixes:
        obs_path, plan_path = Path(f"{prefix}{OBS_SUFFIX}"), Path(f"{prefix}{PLAN_SUFFIX}")
        if not obs_path.exists() and not plan_path.exists():
            skipped.append(str(prefix))
            continue
        if obs_path.exists() != plan_path.exists():
            raise FileNotFoundError(f"{prefix}: has only one of {OBS_SUFFIX}, {PLAN_SUFFIX}")

        y, u = np.load(obs_path), np.load(plan_path)
        if y.ndim != 2 or y.shape[1] != OBS_DIM:
            raise ValueError(f"{obs_path}: shape {y.shape}, expected (N, {OBS_DIM})")
        if u.ndim != 3 or u.shape[2] != NUM_MUSCLES:
            raise ValueError(f"{plan_path}: shape {u.shape}, expected (N, horizon, {NUM_MUSCLES})")
        if len(y) != len(u):
            raise ValueError(f"{prefix}: {len(y)} observations but {len(u)} plans")
        if plans and u.shape[1] != plans[0].shape[1]:
            raise ValueError(f"{plan_path}: horizon {u.shape[1]}, earlier episodes {plans[0].shape[1]}")

        obs.append(y)
        plans.append(u)

    if not obs:
        raise ValueError(f"no episode data at any of {[str(p) for p in prefixes]}")
    return torch.from_numpy(np.concatenate(obs)), torch.from_numpy(np.concatenate(plans)), skipped


# ── Episodes (sync_sim_controller runs; gpc's simulate_episode) ──────────────

SYNC_SIM_CONTROLLER = REPO_ROOT / "controllers/build/sync_sim_controller"

# The cost MPPI plans with in every episode (sync_sim_controller --cost).
COST_TYPE = "activation"

# How an episode ended: sync_sim_controller stops when the robot falls, when the task's
# final phase is reached and held, or at the task's sim_duration.
FELL, GOAL, TIME = "fell", "goal", "time"

# sync_sim_controller's console lines for the first two (common/harness.h: run_sim),
# worded stably for run_trials.sh.
FELL_LINE = "Robot fell at t="
GOAL_LINE = "Task complete at t="


def write_task_yaml(path: Path, task: str, tasks_yaml: Path, policy: dict, threads: int,
                    mppi_samples: int | None = None) -> None:
    """A tasks YAML holding only `task`, as tasks_yaml defines it, with a
    policy: block (PolicyParams, controllers/muscle/utils/tasks.h: path,
    num_samples, warm_start) and `threads` OpenMP threads for its rollouts.
    mppi_samples replaces the task's n_samples (0: the policy's samples alone)."""
    node = yaml.safe_load(Path(tasks_yaml).read_text())[task]
    node["policy"] = policy
    node["num_threads"] = threads
    if mppi_samples is not None:
        node["n_samples"] = mppi_samples
    Path(path).write_text(yaml.safe_dump({task: node}, sort_keys=False))


def episode_outcome(console: str) -> str:
    """FELL, GOAL or TIME, from a sync_sim_controller run's console output."""
    if FELL_LINE in console:
        return FELL
    if GOAL_LINE in console:
        return GOAL
    return TIME


def run_episodes(task: str, tasks_yaml: Path, prefixes: Sequence[Path], parallel: int,
                 gifs: int) -> list[str]:
    """Run sync_sim_controller once per prefix, `parallel` at a time, and return how each
    episode ended. Each writes <prefix>.csv, <prefix>_qpos.csv, its --dataset
    files and its console output to <prefix>.log; the first `gifs` also
    render <prefix>.gif. GIFs render with this Python ($MUSCLE_MPPI_PYTHON)."""
    env = {**os.environ, "MUSCLE_MPPI_PYTHON": sys.executable}

    def run(index: int, prefix: Path) -> str:
        cmd = [str(SYNC_SIM_CONTROLLER), task, str(tasks_yaml), f"{prefix}.csv", "--cost", COST_TYPE,
               "--dataset", str(prefix)]
        if index >= gifs:
            cmd.append("--no-gif")
        log = Path(f"{prefix}.log")
        with log.open("w") as out:
            code = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, env=env).returncode
        if code != 0:
            raise RuntimeError(f"sync_sim_controller exited with {code}; see {log}")
        return episode_outcome(log.read_text())

    with ThreadPoolExecutor(parallel) as pool:
        return list(pool.map(run, range(len(prefixes)), prefixes))


def round_costs(prefixes: Sequence[Path]) -> dict[str, float]:
    """gpc's per-round costs (gpc/training.py:365-372), over every logged step of
    every episode: the mean lowest cost among MPPI's samples and among the
    policy's (sync_sim_controller's mppi_min, policy_min columns), and the share of steps
    where the policy's is lower."""
    steps = pd.concat([pd.read_csv(f"{prefix}.csv", usecols=["mppi_min", "policy_min"])
                       for prefix in prefixes])
    return {"mppi_cost":        steps["mppi_min"].mean(),
            "policy_cost":      steps["policy_min"].mean(),
            "policy_best_frac": (steps["policy_min"] < steps["mppi_min"]).mean()}


def delete_dataset_files(prefixes: Sequence[Path]) -> None:
    """Remove the episodes' --dataset files, once fitted (gpc keeps no data
    between rounds). Their CSVs, logs and GIFs stay."""
    for prefix in prefixes:
        for suffix in (OBS_SUFFIX, PLAN_SUFFIX):
            Path(f"{prefix}{suffix}").unlink(missing_ok=True)
