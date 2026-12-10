"""gpc's sample command: one sync_sim_controller run of a task, with a trained policy's
samples next to MPPI's, as learning/runtime.yaml sets (needs controllers/build/sync_sim_controller):

    python -m learning.runtime walk --out analysis/log/learning/<run>/runtime

<out>/<name>.yaml is the task as it ran: the task from runtime.yaml's tasks_yaml,
with runtime.yaml's policy block and num_threads. sync_sim_controller writes <out>/<name>.csv,
<name>_qpos.csv and <name>.gif next to it. <name> is --name, else the task.
--num-samples and --warm-start override runtime.yaml's policy block for one run;
--mppi-samples overrides the task's n_samples (0: the policy alone).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from learning.mppi import COST_TYPE, SYNC_SIM_CONTROLLER, repo_path, write_task_yaml

SETTINGS = Path(__file__).with_name("runtime.yaml")
KEYS     = {"tasks_yaml", "num_threads", "policy"}


def run(task: str, out: Path, name: str, policy_overrides: dict, mppi_samples: int | None) -> None:
    settings = yaml.safe_load(SETTINGS.read_text())
    if set(settings) != KEYS:
        raise SystemExit(f"{SETTINGS}: expected keys {sorted(KEYS)}, got {sorted(settings)}")
    policy = {**settings["policy"], **policy_overrides}

    csv = out / f"{name}.csv"
    if csv.exists():
        raise SystemExit(f"{csv} exists: give another --name or --out")

    out.mkdir(parents=True, exist_ok=True)
    task_yaml = out / f"{name}.yaml"
    write_task_yaml(task_yaml, task, repo_path(settings["tasks_yaml"]),
                    policy, settings["num_threads"], mppi_samples)

    env = {**os.environ, "MUSCLE_MPPI_PYTHON": sys.executable}   # renders the GIF (common/harness.h)
    cmd = [str(SYNC_SIM_CONTROLLER), task, str(task_yaml.resolve()), str(csv.resolve()), "--cost", COST_TYPE]
    code = subprocess.run(cmd, env=env).returncode
    if code != 0:
        raise SystemExit(f"sync_sim_controller exited with {code}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a task with a trained policy (learning/runtime.yaml).")
    parser.add_argument("task", help="a task in runtime.yaml's tasks_yaml, e.g. walk")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--name", help="file name of this run's outputs (default: the task)")
    parser.add_argument("--num-samples", type=int, help="policy samples per update (default: runtime.yaml's)")
    parser.add_argument("--warm-start", type=float, help="warm start in [0, 1] (default: runtime.yaml's)")
    parser.add_argument("--mppi-samples", type=int, help="MPPI's samples per update (default: the task's n_samples)")
    args = parser.parse_args()

    overrides = {"num_samples": args.num_samples, "warm_start": args.warm_start}
    run(args.task, args.out, args.name or args.task, {k: v for k, v in overrides.items() if v is not None},
        args.mppi_samples)


if __name__ == "__main__":
    main()
