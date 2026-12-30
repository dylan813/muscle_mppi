"""gpc's sample command: one simulator run of a task, with a trained policy's
samples next to MPPI's, as a settings YAML says (needs the controller's simulator
in controllers/build/). Muscle by default (learning/runtime.yaml); PD:

    python -m learning.runtime walk --out analysis/log/learning/<run>/runtime
    python -m learning.runtime walk --config learning/runtime_pd.yaml --out analysis/log/learning/<run>/runtime

<out>/<name>.yaml is the task as it ran: the task from the settings' tasks_yaml,
with their policy block and num_threads. The simulator writes <out>/<name>.csv,
<name>_qpos.csv and <name>.gif next to it. <name> is --name, else the task.
--num-samples and --warm-start override the settings' policy block for one run;
--mppi-samples overrides the task's n_samples (0: the policy alone).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from learning.mppi import CONTROLLERS, check_choices, repo_path, write_task_yaml

DEFAULT_PATH = Path(__file__).with_name("runtime.yaml")
KEYS         = {"controller", "cost", "tasks_yaml", "num_threads", "policy"}


def run(config_path: Path, task: str, out: Path, name: str, policy_overrides: dict,
        mppi_samples: int | None) -> None:
    settings = yaml.safe_load(config_path.read_text())
    if set(settings) != KEYS:
        raise SystemExit(f"{config_path}: expected keys {sorted(KEYS)}, got {sorted(settings)}")
    check_choices(settings["controller"], settings["cost"], str(config_path))
    simulator = CONTROLLERS[settings["controller"]].simulator
    policy = {**settings["policy"], **policy_overrides}

    csv = out / f"{name}.csv"
    if csv.exists():
        raise SystemExit(f"{csv} exists: give another --name or --out")

    out.mkdir(parents=True, exist_ok=True)
    task_yaml = out / f"{name}.yaml"
    write_task_yaml(task_yaml, task, repo_path(settings["tasks_yaml"]),
                    policy, settings["num_threads"], mppi_samples)

    env = {**os.environ, "MUSCLE_MPPI_PYTHON": sys.executable}   # renders the GIF (common/harness.h)
    cmd = [str(simulator), task, str(task_yaml.resolve()), str(csv.resolve()), "--cost", settings["cost"]]
    code = subprocess.run(cmd, env=env).returncode
    if code != 0:
        raise SystemExit(f"{simulator.name} exited with {code}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a task with a trained policy.")
    parser.add_argument("task", help="a task in the settings' tasks_yaml, e.g. walk")
    parser.add_argument("--config", type=Path, default=DEFAULT_PATH,
                        help="settings YAML (default learning/runtime.yaml, muscle; PD: learning/runtime_pd.yaml)")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--name", help="file name of this run's outputs (default: the task)")
    parser.add_argument("--num-samples", type=int, help="policy samples per update (default: the settings')")
    parser.add_argument("--warm-start", type=float, help="warm start in [0, 1] (default: the settings')")
    parser.add_argument("--mppi-samples", type=int, help="MPPI's samples per update (default: the task's n_samples)")
    args = parser.parse_args()

    overrides = {"num_samples": args.num_samples, "warm_start": args.warm_start}
    run(args.config, args.task, args.out, args.name or args.task,
        {k: v for k, v in overrides.items() if v is not None}, args.mppi_samples)


if __name__ == "__main__":
    main()
