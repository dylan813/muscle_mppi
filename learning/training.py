"""gpc's training.py: fitting the policy to MPPI's plans, round by round.

  settings      train.yaml, read into Config
  loss          gpc's flow-matching loss (inside gpc's fit_policy)
  fitting       fit_policy, fit_round (gpc's jit_fit), the optimizer
  checkpoints   gpc's rule
  logging       to wandb, as muscle_params_opt/cmaes_walk.py does
  commands      train: gpc's train(), rounds of simulator episodes with the
                current policy, each round fitted (needs the controller's
                simulator in controllers/build/). Muscle by default; PD:

                  python -m learning.training train --out analysis/log/learning/<run>
                  python -m learning.training train --config learning/train_pd.yaml --out analysis/log/learning/<run>

                train --resume: continue that run after its last finished
                round (e.g. after a crash), with the settings it started with:

                  python -m learning.training train --out analysis/log/learning/<run> --resume

                fit: one round, fitted to existing episodes (the simulator's --dataset):

                  python -m learning.training fit --data analysis/data/sync_sim/sync_sim --out analysis/log/learning/<run>

Settings come from --config (default learning/train.yaml). MPPI's plans are
converted to the task's knots (mppi.KnotSpline). The policy is saved to
<out>/policy.pt, and exported for the C++ controller to <out>/policy.onnx
(policy.export_onnx). wandb keeps its local files in <out>.
"""

import argparse
import shutil
import time
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path

import torch
import wandb
import yaml
from torch import nn

from learning.mppi import (CONTROLLERS, FELL, GOAL, KnotSpline, check_choices, delete_dataset_files, load_round,
                           load_task, repo_path, round_costs, run_episodes, write_task_yaml)
from learning.policy import ModelConfig, Policy, export_onnx

# ── Settings (train.yaml; see it for each value's source) ────────────────────

DEFAULT_PATH = Path(__file__).with_name("train.yaml")


@dataclass
class MPPITaskConfig:
    controller: str
    cost: str
    name: str
    tasks_yaml: str

    def __post_init__(self):
        check_choices(self.controller, self.cost, "mppi_task")


@dataclass
class FitConfig:
    learning_rate: float
    batch_size: int
    num_epochs: int


@dataclass
class LoopConfig:
    num_rounds: int
    episodes_per_round: int
    parallel_episodes: int
    threads_per_episode: int
    policy_samples: int
    warm_start: float
    policy_device: str
    gifs_per_round: int


@dataclass
class WandbConfig:
    project: str
    run_name: str | None
    mode: str


@dataclass
class Config:
    seed: int
    mppi_task: MPPITaskConfig
    model: ModelConfig
    fit: FitConfig
    checkpoint_every: int
    loop: LoopConfig
    wandb: WandbConfig


def load_config(path: Path = DEFAULT_PATH) -> Config:
    return _build(Config, yaml.safe_load(Path(path).read_text()), str(path))


def _build(cls, node, where: str):
    """cls from a YAML mapping whose keys are exactly cls's fields."""
    if not isinstance(node, dict):
        raise ValueError(f"{where}: expected a mapping, got {node!r}")

    names = {f.name for f in fields(cls)}
    if unknown := node.keys() - names:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
    if missing := names - node.keys():
        raise ValueError(f"{where}: missing key(s) {sorted(missing)}")

    values = {}
    for f in fields(cls):
        value = node[f.name]
        if is_dataclass(f.type):
            value = _build(f.type, value, f"{where}: {f.name}")
        elif f.type in (int, float):
            value = f.type(value)
        values[f.name] = value
    return cls(**values)


# ── Loss (gpc/training.py:164-190) ───────────────────────────────────────────

SIGMA_MIN = 1e-2   # gpc's fit_policy default (Lipman et al. 2022, eq. 20-23)


def noised_plan(plan: torch.Tensor, noise: torch.Tensor, t: torch.Tensor,
                sigma_min: float = SIGMA_MIN) -> torch.Tensor:
    """The point at flow time t on the straight path from noise (t = 0) to
    plan (t = 1, up to sigma_min · noise). plan, noise [B, H, A]; t [B, 1]."""
    t = t[..., None]
    return t * plan + (1 - (1 - sigma_min) * t) * noise


def loss(model: nn.Module, y: torch.Tensor, plan: torch.Tensor,
         noise: torch.Tensor | None = None, t: torch.Tensor | None = None,
         sigma_min: float = SIGMA_MIN) -> torch.Tensor:
    """gpc's flow-matching loss, unweighted (gpc's weight is a constant in its
    code): mean squared error between the network's velocity at the noised plan
    and the path's velocity, plan - (1 - sigma_min) · noise.

    y: normalized observations [B, O]. plan: MPPI's plans [B, H, A] in network
    units. noise and t are drawn as in gpc unless given.
    """
    if noise is None:
        noise = torch.randn_like(plan)
    if t is None:
        t = torch.rand(plan.shape[0], 1, dtype=plan.dtype, device=plan.device)

    target = plan - (1 - sigma_min) * noise
    return torch.mean(torch.square(model(noised_plan(plan, noise, t, sigma_min), y, t) - target))


# ── Fitting (gpc's fit_policy and jit_fit) ───────────────────────────────────

def make_optimizer(policy: Policy, learning_rate: float) -> torch.optim.AdamW:
    """gpc's optax.adamw(learning_rate), with optax's defaults. PyTorch's
    default weight decay is 0.01; optax's is 1e-4."""
    return torch.optim.AdamW(policy.model.parameters(), lr=learning_rate,
                             betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)


def fit_policy(model: nn.Module, optimizer: torch.optim.Optimizer, y: torch.Tensor,
               plans: torch.Tensor, batch_size: int, num_epochs: int) -> torch.Tensor:
    """gpc's fit_policy: (N // batch_size) × num_epochs steps (at least one batch
    per epoch), each on batch_size rows drawn at random with replacement.

    y: normalized observations [N, O]; plans [N, H, A] in network units.
    Returns every step's loss (gpc returns only the last).
    """
    n = y.shape[0]
    steps = max(1, n // batch_size) * num_epochs
    losses = torch.empty(steps, device=y.device)
    for i in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=y.device)
        step_loss = loss(model, y[idx], plans[idx])
        optimizer.zero_grad(set_to_none=True)
        step_loss.backward()
        optimizer.step()
        losses[i] = step_loss.detach()
    return losses.cpu()


def fit_round(policy: Policy, optimizer: torch.optim.Optimizer, obs: torch.Tensor,
              plans: torch.Tensor, cfg: FitConfig) -> torch.Tensor:
    """gpc's jit_fit for one round: raw observations [N, O] and plans
    [N, H, A] in action units. Updates the normalizer with the round, then fits
    with the network in training mode (gpc: policy.model.train())."""
    device = next(policy.parameters()).device
    policy.model.train()
    y = policy.normalizer.fit_round(obs.to(device))
    return fit_policy(policy.model, optimizer, y, policy.to_network(plans.to(device)),
                      cfg.batch_size, cfg.num_epochs)


def checkpoint_due(round_index: int, every: int) -> bool:
    """gpc's rule (training.py:470): a checkpoint every `every` rounds, never after round 0."""
    return round_index > 0 and round_index % every == 0


# ── Logging ──────────────────────────────────────────────────────────────────

class RunLogger:
    """wandb.init with the run's settings as config, then one wandb.log per
    round (step = round), as cmaes_walk.py does, next to a printed summary
    line as gpc prints one per round."""

    def __init__(self, cfg: WandbConfig, config: dict, out_dir: Path, run_id: str | None = None):
        """config: what the run was set up with, shown in wandb. wandb keeps its
        local files in out_dir. run_id: a wandb run to continue (train --resume)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        self.run = wandb.init(project=cfg.project, name=cfg.run_name, config=config,
                              dir=str(out_dir), mode=cfg.mode,
                              id=run_id, resume="allow" if run_id else None)

    def log_round(self, round_index: int, metrics: dict[str, float]) -> None:
        self.run.log(metrics, step=round_index)
        print(f"round {round_index} | " + " | ".join(f"{k} {v:.4g}" for k, v in metrics.items()))

    def finish(self) -> None:
        self.run.finish()


# ── Commands (gpc's train()) ─────────────────────────────────────────────────

@dataclass
class Session:
    """What both commands train with: the policy, its optimizer (kept across
    rounds, as gpc keeps its nnx.Optimizer), the task's knots and the logger."""
    policy: Policy
    optimizer: torch.optim.Optimizer
    spline: KnotSpline
    logger: RunLogger


def set_up(cfg: Config, out: Path, logged: dict, run_id: str | None = None) -> Session:
    """gpc's train() setup, seeded. logged: what to show in wandb besides cfg.
    run_id: a wandb run to continue."""
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task, tasks_yaml = cfg.mppi_task, repo_path(cfg.mppi_task.tasks_yaml)
    lo, hi = CONTROLLERS[task.controller].action_range(load_task(task.name, tasks_yaml))
    policy = Policy(cfg.model, task.controller, lo, hi).to(device)
    print(f"training on {device}")
    return Session(policy, make_optimizer(policy, cfg.fit.learning_rate),
                   KnotSpline.from_task(task.name, tasks_yaml),
                   RunLogger(cfg.wandb, {**asdict(cfg), **logged}, out, run_id))


def finish(session: Session, cfg: Config, out: Path) -> None:
    session.policy.save(out / "policy.pt")
    export_onnx(session.policy, session.spline, out / "policy.onnx", cfg.mppi_task.name)
    print(f"saved {out / 'policy.pt'} and {out / 'policy.onnx'}")
    session.logger.finish()


RUN_CONFIG  = "train.yaml"    # in <out>: the settings the run started with, which --resume uses
RESUME_FILE = "resume.pt"     # in <out>: what --resume continues from, rewritten after every round


def round_folder(out: Path, round_index: int) -> Path:
    return out / f"round_{round_index:03d}"


def train_command(config_path: Path, out: Path) -> None:
    """Start a run at out with the settings at config_path, copied to
    <out>/train.yaml for --resume."""
    if out.exists():
        raise SystemExit(f"{out} exists: give a new --out, so runs don't mix (or --resume it)")
    cfg = load_config(config_path)
    session = set_up(cfg, out, {})
    shutil.copyfile(config_path, out / RUN_CONFIG)
    run_rounds(cfg, session, out, first_round=0)


def resume_command(out: Path) -> None:
    """Continue the run at out after its last finished round, with the settings
    it started with, and the policy, optimizer, random state and wandb run as
    that round left them. A round cut off mid-way is redone; its folder is
    kept, renamed (set_aside)."""
    resume_path = out / RESUME_FILE
    if not resume_path.exists():
        raise SystemExit(f"{resume_path} missing: the run finished no round, or predates --resume")
    cfg = load_config(out / RUN_CONFIG)
    state = torch.load(resume_path, map_location="cpu", weights_only=True)

    session = set_up(cfg, out, {}, run_id=state["wandb_id"])
    session.policy.load_state_dict(state["policy"])
    session.optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])

    first_round = state["next_round"]
    interrupted = round_folder(out, first_round)
    if interrupted.exists():
        print(f"set aside the interrupted round as {set_aside(interrupted)}")
    print(f"resuming at round {first_round}")
    run_rounds(cfg, session, out, first_round)


def set_aside(folder: Path) -> Path:
    """Rename folder to <name>_interrupted (then _interrupted_2, ...), so its
    round can be redone in an empty folder and nothing is deleted."""
    target = folder.with_name(f"{folder.name}_interrupted")
    k = 2
    while target.exists():
        target = folder.with_name(f"{folder.name}_interrupted_{k}")
        k += 1
    return folder.rename(target)


def save_resume_state(session: Session, out: Path, next_round: int) -> None:
    """What resume_command continues from. Written to a temporary file, then
    renamed, so a crash while writing leaves the previous round's intact."""
    state = {"next_round": next_round,
             "policy":     session.policy.state_dict(),
             "optimizer":  session.optimizer.state_dict(),
             "rng":        torch.get_rng_state(),
             "cuda_rng":   torch.cuda.get_rng_state_all(),
             "wandb_id":   session.logger.run.id}
    tmp = out / f"{RESUME_FILE}.tmp"
    torch.save(state, tmp)
    tmp.replace(out / RESUME_FILE)


def run_rounds(cfg: Config, session: Session, out: Path, first_round: int) -> None:
    """gpc's train() (gpc/training.py:436-475), from first_round on. Each round
    collects episodes_per_round simulator episodes with the current policy's
    samples next to MPPI's (round 0: the untrained network), fits the policy to
    that round's data only, checkpoints by gpc's rule, and logs gpc's metrics
    plus how many episodes fell or reached the goal and how many rows they
    logged. Then it saves the resume state.

    <out>/round_NNN/ keeps the policy.onnx and tasks.yaml the round collected
    with, and each episode's CSV, console log and (the first gifs_per_round)
    GIF. The episodes' --dataset files are deleted once fitted.
    """
    loop, task, cost = cfg.loop, cfg.mppi_task.name, cfg.mppi_task.cost
    controller = CONTROLLERS[cfg.mppi_task.controller]
    print(f"{loop.num_rounds} rounds of {loop.episodes_per_round} {task} episodes "
          f"({cfg.mppi_task.controller}, {cost} cost), "
          f"{loop.parallel_episodes} at a time with {loop.threads_per_episode} threads each, "
          f"{loop.policy_samples} policy samples per update next to MPPI's")

    for i in range(first_round, loop.num_rounds):
        round_dir = round_folder(out, i)
        round_dir.mkdir()
        policy_path = round_dir / "policy.onnx"
        export_onnx(session.policy, session.spline, policy_path, task)
        tasks_yaml = round_dir / "tasks.yaml"
        write_task_yaml(tasks_yaml, task, repo_path(cfg.mppi_task.tasks_yaml),
                        {"path": str(policy_path.resolve()), "num_samples": loop.policy_samples,
                         "warm_start": loop.warm_start, "device": loop.policy_device},
                        loop.threads_per_episode)

        # Collect (gpc: jit_simulate)
        prefixes = [round_dir / f"episode_{j:03d}" for j in range(loop.episodes_per_round)]
        start = time.time()
        outcomes = run_episodes(controller, cost, task, tasks_yaml, prefixes,
                                loop.parallel_episodes, loop.gifs_per_round)
        sim_time = time.time() - start
        costs = round_costs(prefixes)

        # Fit to this round's data only (gpc: jit_fit)
        obs, plans, _ = load_round(controller, prefixes)
        start = time.time()
        losses = fit_round(session.policy, session.optimizer, obs, session.spline.from_plan(plans), cfg.fit)
        fit_time = time.time() - start
        delete_dataset_files(prefixes)

        if checkpoint_due(i, cfg.checkpoint_every):
            session.policy.save(out / f"policy_ckpt_{i}.pt")   # gpc: policy_ckpt_{i}.pkl

        session.logger.log_round(i, {
            "sim/policy_cost":      costs["policy_cost"],
            "sim/mppi_cost":        costs["mppi_cost"],         # gpc: sim/spc_cost
            "sim/policy_best_frac": costs["policy_best_frac"],
            "sim/time":             sim_time,
            "sim/fell":             outcomes.count(FELL),
            "sim/reached_goal":     outcomes.count(GOAL),
            "sim/rows":             len(obs),
            "fit/loss":             losses[-1].item(),
            "fit/time":             fit_time,
        })
        save_resume_state(session, out, i + 1)

    finish(session, cfg, out)


def fit_command(cfg: Config, data: list[str], out: Path) -> None:
    """One round, fitted to existing episodes (the simulator's --dataset prefixes)."""
    session = set_up(cfg, out, {"data": data})
    obs, plans, skipped = load_round(CONTROLLERS[cfg.mppi_task.controller], data)
    if skipped:
        print(f"no data for (fell before logging): {skipped}")
    print(f"round 0: {len(obs)} rows from {len(data) - len(skipped)} episode(s), "
          f"{session.spline.horizon}-step plans as {session.spline.n_knots} knots")

    start = time.time()
    losses = fit_round(session.policy, session.optimizer, obs, session.spline.from_plan(plans), cfg.fit)
    session.logger.log_round(0, {"fit/loss": losses[-1].item(), "fit/time": time.time() - start})
    finish(session, cfg, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the flow-matching policy (learning/).")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="gpc's training loop: rounds of simulator episodes, each fitted")
    fit = commands.add_parser("fit", help="fit one round to existing episodes")
    fit.add_argument("--data", nargs="+", required=True,
                     help="episode prefixes, as given to the simulator's --dataset")
    train.add_argument("--resume", action="store_true",
                       help="continue the run at --out after its last finished round, with its own train.yaml")
    for command in (train, fit):
        command.add_argument("--config", type=Path, default=None,
                             help="settings YAML (default learning/train.yaml, muscle; PD: learning/train_pd.yaml)")
        command.add_argument("--out", type=Path, required=True,
                             help="output folder for the policy and wandb's files")
    args = parser.parse_args()

    config_path = args.config or DEFAULT_PATH
    if args.command == "fit":
        fit_command(load_config(config_path), args.data, args.out)
    elif args.resume:
        if args.config:
            parser.error("--resume continues with the run's own settings (<out>/train.yaml); drop --config")
        resume_command(args.out)
    else:
        train_command(config_path, args.out)


if __name__ == "__main__":
    main()
