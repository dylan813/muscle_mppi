# Muscle-Inspired Torque-Level Control for Legged Locomotion with Sampling-Based MPC

# Installation

```bash
git clone https://github.com/dylan813/muscle_mppi.git
git submodule update --init --recursive
```

The `unitree_mujoco` submodule is our fork ([dylan813/unitree_mujoco](https://github.com/dylan813/unitree_mujoco), branch `muscle`): its simulator applies each motor command inside the physics step, using the joint state that step starts from.

After following documentation from [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/main) and [unitree_sdk2](https://github.com/unitreerobotics/unitree_sdk2) for C++ simulation, run their tests. Below are the spcific tests you should verify from the unitree_mujoco repository.
```bash
cd muscle_mppi/unitree_mujoco/simulate/build
./unitree_mujoco -r go2 -s scene_terrain.xml
```

```bash
cd muscle_mppi/unitree_mujoco/example/cpp/build
./stand_go2
```

## Conda
```bash
cd muscle_mppi
PYTHONNOUSERSITE=1 conda env create -f environment.yml
conda activate muscle
pip install -e .
conda env config vars set LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn/lib"
conda activate muscle
```

- `PYTHONNOUSERSITE=1` keeps pip from skipping packages already in `~/.local`.
- `pip install -e .` installs `learning/` as a package (`pyproject.toml`).
- `LD_LIBRARY_PATH` points the C++ controller's ONNX Runtime at torch's CUDA 12 cuDNN, for running the policy on the GPU. It is set after creation because the path contains the env's location; the second `activate` applies it.

# DDS Configuration

The simulator and controller communicate over CycloneDDS. By default it uses shared memory transport, which can cause silent message drops between processes on the same machine. Disabling it forces traffic over the loopback network which is reliable for local simulation.

Set this in **every terminal** before running the sim or any controller (`launch_sim.sh` sets it for you if it isn't set):
```bash
export CYCLONEDDS_URI='<CycloneDDS><Domain><SharedMemory><Enable>false</Enable></SharedMemory></Domain></CycloneDDS>'
```

# Running the MPPI Controller Implementations

Controller code lives in `controllers/`: `muscle/` is the muscle-actuated controller, `pd/` is the PD-actuated baseline, and `common/` holds code shared by both. One CMake project builds every binary into `controllers/build/`.

The binaries can be run from any directory. CMake compiles in the repo's absolute path, and the default task YAML, the gait files, the default output CSVs and every `model_path` inside a task YAML are resolved against it (`controllers/common/task_config.h`). Paths you pass on the command line stay relative to your current directory. If you move or re-clone the repo, re-run `cmake` so the compiled-in path is updated.

Build implementations
```bash
cd muscle_mppi/controllers/
mkdir build && cd build
cmake ..
make -j$(nproc)
```

The build also makes `libmuscle_mppi.so`, both variants behind one interface (`controllers/robot_mppi.h`) for use from another robot stack such as quad-sdk. From a CMake project, use `find_package(muscle_mppi)` with `muscle_mppi_DIR` set to `controllers/build/`.

# Online Sim

`controller` (muscle) and `pd_controller` (PD) run MPPI in real time against the unitree_mujoco simulator over DDS: the simulator keeps its own clock, and the controller plans once per task `dt` of that clock while the robot keeps moving. `launch_sim.sh` starts both, each on its own CPU cores; on shared cores MPPI's threads starve the simulator and its clock stalls during solves.

Terminal 1: the simulator, on the task's own scene file (its `model_path`, the file MPPI's model is built from)
```bash
cd muscle_mppi
./launch_sim.sh sim walk
```

Terminal 2: the controller. Press Enter to stand the robot up; MPPI takes over after the 4 s stand-up.
```bash
cd muscle_mppi
./launch_sim.sh controller lo walk --cost activation --name test1
```

For PD, add `--variant pd` (its tasks are in `controllers/pd/utils/tasks_pd.yaml`):
```bash
./launch_sim.sh --variant pd controller lo walk --cost joint --name test1
```

To run a learned policy, pass a task YAML with a `policy:` block and the cost the policy was trained on:
```bash
./launch_sim.sh --variant pd controller lo walk analysis/log/learning/pd_walk_joint/runtime/walk_policy1_mppi30.yaml --cost joint --name policy1
```
A solve must finish within the task's `dt`; on an RTX 5070 Ti, 1 policy sample next to MPPI's 30 fits in 10 ms and 30 policy samples do not.

The simulator needs a display; over SSH, point `DISPLAY` (and `XAUTHORITY`) at the machine's desktop session. `launch_sim.sh` also gives the controller `OMP_WAIT_POLICY=passive` (idle MPPI threads sleep instead of spinning) unless it is set. `./launch_sim.sh plan` prints the detected cores and the split, and `./launch_sim.sh --help` lists everything.

| Option (before the subcommand) | Effect |
|---|---|
| `--variant muscle\|pd` | which controller runs (default `muscle`) |
| `--threads N` | MPPI threads, as `OMP_NUM_THREADS` (default: one per controller CPU) |
| `--sim-cores N` | physical cores for the simulator (default 1, the highest-numbered) |
| `--sim-cpus LIST`, `--ctrl-cpus LIST` | explicit CPU lists instead |
| `--no-pin` | no pinning |

`./launch_sim.sh sweep 7 9 11 13 -- --cost activation` runs the controller once per MPPI thread count on the same CPUs, restarting the simulator each time.

A run stops on a fall, when the task is complete (`end_on: success`), after `sim_duration`, or on Ctrl-C. It leaves the robot a command it keeps after the controller exits: the stand-up controller holding the standing pose (task complete, duration), or zero torque with damping (fall, Ctrl-C). The controller refuses tasks it can't run the way the synchronized sim does: `motor.substeps` other than 1, a `push:` block, `kd_sim` different from the model's joint damping (muscle), or a `dt` that isn't whole milliseconds.

The PD controller sends its joint targets and gains, and the motor runs the PD law at its own rate. MPPI plans with `pd.joint_damping`, which the robot's joints don't have, so the difference is added to the motor's kd (3 → 3.9 hip, 4.9 thigh and calf for `walk`).

Output goes to `analysis/data/online_sim/` (or `pd_online_sim/`): `<name>.csv`, `<name>_qpos.csv` and a rollout `<name>.gif`, named `online_sim` (or `pd_online_sim`) by default. The CSV has the synchronized sim's columns where the robot's messages allow, plus timing columns; `controllers/common/realtime.h` and each controller's source list them.

| Flag | Effect |
|---|---|
| `--cost activation\|joint` | required: the cost MPPI plans with, as in the synchronized sims |
| `--name <run>` | name the output files |
| `--no-gif` | skip the GIF |
| `--tick-log` | also write `<name>_ticks.csv`: every state message from the simulator (1 kHz), with joint velocities, torques and the command in effect |
| `--plan-cost` | add the `plan_*` columns (PD: `plan_cost`): one extra rollout per step, off by default so it doesn't affect timing |

# Synchronized Sims

`sync_sim_controller` (muscle) and `pd_sync_sim_controller` (PD) step MPPI and a local MuJoCo sim in lockstep, no DDS needed:
```bash
cd muscle_mppi/controllers/build
./sync_sim_controller --cost activation              # task "walk"
./sync_sim_controller walk_rough --cost joint        # any task in controllers/muscle/utils/tasks.yaml
./pd_sync_sim_controller walk --cost joint           # tasks in controllers/pd/utils/tasks_pd.yaml
```

Output goes to `analysis/data/sync_sim/` (or `pd_sync_sim/`): `<name>.csv`, `<name>_qpos.csv` and a rollout `<name>.gif`, named `sync_sim` by default. A re-run with the same name replaces all three.

| Flag | Effect |
|---|---|
| `--cost activation\|joint` | required: the cost MPPI plans with, weighted by the task's `cost_activation` or `cost_joint` block — activation error against the activation gait, or joint angle and velocity error against the joint table plus a torque term (Hill torque for muscle, PD torque for PD). PD's activation cost scores the rollout's state with the muscle parameters of the same-named task in `muscle_yaml` |
| `--name <run>` | name the output files, e.g. `--name rough/test1` → `analysis/data/sync_sim/rough/test1.*` |
| `--no-gif` | skip the GIF (and delete any old GIF of that name) |
| `--save <name>` | also copy the run into `analysis/log/trials/<name>/trial_NNN/` |
| `--dataset <prefix>` | also write the learned policy's training data, one row per CSV row, to `<prefix>_obs.npy` and `<prefix>_plan.npy` |

Flags go in any order. A third positional argument sets a full output path instead of `--name`: `./sync_sim_controller walk <yaml> /tmp/x.csv --cost activation`.

GIFs are rendered by `analysis/render_gif.py`, which needs `mujoco`, `numpy`, `pyyaml` and `Pillow` (headless EGL by default). To use a specific interpreter, or re-render a run by hand (from the repo root):
```bash
export MUSCLE_MPPI_PYTHON=/path/to/python3
MUJOCO_GL=egl python3 analysis/render_gif.py <qpos.csv> <out.gif> <task>
```

# Batch Trials

`run_trials.sh` runs each sim N times sequentially with `--save`, and also keeps each run's console output:
```bash
./run_trials.sh --muscle-cost activation --pd-cost joint     # 100 muscle + 100 PD runs of guinea_fowl, under trials/workshop/
./run_trials.sh --muscle-cost joint --pd-cost joint -n 20 -t walk -N flat
./run_trials.sh --muscle-cost activation --muscle-only      # or --pd-cost activation --pd-only; --tee mirrors output; --gif renders GIFs
```

```
analysis/log/trials/<name>/
  muscle/trial_NNN/{sync_sim.csv, sync_sim_qpos.csv, console.log}
  pd/trial_NNN/{pd_sync_sim.csv, pd_sync_sim_qpos.csv, console.log}
  batch_<timestamp>/{batch.log, summary.csv, failed/}
```

`summary.csv` has one row per run; `reached_goal` is the success column. Trial indices continue across batches, and a lock stops two batches from running at once.

# Plots

Plotting scripts are in `analysis/plot/` and save to `analysis/plot/figures/`:
```bash
cd muscle_mppi/analysis/plot
python3 plot_force_length.py
python3 plot_force_velocity.py
python3 plot_walk_leg.py [csv] [name] [--outdir DIR]   # defaults to the latest sync_sim_controller run
```

# CMA-ES

`muscle_params_opt/` tunes the Hill muscle parameters on the `walk` task with CMA-ES: lce_min, lce_max, pFLmax and FVmax per joint type (hip, thigh, calf; shared by all 4 legs), plus `stiffness`. Each candidate runs `sync_sim_controller` once and is scored by the controller's own logged cost; candidates whose gait is infeasible skip the sim and get a penalty. `config.yaml` holds the run settings (`run:`) and the starting point, step sizes and bounds (`search:`); the walk settings it overrides (goal, command velocity, duration) are in `objective.py`.

Needs a built `controllers/build/sync_sim_controller` and the `muscle` conda env (`environment.yml`), logged in to wandb.
```bash
cd muscle_mppi/muscle_params_opt
python3 cmaes_walk.py --run-name <name> --results-dir results/<name>                     # new run
python3 cmaes_walk.py --resume --results-dir results/<name> --maxiter <total generations>  # continue it
python3 cmaes_walk.py --test                                                             # one sim at the starting point
```

Run settings are set in `config.yaml`'s `run:` section; a flag of the same name overrides it for one run.

| Setting | In `config.yaml` | Flag | Effect |
|---|---|---|---|
| maxiter | 15 | `--maxiter` | generations in total, counting those of a resumed run |
| popsize | 100 | `--popsize` | candidates per generation |
| workers | 8 | `--workers` | sims run in parallel |
| seed | `null` (random) | `--seed` | seed for CMA-ES's sampling |
| sigma | 1.0 | `--sigma` | scale on the per-parameter step sizes (`search.sigma0`) |
| tolx | 0.001 | | pycma stops once every step size is below this |
| tolfun | 0.001 | | pycma stops once recent costs differ by less than this |
| wandb_project | `muscle-mppi-cmaes` | `--wandb-project` | wandb project |
| | | `--run-name` | wandb run name (default: wandb's) |
| | | `--results-dir` | output folder (default `results/`); use one per run, or runs overwrite each other |
| | | `--resume` | continue the run saved in `--results-dir` (same logs and wandb run); popsize, sigma, seed, tolx, tolfun and the search space are the saved run's |

Write small numbers as `0.001` or `1.0e-3`: YAML reads `1e-3` as text, and the config check rejects it.

```
results/<name>/
  best_params.json   best candidate so far: cost, generation, parameters
  cmaes_log/         pycma's per-generation logs (mean, step sizes, costs)
  cmaes_state.pkl    everything --resume needs, saved after every generation
  outcomes.csv       per generation: how many evaluations completed, fell, were infeasible or failed, and how the best one ended
```

A candidate's evaluation succeeds (`completed`) when the robot walks the whole 10 s without a fall; the goal is out of reach within that time by design. wandb logs each generation's costs, `n_fell` and `n_infeasible`, plus its best candidate's force-length and force-velocity curves and a rollout GIF; every outcome count is in `outcomes.csv` and the console. To use a result, copy its parameters into `default_muscle_quad` in `controllers/muscle/utils/tasks.yaml`.
