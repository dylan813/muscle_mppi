#!/usr/bin/env bash
#
# Launch the real-time controller and the unitree_mujoco simulator, each pinned
# to its own CPUs on whatever machine this runs on. The split is runtime
# configuration, not part of the controller: CPUs reach it only through
# taskset and its MPPI thread count only through OMP_NUM_THREADS, so the same
# binary runs unchanged elsewhere, including on the robot.
#
# Usage (from anywhere; options go before the subcommand):
#   ./launch_sim.sh plan                          # detected cores and the split
#   ./launch_sim.sh sim [task] [yaml] [-- simulator args]   # unitree_mujoco on the task's scene
#   ./launch_sim.sh controller [controller args]  # controller on the remaining CPUs
#   ./launch_sim.sh sweep THREADS... [-- controller args]
#
# The simulator loads the task's own scene file (its model_path in the task
# YAML, default task walk in the --variant's task file): the file
# the controller's MPPI model is built from, so the simulated robot and terrain
# are the ones MPPI plans with.
#
# Options:
#   --variant NAME    muscle (default) or pd: which controller runs, and the task
#                     file and output folder that go with it
#   --sim-cores N     physical cores reserved for the simulator (default 1, the
#                     highest-numbered; 0 leaves every CPU to the controller)
#   --sim-cpus LIST   simulator CPUs, e.g. 7,15 (overrides --sim-cores)
#   --ctrl-cpus LIST  controller CPUs (default: every allowed CPU the simulator doesn't get)
#   --threads N       MPPI threads, as OMP_NUM_THREADS (default OpenMP's: one per
#                     controller CPU). A task whose YAML sets num_threads above 0
#                     overrides it; the script warns.
#   --no-pin          no taskset for either program
#   --duration S      sweep: seconds per controller run, including model loading
#                     and the 4 s stand-up (default 20)
#
# Physical cores come from lscpu; logical CPUs of one core (SMT siblings) are
# always kept together, and only CPUs this shell may use count. The controller
# also gets OMP_WAIT_POLICY=passive (idle OpenMP threads sleep instead of
# spinning against the simulator) and both get the README's CYCLONEDDS_URI,
# each unless already set.
#
# sweep runs the controller once per thread count on the same CPUs, restarting
# the simulator each time so every run starts from its initial state. It
# presses Enter, sends Ctrl-C after --duration, turns on --tick-log, and names
# runs <prefix>_t<threads> (prefix from --name among the controller args,
# default "sweep"), with the console in <run>_console.log next to the CSV. The
# simulator needs a display: export DISPLAY (and XAUTHORITY) first.
#
# Examples:
#   ./launch_sim.sh plan
#   ./launch_sim.sh sim walk                              # terminal 1
#   ./launch_sim.sh --threads 11 controller lo walk --cost activation       # terminal 2
#   ./launch_sim.sh --variant pd controller lo walk --cost joint
#   ./launch_sim.sh sweep 7 9 11 13 -- --cost activation
#   ./launch_sim.sh --sim-cores 0 controller eth0 walk --cost activation    # on the robot: no simulator

set -uo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SIMULATOR="$REPO_ROOT/unitree_mujoco/simulate/build/unitree_mujoco"
DDS_URI='<CycloneDDS><Domain><SharedMemory><Enable>false</Enable></SharedMemory></Domain></CycloneDDS>'

VARIANT="muscle"
SIM_CORES=1
SIM_CPUS=""
CTRL_CPUS=""
THREADS=""
PIN=1
DURATION=20

usage() {
    sed -n '2,/^$/s/^# \?//p' "${BASH_SOURCE[0]}"
    exit "${1:-0}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --variant)   VARIANT="$2"; shift 2 ;;
        --sim-cores) SIM_CORES="$2"; shift 2 ;;
        --sim-cpus)  SIM_CPUS="$2"; shift 2 ;;
        --ctrl-cpus) CTRL_CPUS="$2"; shift 2 ;;
        --threads)   THREADS="$2"; shift 2 ;;
        --no-pin)    PIN=0; shift ;;
        --duration)  DURATION="$2"; shift 2 ;;
        -h|--help)   usage 0 ;;
        --*)         echo "Unknown option: $1" >&2; usage 1 ;;
        *)           break ;;
    esac
done
[[ $# -gt 0 ]] || usage 1
COMMAND="$1"; shift

case "$VARIANT" in
    muscle)
        CONTROLLER="$REPO_ROOT/controllers/build/controller"
        TASKS_YAML="$REPO_ROOT/controllers/muscle/utils/tasks.yaml"
        RUN_DIR="$REPO_ROOT/analysis/data/online_sim" ;;
    pd)
        CONTROLLER="$REPO_ROOT/controllers/build/pd_controller"
        TASKS_YAML="$REPO_ROOT/controllers/pd/utils/tasks_pd.yaml"
        RUN_DIR="$REPO_ROOT/analysis/data/pd_online_sim" ;;
    *)
        echo "--variant is muscle or pd, not '$VARIANT'." >&2
        exit 1 ;;
esac

# ── CPU topology ─────────────────────────────────────────────────────────────

# "0-6,8-14" -> "0 1 2 3 4 5 6 8 9 10 11 12 13 14"
expand_cpus() {
    local part out=()
    IFS=',' read -ra parts <<< "$1"
    for part in "${parts[@]}"; do
        if [[ "$part" == *-* ]]; then
            for ((c = ${part%-*}; c <= ${part#*-}; c++)); do out+=("$c"); done
        elif [[ -n "$part" ]]; then
            out+=("$part")
        fi
    done
    echo "${out[*]}"
}

# "7 15" -> "7,15"
join_cpus() { local IFS=','; echo "$*"; }

ALLOWED=" $(expand_cpus "$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)") "

# Allowed logical CPUs per physical core, keyed socket:core and sorted.
declare -A CORE_CPUS
while IFS=, read -r cpu core socket; do
    [[ "$cpu" == \#* || "$ALLOWED" != *" $cpu "* ]] && continue
    key="$(printf '%04d:%06d' "$socket" "$core")"
    CORE_CPUS[$key]+="$cpu "
done < <(lscpu -p=CPU,CORE,SOCKET)
mapfile -t CORES < <(printf '%s\n' "${!CORE_CPUS[@]}" | sort)
N_CORES=${#CORES[@]}
N_CPUS=$(wc -w <<< "$ALLOWED")

if [[ -z "$SIM_CPUS" ]]; then
    if (( SIM_CORES < 0 || SIM_CORES >= N_CORES )); then
        echo "--sim-cores $SIM_CORES: must leave the controller at least one of the $N_CORES physical cores." >&2
        exit 1
    fi
    sim=()
    for ((i = N_CORES - SIM_CORES; i < N_CORES; i++)); do sim+=(${CORE_CPUS[${CORES[$i]}]}); done
    SIM_CPUS="$(join_cpus "${sim[@]}")"
fi
if [[ -z "$CTRL_CPUS" ]]; then
    ctrl=()
    for cpu in $ALLOWED; do
        [[ ",$SIM_CPUS," == *",$cpu,"* ]] || ctrl+=("$cpu")
    done
    CTRL_CPUS="$(join_cpus "${ctrl[@]}")"
fi
CTRL_EXPANDED=" $(expand_cpus "$CTRL_CPUS") "
N_CTRL=$(wc -w <<< "$CTRL_EXPANDED")
for cpu in $(expand_cpus "$SIM_CPUS"); do
    [[ "$CTRL_EXPANDED" == *" $cpu "* ]] && echo "Warning: CPU $cpu is in both the simulator's and the controller's set." >&2
done

# ── commands ─────────────────────────────────────────────────────────────────

# TASK_NAME, TASK_YAML <- the task and YAML in controller args ([interface]
# [task] [yaml] plus flags), defaulting as the controller does.
controller_task() {
    local pos=() skip=0 arg
    for arg in "$@"; do
        if (( skip )); then skip=0; continue; fi
        case "$arg" in
            --name|--cost) skip=1 ;;
            --*)    ;;
            *)      pos+=("$arg") ;;
        esac
    done
    TASK_NAME="${pos[1]:-walk}"
    TASK_YAML="${pos[2]:-$TASKS_YAML}"
}

# The YAML's num_threads for the task in these controller args (empty if it can't be read).
task_threads() {
    controller_task "$@"
    python3 - "$TASK_NAME" "$TASK_YAML" 2>/dev/null <<'EOF'
import sys, yaml
print(yaml.safe_load(open(sys.argv[2])).get(sys.argv[1], {}).get("num_threads", 0))
EOF
}

# Absolute path of task $1's scene in YAML $2: its model_path, a relative one
# resolved against the repo root as the controller resolves it
# (repo_path(), controllers/common/task_config.h). Exits if there is none.
task_scene() {
    python3 - "$1" "$2" "$REPO_ROOT" <<'EOF' || exit 1
import os, sys, yaml
task, path, root = sys.argv[1:]
cfg = (yaml.safe_load(open(path)) or {}).get(task)
if not isinstance(cfg, dict) or "model_path" not in cfg:
    sys.exit(f"Task {task!r} in {path} has no model_path.")
scene = cfg["model_path"] if os.path.isabs(cfg["model_path"]) else os.path.join(root, cfg["model_path"])
if not os.path.isfile(scene):
    sys.exit(f"Task {task!r}'s scene {scene} does not exist.")
print(scene)
EOF
}

# What sets the MPPI thread count for these controller args, for the console.
describe_threads() {
    local threads="$1"; shift
    local yaml_threads; yaml_threads="$(task_threads "$@")"
    if [[ -n "$yaml_threads" && "$yaml_threads" != "0" ]]; then
        [[ -n "$threads" ]] && echo "Warning: the task's num_threads ($yaml_threads) overrides --threads $threads." >&2
        echo "$yaml_threads (task YAML)"
    elif [[ -n "$threads" ]]; then
        echo "$threads (OMP_NUM_THREADS)"
    elif (( PIN )); then
        echo "$N_CTRL (OpenMP default: one per controller CPU)"
    else
        echo "$N_CPUS (OpenMP default: one per CPU)"
    fi
}

# CMD <- the controller command line, for MPPI thread count $1 and args $2...
controller_cmd() {
    local threads="$1"; shift
    CMD=(env "OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-passive}" "CYCLONEDDS_URI=${CYCLONEDDS_URI:-$DDS_URI}")
    [[ -n "$threads" ]] && CMD+=("OMP_NUM_THREADS=$threads")
    (( PIN )) && CMD+=(taskset -c "$CTRL_CPUS")
    CMD+=("$CONTROLLER" "$@")
}

# CMD <- the simulator command line for args $@.
simulator_cmd() {
    if (( PIN )) && [[ -z "$SIM_CPUS" ]]; then
        echo "No CPUs are reserved for the simulator (--sim-cores 0); give --sim-cpus or --no-pin." >&2
        exit 1
    fi
    CMD=(env "CYCLONEDDS_URI=${CYCLONEDDS_URI:-$DDS_URI}")
    (( PIN )) && CMD+=(taskset -c "$SIM_CPUS")
    CMD+=("$SIMULATOR" "$@")
}

print_plan() {
    echo "Machine: $N_CORES physical cores, $N_CPUS logical CPUs allowed"
    for key in "${CORES[@]}"; do
        echo "  socket $((10#${key%:*})) core $((10#${key#*:})): CPUs $(join_cpus ${CORE_CPUS[$key]})"
    done
    if (( PIN )); then
        echo "Simulator CPUs:  ${SIM_CPUS:-none}"
        echo "Controller CPUs: $CTRL_CPUS ($N_CTRL)"
    else
        echo "No pinning (--no-pin)."
    fi
}

# ── subcommands ──────────────────────────────────────────────────────────────

case "$COMMAND" in
    plan)
        print_plan
        echo "MPPI threads:    $(describe_threads "$THREADS" "$@")"
        ;;

    sim)
        task_args=()
        while [[ $# -gt 0 && "$1" != "--" ]]; do task_args+=("$1"); shift; done
        [[ "${1:-}" == "--" ]] && shift
        (( ${#task_args[@]} <= 2 )) || { echo "sim takes [task] [yaml], then -- and simulator args." >&2; exit 1; }
        scene="$(task_scene "${task_args[0]:-walk}" "${task_args[1]:-$TASKS_YAML}")" || exit 1
        simulator_cmd -r go2 -s "$scene" "$@"
        echo "Simulator CPUs: ${SIM_CPUS:-unpinned}  |  scene: $scene"
        exec "${CMD[@]}"
        ;;

    controller)
        echo "Controller CPUs: $( (( PIN )) && echo "$CTRL_CPUS" || echo unpinned)  |  MPPI threads: $(describe_threads "$THREADS" "$@")"
        controller_cmd "$THREADS" "$@"
        exec "${CMD[@]}"
        ;;

    sweep)
        counts=()
        while [[ $# -gt 0 && "$1" != "--" ]]; do counts+=("$1"); shift; done
        [[ "${1:-}" == "--" ]] && shift
        (( ${#counts[@]} )) || { echo "sweep needs at least one thread count." >&2; exit 1; }
        [[ -n "${DISPLAY:-}" ]] || { echo "sweep starts the simulator, which needs a display: export DISPLAY first." >&2; exit 1; }

        # Controller args without --name; its value becomes the run-name prefix.
        prefix="sweep"
        args=()
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --name)   prefix="$2"; shift 2 ;;
                --name=*) prefix="${1#--name=}"; shift ;;
                *)        args+=("$1"); shift ;;
            esac
        done

        controller_task "${args[@]}"
        scene="$(task_scene "$TASK_NAME" "$TASK_YAML")" || exit 1

        # Ctrl-C stops the run in progress (the controller exits cleanly) and the
        # sweep; the simulator is never left running.
        abort=0
        sim_pid=""
        trap 'abort=1' INT
        trap '[[ -n "$sim_pid" ]] && kill -9 "$sim_pid" 2>/dev/null' EXIT

        print_plan
        echo "Scene: $scene"
        for t in "${counts[@]}"; do
            (( abort )) && break
            name="${prefix}_t$t"
            console="$RUN_DIR/${name}_console.log"
            mkdir -p "$(dirname "$console")"
            echo
            echo "── $name: $(describe_threads "$t" "${args[@]}") MPPI threads, ${DURATION} s ──"

            sim_log="$(mktemp)"
            simulator_cmd -r go2 -s "$scene"
            "${CMD[@]}" > "$sim_log" 2>&1 &
            sim_pid=$!
            for ((i = 0; i < 200; i++)); do
                grep -q 'Mujoco data is prepared' "$sim_log" && break
                kill -0 "$sim_pid" 2>/dev/null || break
                sleep 0.1
            done
            if ! grep -q 'Mujoco data is prepared' "$sim_log"; then
                echo "The simulator did not start; its output:" >&2
                cat "$sim_log" >&2
                kill "$sim_pid" 2>/dev/null
                rm -f "$sim_log"
                exit 1
            fi
            sleep 1   # its message thread starts after that line

            controller_cmd "$t" "${args[@]}" --name "$name" --tick-log
            printf '\n' | timeout -s INT "$DURATION" "${CMD[@]}" 2>&1 | tee "$console"

            kill "$sim_pid" 2>/dev/null
            for ((i = 0; i < 50; i++)); do kill -0 "$sim_pid" 2>/dev/null || break; sleep 0.1; done
            kill -9 "$sim_pid" 2>/dev/null
            wait "$sim_pid" 2>/dev/null
            sim_pid=""
            rm -f "$sim_log"
        done
        (( abort )) && echo "Sweep stopped by Ctrl-C."
        ;;

    *)
        echo "Unknown subcommand: $COMMAND" >&2
        usage 1
        ;;
esac
