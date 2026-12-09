"""One learning.runtime run: how much of each update's plan came from the
policy's samples vs MPPI's.

The plan is the weighted average of all samples, so it splits exactly into
p × (policy samples' average) + (1 − p) × (MPPI samples' average), with p the
CSV's policy_weight.

    python analysis/plot/plot_policy_contribution.py analysis/log/learning/walk_gen27/runtime/walk.csv

Reads <name>.csv, <name>.yaml and the rollout <name>.gif (learning/runtime.py writes
all three). Writes next to them <name>_contribution.png (the plot) and
<name>_contribution.gif (the plot, with a red dot on the time axis, beside the rollout).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageSequence

MPPI_COLOR, POLICY_COLOR = "#3b6ea8", "#e0853a"
DOT_COLOR, DOT_RADIUS    = (214, 39, 40), 7   # RGB, px
DOT_INDEX                = 255                # GIF palette entry kept for the dot, so quantizing can't merge it into orange

# analysis/render_gif.py's frame rate: its frame i shows CSV row i * skip, skip = 1 / (dt * FPS)
FPS = 25


def samples(count: int) -> str:
    return "sample" if count == 1 else "samples"


def draw(d: pd.DataFrame, node: dict) -> tuple[plt.Figure, plt.Axes]:
    p, policy = d.policy_weight, node["policy"]
    n, k = node["n_samples"], policy["num_samples"]
    fig, ax = plt.subplots(figsize=(10, 4), dpi=120)   # 480 px tall, as the rollout GIF
    ax.fill_between(d.t, 0, 1 - p, color=MPPI_COLOR, lw=0, label=f"MPPI {samples(n)}")
    ax.fill_between(d.t, 1 - p, 1, color=POLICY_COLOR, lw=0, label=f"policy {samples(k)}")
    ax.set_xlim(d.t.iloc[0], d.t.iloc[-1])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("share of the plan")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, fontsize=9, frameon=False, borderaxespad=0)
    ax.set_title(f"{n} MPPI + {k} policy {samples(k)}, warm start {policy['warm_start']}", fontsize=10, loc="left")
    fig.tight_layout()
    return fig, ax


def write_gif(fig: plt.Figure, ax: plt.Axes, d: pd.DataFrame, dt: float, rollout_path: Path, out: Path) -> None:
    rollout = Image.open(rollout_path)
    skip = max(1, round(1 / (dt * FPS)))
    if rollout.n_frames != -(-len(d) // skip):
        raise SystemExit(f"{rollout_path}: {rollout.n_frames} frames, expected one per {skip} of the CSV's {len(d)} rows")

    fig.canvas.draw()
    plot = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])

    frames = []
    for i, frame in enumerate(ImageSequence.Iterator(rollout)):
        x, y = ax.transData.transform((d.t.iloc[i * skip], 0))
        y = plot.height - y   # display coordinates count up from the bottom, pixels down from the top

        combined = Image.new("RGB", (plot.width + frame.width, max(plot.height, frame.height)), "white")
        combined.paste(plot, (0, 0))
        combined.paste(frame.convert("RGB"), (plot.width, 0))

        combined = combined.quantize(colors=DOT_INDEX)   # entries 0..DOT_INDEX-1
        palette = combined.getpalette()
        palette += [0] * (3 * (DOT_INDEX + 1) - len(palette))
        palette[3 * DOT_INDEX:3 * DOT_INDEX + 3] = DOT_COLOR
        combined.putpalette(palette)
        ImageDraw.Draw(combined).ellipse((x - DOT_RADIUS, y - DOT_RADIUS, x + DOT_RADIUS, y + DOT_RADIUS),
                                         fill=DOT_INDEX)
        frames.append(combined)

    frames[0].save(out, save_all=True, append_images=frames[1:], duration=1000 // FPS, loop=0)


def main(csv: Path) -> None:
    (_, node), = yaml.safe_load(csv.with_suffix(".yaml").read_text()).items()
    d = pd.read_csv(csv, usecols=["t", "policy_weight"])
    fig, ax = draw(d, node)

    png = csv.with_name(f"{csv.stem}_contribution.png")
    fig.savefig(png, dpi=130, bbox_inches="tight")
    print(f"wrote {png}")

    gif = csv.with_name(f"{csv.stem}_contribution.gif")
    write_gif(fig, ax, d, node["dt"], csv.with_suffix(".gif"), gif)
    print(f"wrote {gif}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
