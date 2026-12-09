"""Plots for the per-update (batched) variants.

Separate from `plot_results.py` because the x axis is a different unit. A
batch run logs one row per UPDATE; `plot_results.py` draws one row per EPISODE.
Putting them on one axis would either compress the batch curve by a factor of
`batch` or stretch the per-episode curves, and in both cases the reader would
be comparing sampling densities dressed up as learning speed.

The figure carries the episode budget on a second x axis so the two units can
be related without pretending they are the same thing.

Reads `results/logs/batch_{seed}_{mode}.csv`, writes:

    results/figures/batch_learning_curves.png
    results/figures/batch_ppo_diagnostics.png   (PPO only: clip fraction)

Usage:
    python experiments/plot_batch.py
    python experiments/plot_batch.py --modes ppo a2c-gae
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logs import LOG_DIR  # noqa: E402
from src.variants import COLOURS, LABELS, VARIANTS  # noqa: E402

BATCH_MODES = ("vanilla-doc-b8", "a2c-gae", "ppo")

#: Where the logs come from. Module-level because `load()` is called from the
#: plot functions, which do not take a directory; `--logdir` sets it once. A
#: sweep writes to results/sweep/<block>/v<vehicles>/, and copying those back
#: into results/logs to be able to plot them would defeat the point of keeping
#: the two difficulties apart.
LOG_DIR_TO_READ = LOG_DIR


def load(seed: int, mode: str) -> dict[str, np.ndarray]:
    path = LOG_DIR_TO_READ / f"batch_{seed}_{mode}.csv"
    if not path.exists():
        return {}
    cols: dict[str, list[float]] = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for key in ("update", "mean_return", "mean_steps", "grad_norm",
                        "critic_loss", "clip_frac"):
                raw = row.get(key, "")
                if raw not in ("", None):
                    try:
                        cols.setdefault(key, []).append(float(raw))
                    except ValueError:
                        pass
    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def stack(seeds, mode, column):
    runs = [load(s, mode) for s in seeds]
    runs = [r for r in runs if r and column in r and r[column].size]
    if not runs:
        return None, None
    n = min(len(r[column]) for r in runs)
    if n == 0:
        return None, None
    return np.arange(n), np.vstack([r[column][:n] for r in runs])


def smooth(x: np.ndarray, window: int = 3) -> np.ndarray:
    if len(x) < window or window <= 1:
        return x
    pad = window // 2
    padded = np.pad(x, pad, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[:len(x)]


def batch_size_of(mode: str) -> int:
    """Recover the batch size a run used, from its own CSV.

    Not stored in the CSV on purpose: it is fixed per variant by
    `src/variants.py:min_batch` and repeating it in every row would invite the
    two to disagree. Reading it from the spec keeps one source of truth.
    """
    return VARIANTS[mode].min_batch


def plot_learning(seeds, modes, outdir: Path):
    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=150)
    plotted = False

    for mode in modes:
        x, mat = stack(seeds, mode, "mean_return")
        if x is None:
            continue
        mean = mat.mean(axis=0)
        std = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
        for row in mat:
            ax.plot(x, row, color=COLOURS[mode], alpha=0.13, linewidth=0.9)
        ax.plot(x, smooth(mean), color=COLOURS[mode], linewidth=2.2,
                label=f"{LABELS[mode]} (n={mat.shape[0]})")
        ax.fill_between(x, smooth(mean - std), smooth(mean + std),
                        color=COLOURS[mode], alpha=0.18, linewidth=0)
        plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.set_xlabel("Update  (one gradient step per update)")
    ax.set_ylabel("Mean episode return in the batch")

    # Second x axis in episodes, so the reader can relate this to the
    # per-episode figures without assuming the two axes are interchangeable.
    b = batch_size_of(modes[0])
    sec = ax.secondary_xaxis("top", functions=(lambda u: u * b, lambda e: e / b))
    sec.set_xlabel(f"Episode (batch = {b}; every variant here uses the same)",
                   fontsize=9)

    ax.set_title("Batched variants on highway-v0 — mean return per update\n"
                 f"seeds = {seeds}, band = ±1 std across seeds, "
                 "line = centred 3-update mean")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = outdir / "batch_learning_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ppo_diagnostics(seeds, outdir: Path):
    """Clip fraction per update: proof that PPO's clipping is doing something.

    A monitor that is always 0 is the signature of the classic self-written-PPO
    bug — the ratio never leaves 1 and the algorithm is REINFORCE in disguise.
    This panel makes that visible instead of leaving it to be discovered later.
    """
    if not any(LOG_DIR_TO_READ.glob("batch_*_ppo.csv")):
        return None

    fig, ax = plt.subplots(figsize=(9.2, 4.2), dpi=150)
    x, mat = stack(seeds, "ppo", "clip_frac")
    if x is None:
        plt.close(fig)
        return None

    mean = mat.mean(axis=0)
    ax.plot(x, smooth(mean), color=COLOURS["ppo"], linewidth=2.0,
            label=f"mean over {mat.shape[0]} seed(s)")
    for row in mat:
        ax.plot(x, row, color=COLOURS["ppo"], alpha=0.18, linewidth=0.9)

    frac_zero = float((mean == 0).mean())
    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Update")
    ax.set_ylabel("Fraction of samples clipped")
    ax.set_title("PPO clip fraction per update\n"
                 f"{frac_zero * 100:.0f}% of updates clipped nothing — "
                 "clipping engages only after the policy has moved")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = outdir / "batch_ppo_diagnostics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def rel(p: Path) -> str:
    """Path for printing; see the note in plot_results.rel."""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def main() -> int:
    global LOG_DIR_TO_READ
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--logdir", default=str(LOG_DIR),
                    help="where the batch logs are; a sweep writes them under "
                         "results/sweep/<block>/v<vehicles>/")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--modes", nargs="+", default=None, choices=BATCH_MODES)
    args = ap.parse_args()

    LOG_DIR_TO_READ = Path(args.logdir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    modes = args.modes or [m for m in BATCH_MODES
                           if any(LOG_DIR_TO_READ.glob(f"batch_*_{m}.csv"))]
    if not modes:
        print(f"no batch logs in {rel(LOG_DIR_TO_READ)} — run "
              f"experiments/train_batch.py or point --logdir at a sweep block")
        return 1

    if args.seeds:
        seeds = args.seeds
    else:
        seeds = sorted({int(p.stem.split("_")[1])
                        for p in LOG_DIR_TO_READ.glob("batch_*.csv")
                        if p.stem.split("_")[1].isdigit()})

    print(f"seeds    : {seeds}")
    print(f"variants : {modes}")

    made = []
    out = plot_learning(seeds, modes, outdir)
    if out is None:
        print("  skip batch_learning_curves.png — no data")
    else:
        made.append(out)
        print(f"  wrote {rel(out)}  "
              f"({out.stat().st_size / 1024:.0f} KB)")

    out = plot_ppo_diagnostics(seeds, outdir)
    if out is None:
        print("  skip batch_ppo_diagnostics.png — no PPO log")
    else:
        made.append(out)
        print(f"  wrote {rel(out)}  "
              f"({out.stat().st_size / 1024:.0f} KB)")

    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())