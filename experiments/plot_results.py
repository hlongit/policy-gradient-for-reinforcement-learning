"""Plots from the CSV experiment logs (tasks 44, 45, 46).

Produces three figures in `results/figures/`:

    learning_curves.png        task 45 — mean return vs episode, ± std across seeds
    variance_comparison.png    task 46 — spread of the returns per variant
    gradient_norms.png         task 41 — |grad| per episode, per variant

The two required plots (45, 46) and the one the gradient-norm logging
supports (41) all read from `results/logs/reinforce_{seed}_{mode}.csv`, so no
re-training is needed to regenerate them.

Usage
-----
    python experiments/plot_results.py
    python experiments/plot_results.py --outdir results/figures

Design notes
------------
* Curves are smoothed with a centred moving average for readability, and the
  per-episode values are drawn faintly underneath so the smoothing is visible
  rather than implied. With 30 episodes and 3 seeds the raw mean is very
  noisy; showing only the smooth line would overstate how clean the result is.
* The std band is the sample standard deviation **across seeds** at each
  episode index, which is what task 45 asks for. It is not the std across
  episodes within one run — those answer different questions.
* Episode counts differ between runs only if a run was cut short, so the
  curves are truncated to the shortest log before averaging.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # headless: no display needed
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "logs"

sys.path.insert(0, str(ROOT))
from src.variants import COLOURS, LABELS, TRAIN_MODES  # noqa: E402

MODES = TRAIN_MODES

# Which variants the figures actually draw. Set from --modes on the command
# line; defaults to every variant that has logs. Narrowing it matters when only
# some variants have a full 300-episode run: plotting a 30-episode log next to
# a 300-episode one draws a comparison that does not exist.
MODES_TO_PLOT = MODES


# --------------------------------------------------------------------- io
# Log reading lives in src/logs.py: two formats exist now (one row per episode
# from train_reinforce.py, one row per update from train_batch.py) and every
# reader has to be explicit about which unit its x axis is in.
from src.logs import discover_seeds, load_run, stack_runs  # noqa: E402

#: Where the logs come from. Module-level because `stack_runs` and
#: `discover_seeds` both take it as a parameter while the plot functions do not;
#: `--logdir` sets it once here. A sweep writes to results/sweep/<block>/..., so
#: without this the runner would have to copy its logs back into results/logs.
LOG_DIR_TO_READ = LOG_DIR


def seeds_for(unit: str) -> list[int]:
    """Seeds that have a log of the requested unit for any plotted variant."""
    out = set()
    for mode in MODES_TO_PLOT:
        for s in discover_seeds([mode], LOG_DIR_TO_READ):
            if load_run(s, mode, LOG_DIR_TO_READ).unit == unit:
                out.add(s)
    return sorted(out)


def smooth(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Centred moving average, edge-padded so the ends are not short."""
    if len(x) < window or window <= 1:
        return x
    pad = window // 2
    padded = np.pad(x, pad, mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")[: len(x)]


# ------------------------------------------------------------------ plots
def plot_learning_curves(seeds: list[int], outdir: Path) -> Path | None:
    """Task 45: mean return vs episode with a shaded ± std band across seeds."""
    fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=150)

    plotted = False
    for mode in MODES_TO_PLOT:
        eps, mat = stack_runs(seeds, mode, "ret", unit="episode",
                              log_dir=LOG_DIR_TO_READ)
        if eps is None:
            continue
        mean = mat.mean(axis=0)
        std = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)

        # raw per-seed traces, faint — so the reader can see the noise that
        # the smoothing removes rather than having to trust it
        for row in mat:
            ax.plot(eps, row, color=COLOURS[mode], alpha=0.13, linewidth=0.9)

        ax.plot(eps, smooth(mean), color=COLOURS[mode], linewidth=2.2,
                label=f"{LABELS[mode]} (n={mat.shape[0]})")
        ax.fill_between(eps, smooth(mean - std), smooth(mean + std),
                        color=COLOURS[mode], alpha=0.18, linewidth=0)
        plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode return (undiscounted)")
    ax.set_title("REINFORCE on highway-v0 — mean return across seeds\n"
                 f"seeds = {seeds}, shaded band = ±1 std across seeds, "
                 "line = centred 5-episode mean")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = outdir / "learning_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_variance_comparison(seeds: list[int], outdir: Path) -> Path | None:
    """The spread of RETURNS across and within runs.

    This is NOT the variance of the gradient estimator. An earlier version
    wrote this to `variance_comparison.png`, the same filename that
    `measure_variance.py` uses for the gradient measurement, so whichever
    script ran last silently replaced the other's figure. They answer
    different questions and now have different filenames.

    Two panels, because 'variance of the return' can mean two different
    things and conflating them is what makes this plot misleading:

    left   the spread ACROSS SEEDS at each episode (run-to-run variance —
           how much the result depends on the lucky initialisation)
    right  the per-episode spread WITHIN a run, averaged (step-to-step
           variance — how noisy a single training run looks)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=150)

    any_data = False
    across_means: dict[str, float] = {}
    within_means: dict[str, float] = {}

    for mode in MODES_TO_PLOT:
        eps, mat = stack_runs(seeds, mode, "ret", unit="episode",
                              log_dir=LOG_DIR_TO_READ)
        if eps is None:
            continue
        any_data = True

        if mat.shape[0] > 1:
            across = mat.std(axis=0, ddof=1)
            ax1.plot(eps, smooth(across), color=COLOURS[mode], linewidth=2.0,
                     label=LABELS[mode])
            across_means[mode] = float(across.mean())

        within = mat.std(axis=1, ddof=1)
        ax2.plot(eps, smooth(mat.mean(axis=0)), color=COLOURS[mode],
                 linewidth=2.0, label=LABELS[mode])
        ax2.fill_between(eps,
                         smooth(mat.mean(axis=0) - within.mean()),
                         smooth(mat.mean(axis=0) + within.mean()),
                         color=COLOURS[mode], alpha=0.15, linewidth=0)
        within_means[mode] = float(within.mean())

    if not any_data:
        plt.close(fig)
        return None

    ax1.set_title("Spread ACROSS seeds (run-to-run variance)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("std of return across seeds")
    ax1.legend(frameon=False, fontsize=9)

    ax2.set_title("Spread WITHIN a run (mean ± 1 std over episodes)")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Episode return")

    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.25, linestyle=":")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Spread of the episode return, three variants", fontsize=11)
    fig.tight_layout()

    out = outdir / "return_spread.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    # numbers in the console too — a reader should not have to read a chart
    # to get the one comparison the task asks for
    print("\n  mean std across seeds   (lower = more reproducible):")
    for mode, v in across_means.items():
        print(f"    {mode:<10} {v:6.3f}")
    print("\n  mean std within a run   (lower = smoother single run):")
    for mode, v in within_means.items():
        print(f"    {mode:<10} {v:6.3f}")
    return out


def plot_gradient_norms(seeds: list[int], outdir: Path) -> Path | None:
    """Task 41: the gradient norm that the CSV logging added."""
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=150)

    plotted = False
    for mode in MODES_TO_PLOT:
        eps, mat = stack_runs(seeds, mode, "grad_norm", unit="episode",
                          log_dir=LOG_DIR_TO_READ)
        if eps is None:
            continue
        mean = mat.mean(axis=0)
        std = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mean)
        ax.plot(eps, smooth(mean), color=COLOURS[mode], linewidth=2.0,
                label=LABELS[mode])
        ax.fill_between(eps, smooth(mean - std), smooth(mean + std),
                        color=COLOURS[mode], alpha=0.15, linewidth=0)
        plotted = True

    if not plotted:
        plt.close(fig)
        return None

    ax.set_xlabel("Episode")
    ax.set_ylabel("‖∇_θ L‖₂  (before the optimiser step)")
    ax.set_title("Policy-gradient magnitude per episode")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    out = outdir / "gradient_norms.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def rel(p: Path) -> str:
    """Path for printing. `relative_to` raises when --outdir is outside the
    repo, which a sweep does routinely; that must not kill the plot after the
    figure was already saved."""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def main() -> int:
    global MODES_TO_PLOT, LOG_DIR_TO_READ
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "results" / "figures"))
    ap.add_argument("--logdir", default=str(LOG_DIR),
                    help="where the run logs are; a sweep writes them under "
                         "results/sweep/<block>/v<vehicles>/")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--modes", nargs="+", default=None, choices=MODES,
                    help="variants to draw; defaults to those with logs")
    args = ap.parse_args()

    LOG_DIR_TO_READ = Path(args.logdir)

    if args.modes:
        MODES_TO_PLOT = tuple(args.modes)
    else:
        # Default to the variants that actually have logs. `--modes` with a
        # variant that was never trained would otherwise draw nothing and
        # leave the reader wondering whether the run failed or was skipped.
        MODES_TO_PLOT = tuple(
            m for m in MODES
            if any(LOG_DIR_TO_READ.glob(f"reinforce_*_{m}.csv"))
            or any(LOG_DIR_TO_READ.glob(f"batch_*_{m}.csv"))
        ) or MODES

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    seeds = args.seeds or discover_seeds(MODES_TO_PLOT, LOG_DIR_TO_READ)
    if not seeds:
        print(f"no CSVs in {LOG_DIR_TO_READ} — run experiments/run_batch.py "
              f"or point --logdir at a sweep block")
        return 1

    # These three figures are per-EPISODE. Batch variants are logged per update
    # and are plotted by experiments/plot_batch.py, which puts them on their
    # own axis with their own units.
    episode_modes = tuple(
        m for m in MODES_TO_PLOT
        if load_run(seeds[0], m, LOG_DIR_TO_READ).unit == "episode"
    )
    skipped = [m for m in MODES_TO_PLOT if m not in episode_modes]
    if skipped:
        print(f"skipping per-update variants here: {skipped} "
              f"(use experiments/plot_batch.py)")
    if not episode_modes:
        return 1

    print(f"seeds found: {seeds}")
    print(f"logs       : {rel(LOG_DIR_TO_READ)}")
    print(f"variants   : {episode_modes}")

    # Narrow to the per-episode variants before the plot functions run, so a
    # batch variant cannot reach stack_runs and be silently dropped there.
    MODES_TO_PLOT = episode_modes

    made = []

    for fn, title in ((plot_learning_curves, "learning_curves.png"),
                      (plot_variance_comparison, "return_spread.png"),
                      (plot_gradient_norms, "gradient_norms.png")):
        out = fn(seeds, outdir)
        if out is None:
            print(f"  skip {title} — no data")
        else:
            made.append(out)
            print(f"  wrote {rel(out)}  "
                  f"({out.stat().st_size/1024:.0f} KB)")

    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())
