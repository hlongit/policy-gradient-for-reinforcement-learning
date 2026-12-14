"""Figures for the 50-vehicle, 8-seed sweep.

Reads only the per-run CSVs under results/sweep and writes PNGs into
docs/figures/. No host paths and no absolute locations are embedded in the
output, so the figures are safe to commit to a public repo.

Three figures, each answering one question:

  sweep_v50_ranking.png    the eight variants, mean of the last 50 episodes,
                           with the spread over 8 seeds. Answers "which wins".
  sweep_difficulty.png     the four t2 variants at 30 / 40 / 50 vehicles.
                           Answers "does the ranking survive difficulty".
  sweep_variance.png       gradient-estimator variance at 50 vehicles, raw and
                           scale-normalised. Answers "is the winner less noisy".

Usage:
    python experiments/plot_sweep.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "results" / "sweep"
FIGDIR = ROOT / "docs" / "figures"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Stable colours/order so every figure reads the same way.
ORDER = ["vanilla", "vanilla-doc-b8", "vanilla-doc", "a2c-gae",
         "rtg", "ppo", "baseline", "rtg-tbaseline"]
COLOR = {
    "vanilla": "#9aa0a6",
    "vanilla-doc-b8": "#c58a8a",
    "vanilla-doc": "#7f9fc4",
    "a2c-gae": "#8bbf8b",
    "rtg": "#d4a45c",
    "ppo": "#a884c4",
    "baseline": "#4a6fa5",
    "rtg-tbaseline": "#2f4f7f",
}


def tail_mean(csv_path: Path, tail: int = 50) -> float | None:
    """Mean of the return column over the last `tail` EPISODES.

    The two trainer families log different units: the reinforce-class CSVs have
    one row per episode (304 rows), the batch-class CSVs have one row per update
    averaging 8 episodes (38 rows). Slicing `rows[-tail:]` therefore means "the
    last 50 episodes" for one family and "ALL 304 episodes" for the other, which
    silently inflated the batch variants' numbers in an earlier version of this
    file. So the slice is done on the logged `episodes` column, not on row count.
    """
    try:
        with csv_path.open(encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return None
    if not rows:
        return None
    col = "total_return" if "total_return" in rows[0] else "mean_return"
    batch = "mean_return" in rows[0]

    pairs = []
    for i, r in enumerate(rows):
        try:
            ep = float(r.get("episodes", i + 1))
            pairs.append((ep, float(r[col])))
        except (KeyError, TypeError, ValueError):
            continue
    if not pairs:
        return None

    last_ep = max(ep for ep, _ in pairs)
    cutoff = last_ep - tail
    if batch:
        # each point covers the 8 episodes ending at its `episodes` value
        vals = [v for ep, v in pairs if ep > cutoff]
    else:
        vals = [v for ep, v in pairs if ep > cutoff] or [v for _, v in pairs[-tail:]]
    return statistics.mean(vals) if vals else None


def collect_block(block: str, vehicles: int) -> dict[str, list[float]]:
    """{variant: [return per seed]} for one block at one difficulty."""
    out: dict[str, list[float]] = {}
    d = SWEEP / block / f"v{vehicles}" / "base"
    if not d.is_dir():
        return out
    for csv_path in sorted(d.glob("*.csv")):
        stem = csv_path.stem
        try:
            _trainer, seed, variant = stem.split("_", 2)
        except ValueError:
            continue
        val = tail_mean(csv_path)
        if val is None:
            continue
        out.setdefault(variant, []).append(val)
    return out


def fig_ranking() -> None:
    data = collect_block("t1-seed", 50)
    variants = [v for v in ORDER if v in data]
    means = [statistics.mean(data[v]) for v in variants]
    errs = [statistics.stdev(data[v]) if len(data[v]) > 1 else 0 for v in variants]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = range(len(variants))
    ax.bar(x, means, yerr=errs, capsize=4,
           color=[COLOR.get(v, "#888") for v in variants],
           edgecolor="black", linewidth=0.6)
    ax.set_xticks(list(x))
    ax.set_xticklabels(variants, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("return, mean of last 50 episodes")
    ax.set_title("Eight estimators at 50 vehicles, 8 seeds (bars = sd over seeds)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for i, (m, e) in enumerate(zip(means, errs)):
        ax.text(i, m + e + 0.4, f"{m:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "sweep_v50_ranking.png", dpi=150)
    plt.close(fig)
    print("wrote sweep_v50_ranking.png")


def fig_difficulty() -> None:
    variants = ["a2c-gae", "ppo", "vanilla-doc", "rtg-tbaseline"]
    levels = [30, 40, 50]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for v in variants:
        means, errs = [], []
        for lv in levels:
            d = collect_block("t2-difficulty", lv)
            if v in d:
                means.append(statistics.mean(d[v]))
                errs.append(statistics.stdev(d[v]) if len(d[v]) > 1 else 0)
            else:
                means.append(float("nan"))
                errs.append(0)
        ax.errorbar(levels, means, yerr=errs, marker="o", capsize=4,
                    label=v, color=COLOR.get(v, "#888"), linewidth=1.8)
    ax.set_xlabel("vehicles on the road")
    ax.set_ylabel("return, mean of last 50 episodes")
    ax.set_title("Does the ranking survive difficulty? 4 seeds per point")
    ax.set_xticks(levels)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "sweep_difficulty.png", dpi=150)
    plt.close(fig)
    print("wrote sweep_difficulty.png")


def fig_variance() -> None:
    stats = []
    for seed in range(4):
        p = SWEEP / "t4-variance" / "v50" / "base" / f"seed{seed}" / "variance_stats.json"
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            body = json.load(f)
        table = None
        for value in body.values():
            if isinstance(value, dict) and any(
                    isinstance(x, dict) and "trace_cov" in x for x in value.values()):
                table = value
                break
        if table:
            stats.append(table)
    if not stats:
        print("no variance stats found")
        return

    variants = [v for v in ("vanilla", "vanilla-doc", "rtg", "baseline", "rtg-tbaseline")
                if all(v in s for s in stats)]
    raw = [statistics.mean([s[v]["trace_cov"] for s in stats]) for v in variants]
    base = statistics.mean([s["vanilla"]["trace_cov"] for s in stats])
    # scale-free: variance divided by squared mean gradient norm
    norm = []
    for v in variants:
        ratios = []
        for s in stats:
            g = s[v]["mean_norm"]
            if g:
                ratios.append(s[v]["trace_cov"] / (g * g))
        norm.append(statistics.mean(ratios))
    base_norm = statistics.mean([
        s["vanilla"]["trace_cov"] / (s["vanilla"]["mean_norm"] ** 2) for s in stats])

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = range(len(variants))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [r / base for r in raw], width=w,
           label="trace(Cov), relative to vanilla", color="#4a6fa5",
           edgecolor="black", linewidth=0.5)
    ax.bar([i + w / 2 for i in x], [n / base_norm for n in norm], width=w,
           label="normalised by mean |g|^2", color="#d4a45c",
           edgecolor="black", linewidth=0.5)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xticks(list(x))
    ax.set_xticklabels(variants, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("variance, relative to vanilla")
    ax.set_title("Gradient-estimator variance at 50 vehicles (4 seeds)\n"
                 "raw drops to 0.36; scale-normalised stays near or above 1")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "sweep_variance.png", dpi=150)
    plt.close(fig)
    print("wrote sweep_variance.png")


def fig_learning_curves() -> None:
    """How each estimator improved, episode by episode, over 8 seeds.

    Two traps this has to avoid, both of which the first version fell into:

    1. The two trainer families log different units. The reinforce-class CSVs
       have one row per EPISODE (304 rows). The batch-class CSVs have one row
       per UPDATE, each averaging 8 episodes (38 rows). Plotting both against
       row index would compress the batch runs by 8x and truncate everything
       to 38 points. So the x axis is the logged episode count, not the row.
    2. A run that hits the 40-step time limit stops discriminating: its return
       saturates because the episode was cut off, not because the policy got
       better. That is why the right panel also shows steps per episode.

    Left panel:  return vs episode, mean over seeds, smoothed.
    Right panel: steps vs episode, the same way. A rising step count with a
                 rising return means "learned to survive longer"; a rising
                 return at a flat step count means something else.
    """
    # variant -> list of runs; each run is (episodes[], returns[], steps[])
    curves: dict[str, list[tuple[list[float], list[float], list[float]]]] = {}
    d = SWEEP / "t1-seed" / "v50" / "base"
    for csv_path in sorted(d.glob("*.csv")):
        try:
            _t, _seed, variant = csv_path.stem.split("_", 2)
        except ValueError:
            continue
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8", errors="replace")))
        if not rows:
            continue
        head = rows[0]
        ret_col = "total_return" if "total_return" in head else "mean_return"
        step_col = "steps" if "steps" in head else "mean_steps"
        # `episodes` is cumulative in the batch CSVs and equals index+1 in the
        # reinforce CSVs, so it is the one honest common x axis.
        eps, rets, steps = [], [], []
        for i, r in enumerate(rows):
            try:
                eps.append(float(r.get("episodes", i + 1)))
                rets.append(float(r[ret_col]))
                steps.append(float(r[step_col]))
            except (KeyError, TypeError, ValueError):
                continue
        if rets:
            curves.setdefault(variant, []).append((eps, rets, steps))

    if not curves:
        print("no learning curves found")
        return

    def resample(runs, pick, grid=range(1, 305, 4)):
        """Mean over seeds at each episode in `grid` (nearest logged point)."""
        out = []
        for g in grid:
            vals = []
            for eps, rets, steps in runs:
                series = pick(rets, steps)
                best_i, best_d = None, None
                for i, e in enumerate(eps):
                    dd = abs(e - g)
                    if best_d is None or dd < best_d:
                        best_i, best_d = i, dd
                if best_i is not None and best_d is not None and best_d <= 8:
                    vals.append(series[best_i])
            out.append(sum(vals) / len(vals) if vals else float("nan"))
        return out

    def smooth(x, w=5):
        out = []
        for i in range(len(x)):
            lo, hi = max(0, i - w), min(len(x), i + w + 1)
            seg = [v for v in x[lo:hi] if v == v]
            out.append(sum(seg) / len(seg) if seg else float("nan"))
        return out

    grid = list(range(1, 305, 4))
    fig, (ax_ret, ax_step) = plt.subplots(1, 2, figsize=(13, 4.8))

    for v in ORDER:
        if v not in curves:
            continue
        runs = curves[v]
        colour = COLOR.get(v, "#888")
        r_ret = smooth(resample(runs, lambda r, s: r))
        r_step = smooth(resample(runs, lambda r, s: s))
        ax_ret.plot(grid, r_ret, color=colour, linewidth=1.7, label=v)
        ax_step.plot(grid, r_step, color=colour, linewidth=1.5, label=v)

    ax_ret.set_title("return vs episode (mean over 8 seeds)", fontsize=10)
    ax_ret.set_ylabel("undiscounted return")
    ax_ret.set_ylim(bottom=0)
    ax_step.set_title("steps per episode: the 40-step cap is a ceiling",
                      fontsize=10)
    ax_step.set_ylabel("steps")
    ax_step.axhline(40, color="black", linestyle=":", linewidth=1)
    ax_step.text(6, 40.4, "time limit", fontsize=7.5)

    for ax in (ax_ret, ax_step):
        ax.set_xlabel("episode (logged; batch runs average 8 per point)")
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
    ax_ret.legend(fontsize=7.5, frameon=False, ncol=2)

    fig.suptitle("Learning curves at 50 vehicles: 8 seeds, two trainer families",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGDIR / "sweep_learning_curves.png", dpi=150)
    plt.close(fig)
    print("wrote sweep_learning_curves.png")


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig_ranking()
    fig_difficulty()
    fig_variance()
    fig_learning_curves()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())