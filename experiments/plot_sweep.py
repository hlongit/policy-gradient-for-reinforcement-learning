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
    """Mean of the return column over the last `tail` rows."""
    try:
        with csv_path.open(encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return None
    if not rows:
        return None
    col = "total_return" if "total_return" in rows[0] else "mean_return"
    vals = []
    for r in rows[-tail:]:
        try:
            vals.append(float(r[col]))
        except (KeyError, TypeError, ValueError):
            continue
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


def main() -> int:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig_ranking()
    fig_difficulty()
    fig_variance()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())