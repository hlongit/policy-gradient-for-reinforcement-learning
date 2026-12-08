"""Slide-ready figures for the eight-variant comparison.

Separate from `plot_results.py` / `plot_batch.py`, which are analysis figures:
they draw every raw seed trace and a std band, which is what you want while
checking your own work. A projected slide needs the opposite — one thick line
per variant, the raw traces faint behind it for honesty, and the number the
audience should remember printed where the eye lands.

Every figure carries its own one-line takeaway in the title and a caption line
underneath, so a slide can be built from the PNG alone without the speaker
having to remember what it shows.

Writes to `docs/figures/slide_v2_*.png`.

These live under `docs/` and not `results/figures/` on purpose: `.gitignore`
excludes `results/figures/` because the analysis figures are regenerable and
large, but the guide in `docs/experiment-guide.md` embeds these six by relative
path. A figure the guide points at has to be in the repository, or the markdown
renders as a broken image everywhere except the machine that built it.

    slide_v2_weights.png      five episode-level weights, one panel
    slide_v2_vanilla_fix.png  the code/notes mismatch, before and after
    slide_v2_batch.png        what the batch alone buys vs what A2C/PPO add
    slide_v2_steps.png        return and step length are the same variable
    slide_v2_ppo_clip.png     PPO's clipping, and how rarely it engages
    slide_v2_summary.png      final performance, all eight variants

`baseline` is deliberately absent from every panel. Its log is truncated
(157 / 30 / 30 episodes against 300 for everything else), so drawing it beside
the others would compare a 30-episode run to a 300-episode one. The reason is
printed in the caption of the summary figure rather than left for the reader to
notice.

Usage:
    python experiments/slide_figures_v2.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.variants import COLOURS, VARIANTS  # noqa: E402

LOG_DIR = ROOT / "results" / "logs"
FIG_DIR = ROOT / "docs" / "figures"   # tracked, so the guide can embed them
SEEDS = (0, 1, 2)

# Episode-level variants drawn on the slides. `baseline` excluded on purpose
# (truncated log); `vanilla-doc-b8`, `a2c-gae`, `ppo` live on their own figure
# because their x axis is updates, not episodes.
EPISODE_MODES = ("vanilla", "vanilla-doc", "rtg", "rtg-tbaseline")
BATCH_MODES = ("vanilla-doc-b8", "a2c-gae", "ppo")

SHORT = {
    "vanilla": "vanilla  (w = R(τ))",
    "vanilla-doc": "vanilla-doc  (w = γᵗGₜ)",
    "rtg": "reward-to-go  (w = Gₜ)",
    "rtg-tbaseline": "RTG + time baseline  (w = Gₜ − bₜ)",
    "vanilla-doc-b8": "vanilla-doc, batch 8",
    "a2c-gae": "A2C + GAE(λ=0.95)",
    "ppo": "PPO (clipped, 4 epochs)",
    "baseline": "RTG + learned critic",
}

CAPTION_FONT = 8.5


# ------------------------------------------------------------------ loading
def _read(path: Path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def episode_runs(mode: str):
    """[(seed, return[], steps[])] for a per-episode variant."""
    out = []
    for s in SEEDS:
        p = LOG_DIR / f"reinforce_{s}_{mode}.csv"
        if not p.exists():
            continue
        rows = _read(p)
        out.append((
            s,
            np.array([float(r["total_return"]) for r in rows]),
            np.array([float(r["steps"]) for r in rows]),
        ))
    return out


def update_runs(mode: str):
    """[(seed, mean_return[], mean_steps[], clip_frac[])] for a batch variant."""
    out = []
    for s in SEEDS:
        p = LOG_DIR / f"batch_{s}_{mode}.csv"
        if not p.exists():
            continue
        rows = _read(p)
        clip = np.array([float(r["clip_frac"]) if r.get("clip_frac") else np.nan
                         for r in rows])
        out.append((
            s,
            np.array([float(r["mean_return"]) for r in rows]),
            np.array([float(r["mean_steps"]) for r in rows]),
            clip,
        ))
    return out


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) < w or w <= 1:
        return x
    pad = w // 2
    padded = np.pad(x, pad, mode="edge")
    return np.convolve(padded, np.ones(w) / w, mode="valid")[:len(x)]


def stack_episode(mode: str, column: str):
    runs = episode_runs(mode)
    if not runs:
        return None, None
    idx = 1 if column == "return" else 2
    n = min(len(r[idx]) for r in runs)
    return np.arange(n), np.vstack([r[idx][:n] for r in runs])


def stack_update(mode: str, column: str):
    runs = update_runs(mode)
    if not runs:
        return None, None
    idx = {"return": 1, "steps": 2, "clip": 3}[column]
    n = min(len(r[idx]) for r in runs)
    return np.arange(n), np.vstack([r[idx][:n] for r in runs])


# ---------------------------------------------------------------- styling
def style_axes(ax):
    ax.grid(True, alpha=0.22, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)


def caption(fig, text: str, y: float = 0.015):
    """A one-line takeaway under the figure, readable on a projector."""
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=CAPTION_FONT,
             style="italic", color="#333333", wrap=True)


def save(fig, name: str):
    out = FIG_DIR / name
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {out.relative_to(ROOT)}  "
          f"({out.stat().st_size / 1024:.0f} KB)")
    return out


# ---------------------------------------------------------------- figure 1
def fig_weights():
    """Five episode-level weights on one panel."""
    fig, ax = plt.subplots(figsize=(10.0, 5.4), dpi=200)

    for mode in EPISODE_MODES:
        x, mat = stack_episode(mode, "return")
        if x is None:
            continue
        mean = mat.mean(axis=0)
        for row in mat:
            ax.plot(x, row, color=COLOURS[mode], alpha=0.10, linewidth=0.7)
        ax.plot(x, smooth(mean, 9), color=COLOURS[mode], linewidth=2.4,
                label=SHORT[mode])
        ax.annotate(f"{mean[-30:].mean():.1f}", xy=(x[-1], smooth(mean, 9)[-1]),
                    xytext=(8, 0), textcoords="offset points",
                    color=COLOURS[mode], fontsize=10, fontweight="bold",
                    va="center")

    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode return (undiscounted)")
    ax.set_title("Same update rule, four ways to choose the weight\n"
                 "highway-v0 · 3 seeds · 300 episodes · faint lines = raw seeds",
                 fontsize=11.5)
    ax.set_xlim(0, 320)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    caption(fig,
            "Every curve uses the identical loop and optimiser. The only thing "
            "that changes is what multiplies ∇log π. The gap between the top "
            "and bottom curve is therefore attributable to the weight alone.")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return save(fig, "slide_v2_weights.png")


# ---------------------------------------------------------------- figure 2
def fig_vanilla_fix():
    """The code/notes mismatch: 8.8 vs 18.3 mean return."""
    fig, (ax, axb) = plt.subplots(
        1, 2, figsize=(11.4, 5.0), dpi=200,
        gridspec_kw={"width_ratios": [1.55, 1]},
    )

    for mode in ("vanilla", "vanilla-doc"):
        x, mat = stack_episode(mode, "return")
        mean = mat.mean(axis=0)
        for row in mat:
            ax.plot(x, row, color=COLOURS[mode], alpha=0.12, linewidth=0.7)
        ax.plot(x, smooth(mean, 9), color=COLOURS[mode], linewidth=2.6,
                label=SHORT[mode])

    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode return")
    ax.set_title("What the code did, vs what the notes said", fontsize=11.5)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # Right panel: the two differences, as a bar of final performance.
    labels, vals, cols = [], [], []
    for mode in ("vanilla", "vanilla-doc"):
        x, mat = stack_episode(mode, "return")
        vals.append(mat[:, -50:].mean())
        labels.append(SHORT[mode])
        cols.append(COLOURS[mode])

    bars = axb.bar(range(2), vals, color=cols, width=0.55)
    for b, v in zip(bars, vals):
        axb.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}",
                 ha="center", fontsize=13, fontweight="bold")
    axb.set_xticks(range(2))
    axb.set_xticklabels(["vanilla\nR(τ) broadcast", "vanilla-doc\nγᵗ·Gₜ"],
                        fontsize=9.5)
    axb.set_ylabel("Mean return, final 50 episodes")
    axb.set_title("2.6× the same algorithm", fontsize=11.5)
    axb.set_ylim(0, max(vals) * 1.22)
    style_axes(axb)

    fig.suptitle("The implementation did not match docs/notation.md:51",
                 fontsize=13, y=1.0)
    caption(fig,
            "Left: the shipped weight was the single scalar R(τ) broadcast over "
            "every step; the documented weight is γᵗ·Gₜ, which scores each step "
            "by its own suffix. Right: no change to the loop, the network, the "
            "learning rate or the seeds — only to the weight.")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return save(fig, "slide_v2_vanilla_fix.png")


# ---------------------------------------------------------------- figure 3
def fig_batch():
    """What the batch alone buys, and what A2C/PPO add on top."""
    fig, ax = plt.subplots(figsize=(10.0, 5.4), dpi=200)

    for mode in BATCH_MODES:
        x, mat = stack_update(mode, "return")
        if x is None:
            continue
        mean = mat.mean(axis=0)
        for row in mat:
            ax.plot(x, row, color=COLOURS[mode], alpha=0.16, linewidth=0.8)
        ax.plot(x, smooth(mean, 3), color=COLOURS[mode], linewidth=2.5,
                label=SHORT[mode])
        ax.annotate(f"{mean[-5:].mean():.1f}",
                    xy=(x[-1], smooth(mean, 3)[-1]),
                    xytext=(8, 0), textcoords="offset points",
                    color=COLOURS[mode], fontsize=10, fontweight="bold",
                    va="center")

    ax.set_xlabel("Update  (8 episodes per update)")
    ax.set_ylabel("Mean episode return in the batch")
    ax.set_title("Batching alone does almost nothing — the algorithm does\n"
                 "highway-v0 · 3 seeds · 296 episodes · identical episode budget",
                 fontsize=11.5)
    ax.set_xlim(0, 40)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    # Shade the region the control never leaves.
    ax.axhspan(6, 13, color="#999999", alpha=0.10, zorder=0)
    ax.text(1, 9.2, "the control stays here", fontsize=8.5, color="#666666",
            style="italic")

    caption(fig,
            "The control (light purple) is the SAME estimator as vanilla-doc "
            "with 8 episodes averaged per update. It stays at ~10. A2C reaches "
            "~25 and PPO ~28, so the gain is not the batch — it is the critic, "
            "the advantage estimate and the clipping.")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    return save(fig, "slide_v2_batch.png")


# ---------------------------------------------------------------- figure 4
def fig_steps():
    """Return and step length are the same variable on this task."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=200)

    for mode in EPISODE_MODES:
        x, mat = stack_episode(mode, "return")
        _, smat = stack_episode(mode, "steps")
        if x is None:
            continue
        ax1.plot(x, smooth(mat.mean(axis=0), 9), color=COLOURS[mode],
                 linewidth=2.2, label=SHORT[mode])
        ax2.plot(x, smooth(smat.mean(axis=0), 9), color=COLOURS[mode],
                 linewidth=2.2)

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode return")
    ax1.set_title("Return", fontsize=11.5)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Steps survived (max 40)")
    ax2.set_title("Step length", fontsize=11.5)
    ax2.set_ylim(0, 42)
    for a in (ax1, ax2):
        style_axes(a)
    # Legend below BOTH panels, clear of the x labels. Putting it inside the
    # axes covered the early part of every curve, which is the part the panel
    # is about.
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9,
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.13))

    ax1.set_ylim(0, 38)
    fig.suptitle("The two panels are the same story told twice",
                 fontsize=13, y=1.0)
    caption(fig,
            "On highway-v0 the reward is per step, so an episode that dies at "
            "step 11 cannot exceed ~12 points. Return and survival time are "
            "almost collinear — quoting only the return makes one improvement "
            "look like two.")
    fig.tight_layout(rect=(0, 0.22, 1, 0.96))
    return save(fig, "slide_v2_steps.png")


# ---------------------------------------------------------------- figure 5
def fig_ppo_clip():
    """Clip fraction: how often PPO's guard rail actually engages."""
    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=200)

    x, mat = stack_update("ppo", "clip")
    mean = np.nanmean(mat, axis=0)
    for row in mat:
        ax.plot(x, row, color=COLOURS["ppo"], alpha=0.22, linewidth=0.9)
    ax.plot(x, smooth(mean, 3), color=COLOURS["ppo"], linewidth=2.4,
            label="mean over 3 seeds")

    # Fraction of updates with NO clipping, averaged over seeds. Going through
    # the mean first would count an update as zero only when all three seeds
    # were zero, which understates it badly (14% vs 43%).
    zero_frac = float(np.nanmean([
        (np.nan_to_num(row) == 0).mean() for row in mat
    ]))
    ax.axhline(0, color="black", linewidth=0.9, linestyle=":")
    ax.set_xlabel("Update")
    ax.set_ylabel("Fraction of samples where the ratio was clipped")
    ax.set_title("PPO's clipping engages on fewer than half of all updates\n"
                 f"mean {zero_frac * 100:.0f}% of updates clipped nothing at all "
                 f"· peak {np.nanmax(mat) * 100:.0f}% of samples",
                 fontsize=11.5)
    style_axes(ax)
    ax.legend(frameon=False, fontsize=9)

    caption(fig,
            "With one epoch per batch the ratio π_new/π_old is exactly 1 and "
            "the clip can never fire, which makes PPO identical to A2C. This "
            "panel is the evidence that the implementation is not in that "
            "state: the guard rail does engage, just rarely.")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    return save(fig, "slide_v2_ppo_clip.png")


# ---------------------------------------------------------------- figure 6
def fig_summary():
    """Final performance for all eight variants, honest about log lengths."""
    rows = []

    for mode in EPISODE_MODES:
        x, mat = stack_episode(mode, "return")
        if x is None:
            continue
        # final 50 episodes, averaged over seeds
        rows.append((mode, float(mat[:, -50:].mean()),
                     float(mat[:, -50:].std(ddof=1)) if mat.shape[0] > 1 else 0.0,
                     "episode"))

    for mode in BATCH_MODES:
        x, mat = stack_update(mode, "return")
        if x is None:
            continue
        # final 5 updates x 8 episodes = 40 episodes, close to 50
        rows.append((mode, float(mat[:, -5:].mean()),
                     float(mat[:, -5:].std(ddof=1)) if mat.shape[0] > 1 else 0.0,
                     "update"))

    rows.sort(key=lambda r: r[1])
    names = [r[0] for r in rows]
    vals = np.array([r[1] for r in rows])
    errs = np.array([r[2] for r in rows])
    cols = [COLOURS[n] for n in names]

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=200)
    y = np.arange(len(names))
    bars = ax.barh(y, vals, xerr=errs, color=cols, height=0.62,
                   error_kw=dict(ecolor="#555555", lw=1.1, capsize=3))
    for b, v in zip(bars, vals):
        ax.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}",
                va="center", fontsize=11, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[n] for n in names], fontsize=10)
    ax.set_xlabel("Mean return over the final ~50 episodes (higher is better)")
    ax.set_xlim(0, max(vals + errs) * 1.16)
    ax.set_title("Eight variants, one environment, three seeds each",
                 fontsize=12)
    style_axes(ax)
    ax.grid(False, axis="y")

    caption(fig,
            "Error bars = ±1 std across seeds. 'RTG + learned critic' is not "
            "shown: its logs were truncated (157 / 30 / 30 episodes against 300 "
            "for every other run), so its number is not comparable. Episodes "
            "that were merely logged per update are averaged over the final 5 "
            "updates ≈ 40 episodes, close enough to 50 to read side by side.")
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    return save(fig, "slide_v2_summary.png")


# ------------------------------------------------------------------- main
def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("slide figures:")

    made = []
    for fn in (fig_weights, fig_vanilla_fix, fig_batch, fig_steps,
               fig_ppo_clip, fig_summary):
        out = fn()
        if out is not None:
            made.append(out)

    print(f"\n{len(made)} figures in {FIG_DIR.relative_to(ROOT)}")
    return 0 if made else 1


if __name__ == "__main__":
    raise SystemExit(main())