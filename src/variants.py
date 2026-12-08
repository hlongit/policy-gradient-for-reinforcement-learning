"""Single source of truth for the policy-gradient variants in this repo.

Every script that enumerates variants reads from here: `train_reinforce.py`
(what to run), `run_batch.py` (what to batch), `plot_results.py` (what to draw,
with labels and colours), `measure_variance.py` and `baseline_quality.py`
(what to measure).

Before this module existed the list was hard-coded in six places across four
files and had already drifted: `baseline_quality.py` carried its own tuple
`("vanilla", "rtg", "rtg-const", "rtg-linear")` that shared no code with
`MODES` in the other three. Adding one variant meant editing eleven call sites
and remembering all of them.

Why these variants and not others
---------------------------------
All the training variants here are estimators of the SAME policy gradient,

    ∇J(θ) = E_τ [ Σ_t  w_t · ∇_θ log π_θ(a_t | s_t) ]

so they differ only in `w_t` (and, for the critic-based ones, in whether a
value network is trained alongside). That is what makes the comparison in the
report a comparison of estimators rather than of algorithms.

Variants deliberately NOT implemented
-------------------------------------
SAC (Soft Actor-Critic) was considered and rejected — see the README section
"Variants considered and rejected" for the full reasoning. Short version: it is
off-policy with a replay buffer, twin Q-networks, target networks and a learned
entropy temperature, so it does not share this update rule at all, and it
wants continuous actions while highway-v0 ships a 5-way discrete meta-action
space.

Fields
------
key                CLI value; also the filename component, so the log for
                   seed 0 is `results/logs/reinforce_0_{key}.csv`
label              human-readable name for figures
colour             hex colour, kept here so every figure agrees on it
weight             one-line answer to "how is this different"
min_batch          smallest batch at which the variant is meaningful
batch_locked       True when the estimator is DEFINED at batch 1 only
uses_critic        trains a second network (src/critic.py)
offline_measurable can its gradient variance be measured on a frozen policy
                   from a fixed batch of trajectories (see measure_variance.py)
note               the caveat that belongs next to the number
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    key: str
    label: str
    colour: str
    weight: str
    min_batch: int = 1
    batch_locked: bool = False
    uses_critic: bool = False
    offline_measurable: bool = True
    note: str = ""


VARIANTS: dict[str, Variant] = {v.key: v for v in (
    # ---------------------------------------------------------- weights
    Variant(
        key="vanilla",
        label="Vanilla REINFORCE",
        colour="#C0504D",
        weight="w_t = R(τ)  — one scalar, broadcast over every step",
        note="What the repo shipped first. Every step is scored by the whole "
             "episode's return, including rewards earned before the action.",
    ),
    Variant(
        key="vanilla-doc",
        label="Vanilla (as documented)",
        colour="#8C5A9E",
        weight="w_t = γ^t · G_t",
        note="The form written in docs/notation.md:51. Differs from `vanilla` "
             "in TWO ways: the per-step γ^t factor, and G_t rather than G_0.",
    ),
    Variant(
        key="rtg",
        label="Reward-to-go",
        colour="#4F81BD",
        weight="w_t = G_t  — only the rewards that follow step t",
        note="Drops the past from the weight. Same gradient in expectation, "
             "strictly less of it is noise.",
    ),
    Variant(
        key="rtg-tbaseline",
        label="RTG + running time-dependent baseline",
        colour="#2E8B57",
        weight="w_t = G_t − b_t,  b_t = mean of past episodes' G_t at step t",
        batch_locked=True,
        note="Greensmith et al. (2004). The baseline comes from PAST episodes "
             "only, which is what keeps it independent of the current action "
             "and therefore unbiased. Needs no critic network at all.",
    ),
    # ---------------------------------------------------------- critic
    Variant(
        key="baseline",
        label="RTG + learned baseline",
        colour="#26A9E0",
        weight="w_t = G_t − V_φ(s_t)",
        uses_critic=True,
        note="One episode per update, so the critic sees ~11-30 samples per "
             "step. This is the variant that under-performs rtg in the logs.",
    ),
    # ---------------------------------------------------------- batch
    # The control for every batch comparison. Its ONLY difference from
    # `vanilla-doc` is that 8 episodes are averaged into one update, so any gap
    # between A2C/PPO and `vanilla-doc` can be split into "batch averaging" and
    # "the rest of the algorithm". Without it, comparing a batched algorithm to
    # a one-episode one measures both things at once and credits the algorithm
    # for the batch.
    Variant(
        key="vanilla-doc-b8",
        label="Vanilla (doc), batch 8",
        colour="#A678B8",
        weight="w_t = γ^t · G_t, averaged over 8 episodes per update",
        min_batch=8,
        offline_measurable=False,
        note="Control, not a contribution. Same estimator as vanilla-doc and "
             "the same total episode budget; only the batch differs.",
    ),
    Variant(
        key="a2c-gae",
        label="A2C + GAE(λ)",
        colour="#E8A33D",
        weight="w_t = Â_t = Σ_k (γλ)^k δ_{t+k},  δ = r + γV(s') − V(s)",
        min_batch=8,
        uses_critic=True,
        offline_measurable=False,
        note="λ = 1 reproduces reward-to-go (given V = 0); λ = 0 is one-step. "
             "The critic is trained on the SAME batch, so the estimator is no "
             "longer a pure function of one trajectory.",
    ),
    Variant(
        key="ppo",
        label="PPO (clipped)",
        colour="#B03A5B",
        weight="clipped surrogate on Â_t, K epochs over the same batch",
        min_batch=8,
        uses_critic=True,
        offline_measurable=False,
        note="Needs the batch twice over: the ratio π_new/π_old is identically "
             "1 with a single update, so clipping never engages and PPO "
             "degenerates into REINFORCE.",
    ),
)}


TRAIN_MODES: tuple[str, ...] = tuple(VARIANTS)

#: Variants whose gradient variance can be measured on a frozen policy from a
#: fixed batch of trajectories. A2C and PPO are excluded: their estimator
#: depends on the batch and on a critic trained on that same batch.
OFFLINE_MEASURABLE: tuple[str, ...] = tuple(
    k for k, v in VARIANTS.items() if v.offline_measurable
)

LABELS: dict[str, str] = {k: v.label for k, v in VARIANTS.items()}
COLOURS: dict[str, str] = {k: v.colour for k, v in VARIANTS.items()}


def get(key: str) -> Variant:
    """Look up a variant, with an error message that lists the valid keys."""
    try:
        return VARIANTS[key]
    except KeyError:
        raise ValueError(
            f"unknown variant {key!r}; expected one of {TRAIN_MODES}"
        ) from None


def resolve_batch(key: str, batch: int) -> int:
    """Clamp/validate a requested batch size against the variant's contract.

    Two different rules, and the difference matters:

    * `min_batch` variants (A2C, PPO) are RAISED to the minimum, because a
      smaller batch makes the algorithm something else entirely.
    * `batch_locked` variants (rtg-tbaseline) are REJECTED above 1, because
      taking the baseline from the current batch would make b_t depend on the
      actions in that batch and destroy the unbiasedness that is the whole
      point of the estimator.
    """
    spec = get(key)
    if spec.batch_locked and batch != 1:
        raise ValueError(
            f"{key}: batch must be 1 (got {batch}). The baseline b_t is the "
            "mean of PAST episodes' G_t; computing it from the current batch "
            "would make it depend on the actions being scored, which breaks "
            "the unbiasedness the estimator exists for."
        )
    if batch < spec.min_batch:
        return spec.min_batch
    return batch
