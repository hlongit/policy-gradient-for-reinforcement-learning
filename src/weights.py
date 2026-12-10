"""Weight functions shared by training and by the offline variance measurement.

Each function maps (rewards, log_probs, γ) to the vector `w_t` that multiplies
`∇_θ log π_θ(a_t | s_t)`. Keeping them here means `train_reinforce.py` and
`measure_variance.py` cannot drift apart — before, each script carried its own
copy of the same three branches.

Sign convention
--------------
A weight function returns the ASCENT weight: positive means "make this action
more likely". Training minimises `-(log_prob * w).mean()`, so the sign flip
lives in the loss, not here.

The `.mean()` convention
------------------------
`reinforce_loss` averages over the T steps of an episode, not sums. For an
estimator of Σ_t (…) that divides the gradient by T, and T varies between
episodes (11 to 40 here). This is a pre-existing convention in the repo and is
left untouched so that the logs from earlier runs stay comparable; Adam is
scale-invariant, so its practical effect is small. It is documented rather than
silently changed — changing it now would invalidate every number in
`results/logs/`.
"""

from __future__ import annotations

import torch

from .returns import reward_to_go, total_trajectory_return


def weights_vanilla(rewards, log_probs, gamma):
    """w_t = R(τ) = G_0, one scalar broadcast over all T steps.

    The form the repo shipped first. It re-uses the whole-episode return for
    every step, so a reward that arrived BEFORE step t still pushes the action
    at step t. That contribution averages to zero — it is pure noise.
    """
    return total_trajectory_return(rewards, gamma).expand_as(log_probs)


def weights_vanilla_doc(rewards, log_probs, gamma):
    """w_t = γ^t · G_t, as written in docs/notation.md:51.

    Two differences from `weights_vanilla`, not one:

    1. `γ^t` outside — the discount belongs to the step, not only inside G_t.
    2. `G_t` instead of `G_0` — each step is scored by its own suffix return.

    With G_t expanded, γ^t·G_t = Σ_{k≥t} γ^k r_k, so the sum over t collapses to
    Σ_k γ^k r_k Σ_{t≤k} ∇log π_t — which is the discounted policy gradient. The
    `vanilla` variant above loses the γ^t factor and therefore weights early and
    late steps of the same episode identically.
    """
    g_t = reward_to_go(rewards, gamma)
    t = torch.arange(len(g_t), dtype=g_t.dtype)
    return (gamma ** t) * g_t


def weights_rtg(rewards, log_probs, gamma):
    """w_t = G_t — reward-to-go only."""
    return reward_to_go(rewards, gamma)


class TimeBaseline:
    """Running mean of G_t at each timestep, built from PAST episodes only.

    This is the Greensmith, Peters & Schaal (2004) time-dependent baseline. It
    reduces variance without a critic network, but only if the baseline is
    computed from data that does not include the episode being scored:

        E[ b_t · ∇log π(a_t|s_t) ] = 0    requires b_t ⟂ a_t

    If b_t were the mean over the CURRENT batch, it would be a function of the
    sampled actions in that batch, the identity above would no longer hold, and
    the estimator would pick up real bias. `value()` therefore only reads the
    accumulator, and `update()` is a separate call made after the weights have
    been computed. Use them in that order.

    Episodes have different lengths (11 to 40 steps here). A step index beyond
    anything seen so far falls back to the last known mean, which is the
    closest available estimate; that only affects the first few episodes.
    """

    def __init__(self) -> None:
        # Per-step running sum and per-step observation count. Per-step counts
        # (rather than one global count) matter because episodes differ in
        # length: step 30 exists in far fewer episodes than step 3, and using
        # one global divisor would divide the long-step sum by the wrong n.
        self._sum: torch.Tensor | None = None
        self._count: torch.Tensor | None = None

    @property
    def ready(self) -> bool:
        """False until at least one episode has been folded in."""
        return self._count is not None and bool((self._count > 0).any())

    def value(self, g_t: torch.Tensor) -> torch.Tensor:
        """Baseline b_t aligned with `g_t`. Zero on the very first episode."""
        if not self.ready:
            return torch.zeros_like(g_t)
        seen = self._count > 0
        mean = torch.zeros_like(self._sum)
        mean[seen] = self._sum[seen] / self._count[seen]

        n_known = min(len(g_t), len(mean))
        out = torch.zeros_like(g_t)
        out[:n_known] = mean[:n_known]
        if len(g_t) > n_known:
            # Steps beyond anything observed: hold the last known mean flat.
            # This only bites in the first few episodes, before the horizon has
            # been reached; it decays away as training proceeds.
            out[n_known:] = mean[n_known - 1] if n_known > 0 else 0.0
        return out

    def update(self, g_t: torch.Tensor) -> None:
        """Fold one COMPLETED episode's G_t into the running mean."""
        n = len(g_t)
        if self._sum is None:
            self._sum = torch.zeros(n, dtype=g_t.dtype)
            self._count = torch.zeros(n, dtype=torch.long)
        elif n > len(self._sum):
            grow = n - len(self._sum)
            self._sum = torch.cat([self._sum, torch.zeros(grow, dtype=g_t.dtype)])
            self._count = torch.cat(
                [self._count, torch.zeros(grow, dtype=torch.long)]
            )
        self._sum[:n] += g_t.detach()
        self._count[:n] += 1

    def state_dict(self) -> dict:
        """The running sums, for a mid-run checkpoint.

        This IS learner state, not a cache: b_t is the mean over every episode
        seen so far, so resuming without it restarts the baseline from zero and
        makes the post-resume gradient a different estimator than the pre-resume
        one. Same seed, same weights, different b_t is not the same run.
        """
        return {
            "sum": None if self._sum is None else self._sum.clone(),
            "count": None if self._count is None else self._count.clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        self._sum = state.get("sum")
        self._count = state.get("count")


WEIGHT_FNS = {
    "vanilla": weights_vanilla,
    "vanilla-doc": weights_vanilla_doc,
    "rtg": weights_rtg,
}


def compute_weights(mode: str, rewards, log_probs, gamma):
    """Weights for a mode with no auxiliary state.

    Raises for `rtg-tbaseline` (needs a TimeBaseline), `baseline` / `a2c-gae` /
    `ppo` (need a critic). Those are handled by their trainers, which own the
    extra state.
    """
    if mode == "rtg-tbaseline":
        raise ValueError("rtg-tbaseline needs a TimeBaseline; use the trainer")
    try:
        fn = WEIGHT_FNS[mode]
    except KeyError:
        raise ValueError(
            f"{mode!r} has no stateless weight function; it needs a critic or "
            f"a baseline history. Known stateless modes: {tuple(WEIGHT_FNS)}"
        ) from None
    return fn(rewards, log_probs, gamma)