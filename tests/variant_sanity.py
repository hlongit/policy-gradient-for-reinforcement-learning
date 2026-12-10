"""Verify the weight functions in src/weights.py against the true gradient.

Companion to tests/estimator_sanity.py and tests/estimator_math_audit.py. That
second one computes dJ by finite differences on a fully enumerated MDP and checks
each estimator's EXPECTATION against it; this one samples trajectories from the
shipped code and adds the sampling-noise reasoning and the variance ordering.

The toy problem is deliberately tiny: 2 states visited in a fixed order, 2
actions, T = 4 steps, reward 1 iff the action matches the state. J(θ) =
E[Σ_t γ^t r_t] has a closed-form gradient, so "matches g*" can be checked as
|E[ĝ] − g*| within the Monte Carlo noise rather than argued.

What each variant is expected to do
-----------------------------------
vanilla        w_t = R(τ)          matches g* (past rewards average to zero)
vanilla-doc    w_t = γ^t G_t       matches g*, and LOWER variance than vanilla
rtg            w_t = G_t           NOT g* at γ<1: it is the γ→1 form. Its
                                   expectation is parallel to g* but scaled by
                                   T/Σ_t γ^t (1.05-1.21x here). See the README
                                   section "rtg is the documented gradient
                                   WITHOUT the γ^t factor".
rtg-tbaseline  w_t = G_t − b_t     matches rtg's expectation (same scaling),
                                   lower variance than rtg

The old docstring here said "all four are unbiased". That was true only because
the check at 4 steps and γ=0.99 is too short to resolve rtg's 1.05x scaling
inside the Monte Carlo noise. Do not tighten the tolerance to "fix" this: the
bias is real and measured in estimator_math_audit.py.

Run:
    python tests/variant_sanity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.weights import (
    TimeBaseline,
    weights_rtg,
    weights_vanilla,
    weights_vanilla_doc,
)

GAMMA = 0.99
T = 4
N_TRAJ = 8000


def policy_probs(theta: torch.Tensor) -> torch.Tensor:
    """2x2 parameterisation: logits[s, a] = theta[s, a]."""
    return torch.softmax(theta, dim=-1)


def sample_episode(theta: torch.Tensor, gen: torch.Generator):
    """Fixed state schedule 0,1,0,1; reward 1 iff the action matches."""
    probs = policy_probs(theta)
    states = torch.arange(2).repeat_interleave(T // 2)
    acts = torch.stack([
        torch.multinomial(probs[s], 1, generator=gen).squeeze() for s in states
    ])
    rew = torch.tensor([1.0 if a == s else 0.0 for s, a in zip(states, acts)])
    return states, acts, rew


def true_grad(theta: torch.Tensor) -> torch.Tensor:
    """Exact ∇J for J = E[Σ_t γ^t r_t], verified by finite differences.

    See tests/grad_check.py. There is no extra π(a|s) factor: d/dθ log π(s|s)
    already carries it.
    """
    probs = policy_probs(theta)
    g = torch.zeros_like(theta)
    eye = torch.eye(2, dtype=probs.dtype)
    for t in range(T):
        s = t % 2
        g[s, :] += (GAMMA ** t) * probs[s, s] * (eye[s] - probs[s, :])
    return g


def log_probs_of(theta: torch.Tensor, states, acts) -> torch.Tensor:
    probs = policy_probs(theta)
    return torch.stack([torch.log(probs[s, a]) for s, a in zip(states, acts)])


def estimate(theta: torch.Tensor, variant: str, n: int = N_TRAJ,
             seed: int = 0) -> torch.Tensor:
    """Stack n per-trajectory gradient estimates (ascent direction)."""
    gen = torch.Generator().manual_seed(seed)
    baseline = TimeBaseline() if variant == "rtg-tbaseline" else None
    grads = []

    for _ in range(n):
        states, acts, rew = sample_episode(theta, gen)
        logp = log_probs_of(theta, states, acts)

        if variant == "vanilla":
            w = weights_vanilla(rew, logp, GAMMA)
        elif variant == "vanilla-doc":
            w = weights_vanilla_doc(rew, logp, GAMMA)
        elif variant == "rtg":
            w = weights_rtg(rew, logp, GAMMA)
        elif variant == "rtg-tbaseline":
            g_t = weights_rtg(rew, logp, GAMMA)
            w = g_t - baseline.value(g_t)
            baseline.update(g_t)          # AFTER computing w — order matters
        else:
            raise ValueError(variant)

        theta.grad = None
        loss = -(logp * w.detach()).mean()
        loss.backward()
        # Two conventions, not bugs:
        #  * backward() differentiates the loss, i.e. -grad J; negate it.
        #  * the loss averages over T steps, so scale back by T.
        grads.append(-theta.grad.clone() * T)
        theta.grad = None

    return torch.stack(grads)


def main() -> int:
    torch.manual_seed(0)
    theta0 = torch.zeros(2, 2)
    gt = true_grad(theta0).flatten()

    print("true gradient (enumerated):",
          " ".join("%+.4f" % v for v in gt.tolist()))
    print()
    header = "%-14s %12s %12s %12s %12s" % ("variant", "|E g - g*|",
                                            "noise bound", "cos(E g,g*)",
                                            "trace(Cov)")
    print(header)
    print("-" * len(header))

    rows = {}
    for v in ("vanilla", "vanilla-doc", "rtg", "rtg-tbaseline"):
        th = theta0.clone().requires_grad_(True)
        G = estimate(th, v)
        eg = G.mean(dim=0).flatten()
        var = G.var(dim=0, unbiased=True).sum().item()
        rows[v] = {
            "err": (eg - gt).norm().item(),
            "cos": torch.nn.functional.cosine_similarity(eg, gt, dim=0).item(),
            "var": var,
        }
        print("%-14s %12.4f %12.4f %12.4f %12.2f"
              % (v, rows[v]["err"], 4 * (var / N_TRAJ) ** 0.5,
                 rows[v]["cos"], var))

    print()
    print("Expectation:")
    print("  |E g - g*| small for vanilla and vanilla-doc -> unbiased")
    print("  rtg/rtg-tbaseline: same direction (cos 1.0) but a T/gamma-scaled")
    print("  magnitude, not unbiased at gamma<1. See estimator_math_audit.py")
    print("  cos ~ 1.0000 for all four      -> none points the wrong way")
    print("  trace(Cov): vanilla > vanilla-doc > rtg, and rtg-tbaseline < rtg")
    print()

    # ---- assertions: this is a test, not just a printout -------------------
    #
    # The threshold on |E g - g*| has to be a NOISE threshold, not a fixed
    # number. With a few thousand trajectories the sample mean of ĝ does not
    # land exactly on g* even when the estimator is perfectly unbiased: if the
    # per-coordinate variance is v_i, then E||mean(ĝ) - g*||^2 = Σ v_i / n =
    # trace(Cov)/n. So a fixed cutoff like 0.02 would "fail" an unbiased
    # estimator purely because the toy problem is noisy — measured here, that
    # is exactly what happened with vanilla (error 0.025 for n = 8000, where
    # the expected noise is sqrt(9.88/8000) = 0.035). Compare against 4x the
    # expected noise instead: a real bias of the size that matters exceeds it,
    # Monte Carlo fluctuation does not.
    failures = []
    for v, r in rows.items():
        noise = (r["var"] / N_TRAJ) ** 0.5
        r["noise"] = noise
        if r["err"] > 4.0 * noise + 1e-9:
            failures.append(
                f"{v}: |E g - g*| = {r['err']:.4f} exceeds 4x the expected "
                f"Monte Carlo noise ({4 * noise:.4f}) — looks genuinely biased"
            )
        if r["cos"] < 0.999:
            failures.append(f"{v}: wrong direction, cos = {r['cos']:.5f}")

    # vanilla-doc must be strictly less noisy than vanilla: the γ^t factor
    # removes the zero-mean contribution of rewards earned BEFORE each step.
    if not rows["vanilla-doc"]["var"] < rows["vanilla"]["var"]:
        failures.append(
            "vanilla-doc is not less noisy than vanilla "
            f"({rows['vanilla-doc']['var']:.2f} vs {rows['vanilla']['var']:.2f}); "
            "the γ^t weighting is not doing what it should"
        )
    if not rows["rtg-tbaseline"]["var"] < rows["rtg"]["var"]:
        failures.append(
            "rtg-tbaseline is not less noisy than rtg "
            f"({rows['rtg-tbaseline']['var']:.2f} vs {rows['rtg']['var']:.2f})"
        )

    if failures:
        print("FAIL")
        for f in failures:
            print("  -", f)
        return 1

    print("PASS — expectations match g* for vanilla/vanilla-doc, and the "
          "variance ordering is the one the report claims.")
    print("      rtg matches only in DIRECTION at gamma<1; see "
          "estimator_math_audit.py for the measured scaling.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
