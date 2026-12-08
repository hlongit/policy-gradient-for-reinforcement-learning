"""Paired test: does subtracting a baseline change E[g]?

The absolute check |E[ĝ]| ≈ |g*| is useless at this scale. With ~20k parameters
and a few hundred trajectories, the sample mean is dominated by Monte Carlo
noise, and the noise floor differs between variants because they have different
per-sample variance. `measure_variance.py` therefore prints |E[g]| values that
look wildly different (0.22 vs 1.03) even when every estimator is unbiased.

The fix is to compare variants PAIRED, on the same trajectories:

    Δ_k = ĝ_baseline(τ_k) − ĝ_rtg(τ_k)

Every estimator here should have E[Δ] = 0, and pairing cancels the trajectory
noise, so the standard error of the mean Δ is small even when each individual
mean is noisy. A genuine bias shows up as |mean Δ| >> SE(Δ); sampling noise
does not.

Run:
    python tests/baseline_bias_check.py --n 150
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import gymnasium as gym  # noqa: E402
import highway_env  # noqa: F401,E402
import torch  # noqa: E402

from src.policy import PolicyNetwork  # noqa: E402
from src.returns import reward_to_go  # noqa: E402
from src.weights import TimeBaseline, weights_rtg  # noqa: E402
from measure_variance import ENV_CONFIG, collect, train_policy  # noqa: E402

GAMMA = 0.99


def flat_grad(policy, logp_t, weights) -> torch.Tensor:
    policy.zero_grad(set_to_none=True)
    (-(logp_t * weights.detach()).mean()).backward(retain_graph=True)
    g = torch.cat([
        p.grad.detach().reshape(-1) if p.grad is not None
        else torch.zeros(p.numel())
        for p in policy.parameters()
    ]).clone()
    policy.zero_grad(set_to_none=True)
    return g


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"1. freezing a policy after {args.epochs} episodes...")
    policy = train_policy(args.epochs, args.seed)

    print(f"\n2. collecting {args.n} trajectories...")
    batch = collect(policy, args.n)

    # Linear critic fit on the FIRST HALF, so the second half is held out.
    n_fit = max(10, args.n // 2)
    fit, ev = batch[:n_fit], batch[n_fit:]

    all_obs = torch.cat([b[0] for b in fit])
    all_ret = torch.cat([reward_to_go(b[2], GAMMA) for b in fit])
    A = torch.cat([all_obs, torch.ones(len(all_obs), 1)], dim=1).double()
    coef, *_ = torch.linalg.lstsq(A, all_ret.double().unsqueeze(-1))
    coef = coef.squeeze(-1).float()

    def lin(obs_t):
        return torch.cat([obs_t, torch.ones(len(obs_t), 1)], dim=1) @ coef

    # Time baseline warmed on the fit half only.
    tb = TimeBaseline()
    for _, _, r in fit:
        tb.update(reward_to_go(r, GAMMA))

    print(f"\n3. paired gradients on {len(ev)} held-out trajectories...")
    diffs = {"baseline": [], "rtg-tbaseline": []}
    base_norm = []

    for obs_t, logp_t, rewards in ev:
        g_t = reward_to_go(rewards, GAMMA)
        g_rtg = flat_grad(policy, logp_t, weights_rtg(rewards, logp_t, GAMMA))
        base_norm.append(float(g_rtg.norm()))

        g_b = flat_grad(policy, logp_t, g_t - lin(obs_t))
        diffs["baseline"].append(g_b - g_rtg)

        g_tb = flat_grad(policy, logp_t, g_t - tb.value(g_t))
        diffs["rtg-tbaseline"].append(g_tb - g_rtg)
        tb.update(g_t)          # after scoring, so b_t never sees its own τ

    print()
    hdr = f"{'variant':<16}{'|mean Δ|':>12}{'SE(Δ)':>12}{'z':>8}   verdict"
    print(hdr)
    print("-" * len(hdr))
    failures = []
    for name, ds in diffs.items():
        D = torch.stack(ds)                     # (n, d)
        mean_d = D.mean(dim=0)
        # SE of the mean of the difference, per coordinate, then aggregated:
        # ||mean Δ|| compared with the expected size of that norm under H0.
        var_d = D.var(dim=0, unbiased=True)
        # Under H0, E||mean Δ||² = trace(Var(Δ)) / n.
        null_norm = float((var_d.sum() / len(D)).sqrt())
        observed = float(mean_d.norm())
        z = observed / null_norm if null_norm > 0 else float("inf")
        verdict = "ok" if z < 4 else "BIASED"
        if z >= 4:
            failures.append(
                f"{name}: ||mean Δ|| = {observed:.4f} is {z:.1f}x the "
                f"expected noise {null_norm:.4f} — the baseline is adding bias"
            )
        print(f"{name:<16}{observed:>12.4f}{null_norm:>12.4f}{z:>8.2f}   {verdict}")

    print()
    print("  For reference, the mean per-trajectory gradient norm is "
          f"{sum(base_norm)/len(base_norm):.2f}.")
    print("  A z below 4 means the paired difference is indistinguishable from")
    print("  zero, i.e. the baseline does not change the expected gradient.")

    print()
    if failures:
        print("FAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("PASS — neither baseline shifts the expected gradient.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
