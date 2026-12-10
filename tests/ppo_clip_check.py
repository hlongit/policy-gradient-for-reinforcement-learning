"""Check the two claims PPO's implementation rests on.

Both are easy to get subtly wrong and impossible to spot by reading a plot.

Claim 1 — the clipping actually engages.
    With one epoch per batch the ratio π_new/π_old is exactly 1 by
    construction, so `min(unclipped, clipped)` always picks the unclipped term
    and PPO is A2C wearing a different name. Clipping only starts to bite on
    the second and later epoch of the same batch. At the learning rate used for
    training (1e-3) the ratio barely moves and clip_frac stays at 0 — which
    LOOKS like "clipping is working, nothing to clip" but could equally be
    "clipping is never reached". This test forces a large learning rate and
    asserts clip_frac > 0, so the mechanism is demonstrably live.

Claim 2 — one epoch of PPO is exactly A2C.
    Same batch, same advantage, same seeds: the first PPO epoch must produce
    the same policy parameters as the A2C update. If it does not, the clipped
    surrogate is not reducing to the plain one when the ratio is 1, which would
    mean the clip expression is wrong.

Run:
    python tests/ppo_clip_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import gymnasium as gym  # noqa: E402
import highway_env  # noqa: F401,E402
import torch  # noqa: E402
from torch.optim import Adam  # noqa: E402

from src.critic import ValueNetwork  # noqa: E402
from src.policy import PolicyNetwork  # noqa: E402
from train_batch import (  # noqa: E402
    ENV_CONFIG,
    collect_episodes,
    policy_loss_a2c,
    policy_loss_ppo,
)

GAMMA = 0.99
LAM = 0.95
BATCH = 8


def fresh_pair(seed: int):
    """Same policy and critic initialisation for every comparison."""
    torch.manual_seed(seed)
    model = PolicyNetwork(obs_dim=25, n_actions=5)
    critic = ValueNetwork(obs_dim=25)
    torch.manual_seed(seed)          # reset so the critic init does not shift it
    return model, critic


def main() -> int:
    failures = []

    # ---------------------------------------------------------------- claim 2
    # Identical batch, identical init, one A2C step vs one PPO epoch.
    envs = [gym.make("highway-v0", config=ENV_CONFIG) for _ in range(BATCH)]
    model_a, critic_a = fresh_pair(0)
    batch = collect_episodes(envs, model_a, seed_base=100)
    for e in envs:
        e.close()

    model_b, critic_b = fresh_pair(0)

    lp_a, lv_a = policy_loss_a2c(batch, model_a, critic_a, GAMMA, LAM)
    lp_b, lv_b, clip_frac_1 = policy_loss_ppo(batch, model_b, critic_b,
                                              GAMMA, LAM)

    opt_a = Adam(model_a.parameters(), lr=1e-3)
    opt_a.zero_grad()
    lp_a.backward()
    opt_a.step()

    opt_b = Adam(model_b.parameters(), lr=1e-3)
    opt_b.zero_grad()
    lp_b.backward()
    opt_b.step()

    max_diff = max(
        float((pa.detach() - pb.detach()).abs().max())
        for pa, pb in zip(model_a.parameters(), model_b.parameters())
    )
    print("claim 2 — one PPO epoch reduces to A2C")
    print(f"  clip fraction on epoch 1 : {clip_frac_1:.4f}  (expected 0)")
    print(f"  max |Δθ| between the two : {max_diff:.3e}")
    if clip_frac_1 != 0.0:
        failures.append(
            f"clip_frac on the first epoch is {clip_frac_1:.4f}, expected 0: "
            "the ratio should be exactly 1 before any update"
        )
    if max_diff > 1e-6:
        failures.append(
            f"one PPO epoch differs from one A2C step by {max_diff:.2e}; the "
            "clipped surrogate is not reducing to the plain one at ratio = 1"
        )

    # ---------------------------------------------------------------- claim 1
    # Large learning rate, several epochs: clipping must engage somewhere.
    print()
    print("claim 1 — clipping engages once the policy moves")
    model_c, critic_c = fresh_pair(0)
    opt = Adam(model_c.parameters(), lr=0.15)     # deliberately huge
    copt = Adam(critic_c.parameters(), lr=1e-2)

    fracs = []
    for epoch in range(6):
        lp, lv, cf = policy_loss_ppo(batch, model_c, critic_c, GAMMA, LAM)
        fracs.append(cf)
        copt.zero_grad()
        lv.backward()
        copt.step()
        opt.zero_grad()
        lp.backward()
        opt.step()
    print("  clip_frac per epoch:", " ".join(f"{f:.3f}" for f in fracs))
    if not any(f > 0 for f in fracs):
        failures.append(
            "clip_frac stayed 0 across 6 epochs at lr=0.15; the clip term is "
            "never reached, so 'PPO' here would be plain policy gradient"
        )
    else:
        print(f"  first epoch with clipping: {next(i for i, f in enumerate(fracs) if f > 0)}")

    print()
    if failures:
        print("FAIL")
        for f in failures:
            print("  -", f)
        return 1
    print("PASS — clipping is live, and one epoch of PPO is exactly one A2C step.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
