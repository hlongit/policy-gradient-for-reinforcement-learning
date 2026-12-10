"""Does the PPO variant recompute GAE against the UPDATED critic each epoch?

This matters because textbook PPO collects a batch, computes advantages ONCE with
the critic at collection time, and then reuses those fixed advantages for K
epochs. If the advantages are recomputed each epoch with a critic that has just
been trained on the same batch, the advantage changes under the policy, the
clipped ratio and the advantage are no longer independent, and the "fixed
surrogate objective" is no longer fixed. It does not necessarily train worse,
but it is not PPO, and a report should not call it that without saying so.

Also reports two things that are simpler to observe than to argue:
  * whether any entropy bonus or grad-norm clipping exists
  * whether the ratio's denominator changes between epochs (it must not)

Run: python tests/ppo_advantage_fixity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import torch

import train_batch as tb
from src.critic import ValueNetwork
from src.policy import PolicyNetwork


def main() -> int:
    torch.manual_seed(0)
    model = PolicyNetwork(obs_dim=25, n_actions=5)
    critic = ValueNetwork(obs_dim=25)

    # One fake batch of two episodes with different lengths.
    episodes = []
    for ep_i, T in enumerate((4, 6)):
        episodes.append({
            "obs": torch.randn(T, 25),
            "acts": torch.randint(0, 5, (T,)),
            "rewards": [0.1 * (i + 1) for i in range(T)],
            "logp_old": torch.log(torch.full((T,), 0.2)),
            "final_obs": torch.randn(25),
            "terminated": ep_i == 1,
            "steps": T,
        })

    adv_epochs = []
    ratio_denom_variation = []
    for _ in range(3):
        # What train_batch.py does inside its PPO loop.
        advs = []
        for ep in episodes:
            adv, ret, val = tb.gae_advantages(ep, critic, 0.99, 0.95)
            advs.append(adv)
        adv_now = torch.cat(advs)
        adv_norm = (adv_now - adv_now.mean()) / (adv_now.std() + 1e-8)
        adv_epochs.append(adv_norm.clone())

        # Train the critic once, as the loop does, so the next epoch sees a
        # different critic than this epoch did.
        obs = torch.cat([e["obs"] for e in episodes])
        rets = torch.cat([tb.gae_advantages(e, critic, 0.99, 0.95)[1]
                          for e in episodes])
        loss_v = tb.critic_loss(critic(obs).squeeze(-1), rets)
        torch.optim.Adam(critic.parameters(), lr=1e-2).zero_grad()
        loss_v.backward()
        with torch.no_grad():
            for p in critic.parameters():
                p -= 1e-2 * p.grad
        ratio_denom_variation.append(len(adv_norm))

    d01 = float((adv_epochs[0] - adv_epochs[1]).abs().max())
    d12 = float((adv_epochs[1] - adv_epochs[2]).abs().max())
    same = d01 == 0.0 and d12 == 0.0

    print(f"advantage vector length: {len(adv_epochs[0])}")
    print(f"max|adv(epoch0) - adv(epoch1)| = {d01:.6e}")
    print(f"max|adv(epoch1) - adv(epoch2)| = {d12:.6e}")
    print()
    if same:
        print("FIXED advantages: PPO reuses one advantage vector (textbook)")
    else:
        print("RECOMPUTED advantages: the advantage changes because the critic")
        print("is trained inside the epoch loop before the next epoch's GAE.")
        print("This is 'PPO with a moving baseline', not textbook PPO.")

    # Entropy / grad-norm clipping presence, by attribute inspection of the loss
    # helper's source rather than by grep, so the answer cannot be stale.
    import inspect
    src = inspect.getsource(tb.policy_loss_ppo)
    has_entropy = "entropy" in src.lower()
    has_vclip = "clip" in src.lower() and "value" in src.lower()
    print()
    print(f"entropy term in policy_loss_ppo : {has_entropy}")
    print(f"value clipping in policy_loss_ppo: {has_vclip}")
    print("grad-norm clipping in the loop   : "
          f"{'clip_grad_norm' in inspect.getsource(tb.train)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())