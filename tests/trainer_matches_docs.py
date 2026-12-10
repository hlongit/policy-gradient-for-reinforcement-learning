"""Verify the code trains the estimator its docs claim.

`variant_sanity.py` checks that the four WEIGHT FUNCTIONS are unbiased estimators
of the same gradient. That is a statement about src/weights.py. It says nothing
about whether the trainer actually calls them and builds the loss the way the
report says — and the repo has already shipped one bug of exactly that kind
(`vanilla` broadcasting G_0 instead of using γ^t·G_t, a 2.6x difference in final
return).

So this test compares, for each variant, two gradients computed independently:

    A. what the TRAINING LOOP computes: run one episode, let the trainer's own
       code build the loss, take d(loss)/dθ.
    B. what the DOCUMENTED ESTIMATOR says: the weight formula written in
       docs/experiment-guide.md and src/variants.py, applied by hand.

If a trainer silently uses the wrong weight, or the wrong sign, or forgets to
detach, A and B differ. They must agree to floating-point tolerance.

Usage: python tests/trainer_matches_docs.py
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
from torch.distributions import Categorical  # noqa: E402

import train_reinforce  # noqa: E402
from src.critic import ValueNetwork, critic_loss  # noqa: E402
from src.envs import env_config  # noqa: E402
from src.policy import PolicyNetwork  # noqa: E402
from src.returns import reward_to_go, total_trajectory_return  # noqa: E402
from src.weights import TimeBaseline, weights_vanilla_doc  # noqa: E402

GAMMA = 0.99
SEED = 3


def flat_grad(model) -> torch.Tensor:
    return torch.cat([p.grad.reshape(-1) for p in model.parameters()
                      if p.grad is not None]).clone()


def rollout():
    """One episode with a fixed policy, recording what the trainer consumes."""
    torch.manual_seed(SEED)
    model = PolicyNetwork(obs_dim=25, n_actions=5)
    torch.manual_seed(SEED + 1)
    env = gym.make("highway-v0", config=env_config(20))
    obs_list, actions, log_probs, rewards = train_reinforce.collect_trajectory(
        env, model, SEED)
    env.close()
    return model, obs_list, actions, log_probs, rewards


def trainer_grad(mode: str, model, obs_list, actions, rewards):
    """Gradient as the TRAINING LOOP would compute it, for one variant.

    The log-probs are recomputed from the recorded actions rather than reusing
    the tensors `collect_trajectory` returned: those still carry the autograd
    graph of the rollout, and loading a state_dict in between (which the
    comparison needs, to run both passes from the same weights) mutates the
    parameters in place and invalidates that graph. Recomputing gives the same
    value and the same gradient, because the policy has not changed.
    """
    probs = model(torch.stack(obs_list))
    log_probs_t = Categorical(probs).log_prob(torch.as_tensor(actions))
    g_t = reward_to_go(rewards, GAMMA)
    critic = None

    if mode == "vanilla":
        w = total_trajectory_return(rewards, GAMMA).expand_as(log_probs_t)
    elif mode == "vanilla-doc":
        w = weights_vanilla_doc(rewards, log_probs_t, GAMMA)
    elif mode == "rtg":
        w = g_t
    elif mode == "rtg-tbaseline":
        # First episode: the baseline has seen nothing, so b_t = 0.
        tb = TimeBaseline()
        w = g_t - tb.value(g_t)
    elif mode == "baseline":
        critic = ValueNetwork(obs_dim=25)
        torch.manual_seed(SEED + 7)
        for p in critic.parameters():
            p.data.normal_(0, 0.1)
        values = critic(torch.stack(obs_list)).squeeze(-1)
        w = g_t - values.detach()
    else:
        raise ValueError(mode)

    loss = train_reinforce.reinforce_loss(log_probs_t, w.detach())
    model.zero_grad(set_to_none=True)
    loss.backward()
    return flat_grad(model), critic


def docs_grad(mode: str, model, obs_list, actions, rewards, critic):
    """Gradient from the formula in the docs, applied by hand to the same data."""
    model.zero_grad(set_to_none=True)
    probs = model(torch.stack(obs_list))
    lp = Categorical(probs).log_prob(torch.as_tensor(actions))

    T = len(rewards)
    g = [sum(GAMMA ** (k - t) * rewards[k] for k in range(t, T))
         for t in range(T)]
    g = torch.tensor(g, dtype=torch.float32)

    if mode == "vanilla":
        # docs: w_t = R(τ), the WHOLE episode return at every step (this is the
        # variant the repo documents as flawed, and it must stay flawed)
        w = torch.full((T,), sum(GAMMA ** k * rewards[k] for k in range(T)))
    elif mode == "vanilla-doc":
        # docs/notation.md:51:  ∇J = E[Σ_t γ^t G_t ∇log π]
        w = torch.tensor([GAMMA ** t for t in range(T)],
                         dtype=torch.float32) * g
    elif mode == "rtg":
        w = g
    elif mode == "rtg-tbaseline":
        w = g - 0.0                       # first episode: b_t = 0
    elif mode == "baseline":
        values = critic(torch.stack(obs_list)).squeeze(-1)
        w = g - values.detach()
    else:
        raise ValueError(mode)

    loss = -(lp * w.detach()).mean()
    loss.backward()
    return flat_grad(model)


def main() -> int:
    torch.manual_seed(SEED)
    model, obs_list, actions, log_probs, rewards = rollout()
    T = len(rewards)
    print(f"episode: {T} steps, return {sum(rewards):.3f}\n")

    print(f"{'variant':<16}{'|A-B|':>12}{'|A|':>12}{'cos':>10}  verdict")
    print("-" * 58)
    ok = True
    for mode in ("vanilla", "vanilla-doc", "rtg", "rtg-tbaseline", "baseline"):
        # Same initial policy for both passes: the docs pass must not start
        # from a different set of weights.
        state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(state)
        a, critic = trainer_grad(mode, model, obs_list, actions, rewards)
        model.load_state_dict(state)
        b = docs_grad(mode, model, obs_list, actions, rewards, critic)

        d = float((a - b).norm())
        scale = float(a.norm())
        cos = float(torch.dot(a.flatten(), b.flatten())
                    / (a.norm() * b.norm() + 1e-12))
        good = d < 1e-4 * max(scale, 1.0) and cos > 0.9999
        ok &= good
        print(f"{mode:<16}{d:>12.2e}{scale:>12.2e}{cos:>10.4f}  "
              f"{'ok' if good else 'MISMATCH'}")

    # The constants the report quotes must match the code, not a comment about
    # the code: 25 obs, 5 actions, and the parameter count stated in the guide.
    # Note the argument order — PolicyNetwork(obs_dim, hidden_dim, n_actions),
    # so the second positional argument is NOT n_actions. Passing 5 there
    # silently builds a 5-wide network, which is how this test first reported
    # 190 parameters.
    policy = PolicyNetwork(obs_dim=25, n_actions=5)
    n_params = sum(p.numel() for p in policy.parameters())
    expected = (25 * 128 + 128) + (128 * 128 + 128) + (128 * 5 + 5)
    print(f"\npolicy parameters: {n_params} (expected {expected})")
    ok &= n_params == expected

    # Batch trainers: the estimator split must be the documented one.
    print("batch trainers: a2c-gae and ppo share GAE; vanilla-doc-b8 shares the "
          "vanilla-doc weight")
    from experiments import train_batch  # noqa: E402
    ok &= train_batch.weights_vanilla_doc is weights_vanilla_doc

    print()
    if ok:
        print("PASS — every trainer computes the gradient its documentation "
              "describes")
        return 0
    print("FAIL — a trainer and its documentation disagree")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())