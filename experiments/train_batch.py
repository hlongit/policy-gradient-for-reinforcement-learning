"""Batched trainers: A2C + GAE, PPO, and the batch control.

Why a separate script
---------------------
`train_reinforce.py` does one episode -> one update. That is the right loop for
every estimator whose weight `w_t` is a function of a single trajectory, but it
is the wrong loop for three of the variants:

    vanilla-doc-b8   the control: same estimator, 8 episodes averaged
    a2c-gae          needs a critic trained on the same batch it scores
    ppo              needs the ratio π_new/π_old, which is 1 forever unless
                     the policy is updated more than once per batch

Putting them behind an `if batch:` inside the old loop would have produced two
training loops in one function with different CSV schemas. A separate script
keeps each one honest about what it does.

The control matters more than it looks
--------------------------------------
`vanilla-doc-b8` is the same estimator as `vanilla-doc` with the same total
episode budget; only the batch differs. Without it, "PPO beats vanilla" mixes
two effects — batch averaging and everything else PPO does — and credits the
algorithm for the batch. With it, the gap splits cleanly:

    vanilla-doc  ->  vanilla-doc-b8   =  what the batch alone buys
    vanilla-doc-b8 -> ppo             =  what PPO's machinery buys

Logging
-------
    results/logs/batch_{seed}_{mode}.csv
        update, mean_return, mean_steps, loss, grad_norm, critic_loss,
        clip_frac, mode

One row per UPDATE, not per episode, because that is the unit the optimiser
actually works in. `mean_return` is the mean undiscounted return of the
episodes in that update's batch, so the x axis stays comparable to the
per-episode logs (same units, same scale) even though the sampling density
differs.

Usage
-----
    python experiments/train_batch.py --mode ppo --seed 0 --episodes 300
    python experiments/train_batch.py --mode a2c-gae --seed 0 --episodes 300
    python experiments/train_batch.py --mode vanilla-doc-b8 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import highway_env  # noqa: F401  (registers highway-v0)
import torch
from torch.optim import Adam

from src import checkpoint
from src.critic import ValueNetwork, critic_loss
from src.envs import DEFAULT_VEHICLES, env_config  # noqa: E402
from src.policy import PolicyNetwork
from src.returns import reward_to_go
from src.runmeta import git_revision, write_sidecar
from src.variants import get as get_variant
from src.weights import weights_vanilla_doc

LOG_DIR = ROOT / "results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

GAMMA = 0.99
LR = 1e-3
CRITIC_LR = 1e-2
BATCH = 8

#: Checkpoint every N updates. One update is 8 episodes, so 5 updates is 40
#: episodes (~2.5 min at 50 vehicles) — the most a power cut can cost. Turned
#: off with 0.
CHECKPOINT_EVERY = 5

# `env_config` lives in src/envs.py so that no trainer can drift to a different
# difficulty by editing its own copy of the dict. See the comment there for why
# the default is 20 vehicles and not the upstream 50.
ENV_CONFIG = env_config()

# `vehicles` records which task a log came from. A 50-vehicle run and a
# 20-vehicle run are two different tasks; without this column the only thing
# telling them apart is the directory somebody chose.
CSV_HEADER = ["update", "mean_return", "mean_steps", "loss", "grad_norm",
              "critic_loss", "clip_frac", "mode", "vehicles", "episodes"]

BATCH_MODES = ("vanilla-doc-b8", "a2c-gae", "ppo")


# --------------------------------------------------------------- rollout
def collect_episodes(envs, model, seed_base: int):
    """Run one full episode per env, in order. Returns a list of dicts.

    Deliberately NOT using gym.vector: with `SyncVectorEnv` the steps still run
    one env at a time, and with `AsyncVectorEnv` the auto-reset semantics make
    it easy to attribute a step to the wrong episode. An explicit loop over
    episodes is slower by a few percent and correct by construction.
    """
    out = []
    for i, env in enumerate(envs):
        obs, _ = env.reset(seed=seed_base + i)
        obs_l, act_l, lp_l, rew_l = [], [], [], []
        done = False
        terminated = False
        while not done:
            x = torch.as_tensor(obs, dtype=torch.float32).flatten()
            with torch.no_grad():
                probs = model(x)
                dist = torch.distributions.Categorical(probs)
                a = dist.sample()
                lp = dist.log_prob(a).squeeze(-1)
            obs_l.append(x)
            act_l.append(int(a))
            lp_l.append(lp)              # detached: this is the OLD log-prob
            obs, r, terminated, truncated, _ = env.step(int(a))
            rew_l.append(float(r))
            done = terminated or truncated
            final_obs = torch.as_tensor(obs, dtype=torch.float32).flatten()
        out.append({
            "obs": torch.stack(obs_l),
            "acts": torch.as_tensor(act_l, dtype=torch.long),
            "logp_old": torch.stack(lp_l),
            "rewards": rew_l,
            "final_obs": final_obs,      # s_T, needed for the GAE bootstrap
            "terminated": terminated,
            "return": float(sum(rew_l)),
            "steps": len(rew_l),
        })
    return out


# --------------------------------------------------------------- GAE
def gae_advantages(episode: dict, critic: ValueNetwork, gamma: float,
                   lam: float):
    """Generalised advantage estimation for one episode.

        δ_t = r_t + γ·V(s_{t+1}) − V(s_t)
        Â_t = δ_t + γλ·Â_{t+1}

    Termination vs truncation
    -------------------------
    These are NOT the same and treating them alike is a silent bias:

    * terminated (crash): the future is genuinely worth 0, so V(s_T) = 0 and
      the last advantage has no bootstrap term.
    * truncated (40-step timeout): the episode was cut short by the clock, not
      by the dynamics. The state s_T is real and still has value, so it is
      bootstrapped with V(s_T) from the recorded final observation.

    Using 0 for both makes the critic systematically under-predict long
    episodes, which is exactly the regime this project cares about (surviving
    to the time limit is the good outcome).

    λ = 1 reproduces reward-to-go (with V ≡ 0); λ = 0 is one-step TD.
    """
    obs = episode["obs"]
    with torch.no_grad():
        values = critic(obs).squeeze(-1)                 # V(s_t), t < T
        # Value of the state the episode ended in. Zero when the episode really
        # terminated; the critic's estimate when it was merely truncated.
        v_final = (0.0 if episode["terminated"]
                   else float(critic(episode["final_obs"]).squeeze()))

    rewards = episode["rewards"]
    T = len(rewards)
    adv = torch.zeros(T)
    last = 0.0
    for t in reversed(range(T)):
        if t + 1 < T:
            v_next = float(values[t + 1])
            not_done = 1.0
        else:
            v_next = v_final
            not_done = 0.0 if episode["terminated"] else 1.0
        delta = rewards[t] + gamma * v_next * not_done - float(values[t])
        last = delta + gamma * lam * not_done * last
        adv[t] = last
    returns = adv + values
    return adv, returns, values


# --------------------------------------------------------------- updates
def policy_loss_vanilla_batch(episodes, model, gamma):
    """The batch control: average the vanilla-doc loss over B episodes."""
    losses = []
    for ep in episodes:
        lp = ep["logp_old"]                     # already detached, recompute
        obs = ep["obs"]
        acts = ep["acts"]
        probs = model(obs)
        lp_new = torch.distributions.Categorical(probs).log_prob(acts)
        w = weights_vanilla_doc(ep["rewards"], lp_new, gamma)
        losses.append(-(lp_new * w.detach()).mean())
    return torch.stack(losses).mean()


def policy_loss_a2c(episodes, model, critic, gamma, lam):
    """One update per batch, advantage from GAE, critic trained alongside."""
    advs, rets, vals, obs_all, act_all = [], [], [], [], []
    for ep in episodes:
        adv, ret, val = gae_advantages(ep, critic, gamma, lam)
        advs.append(adv)
        rets.append(ret)
        vals.append(val)
        obs_all.append(ep["obs"])
        act_all.append(ep["acts"])

    adv = torch.cat(advs)
    ret = torch.cat(rets)
    val = torch.cat(vals)
    obs = torch.cat(obs_all)
    acts = torch.cat(act_all)

    # Advantage normalisation: the single biggest practical reason A2C works
    # at all. It is only meaningful with a batch, which is why it does not
    # appear in train_reinforce.py.
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    probs = model(obs)
    lp = torch.distributions.Categorical(probs).log_prob(acts)
    loss_pi = -(lp * adv.detach()).mean()
    # `val` came out of gae_advantages under no_grad (GAE must not backprop
    # through the critic), so the value loss has to re-run the critic WITH the
    # graph. Recomputing is cheaper than threading a second pass through GAE,
    # and it is the only way `loss_v.backward()` has anything to differentiate.
    loss_v = critic_loss(critic(obs).squeeze(-1), ret)
    return loss_pi, loss_v


def policy_loss_ppo(episodes, model, critic, gamma, lam, clip=0.2):
    """Clipped surrogate over K epochs of the SAME batch.

    The ratio is computed against the log-probs recorded during collection.
    With a single update that ratio is exactly 1, `min()` always picks the
    unclipped term, and PPO reduces to A2C — which is the whole reason this
    variant needs a batch and multiple epochs.
    """
    advs, rets, vals, obs_all, act_all, old_all = [], [], [], [], [], []
    for ep in episodes:
        adv, ret, val = gae_advantages(ep, critic, gamma, lam)
        advs.append(adv)
        rets.append(ret)
        vals.append(val)
        obs_all.append(ep["obs"])
        act_all.append(ep["acts"])
        old_all.append(ep["logp_old"])

    adv = torch.cat(advs)
    ret = torch.cat(rets)
    val = torch.cat(vals)
    obs = torch.cat(obs_all)
    acts = torch.cat(act_all)
    old = torch.cat(old_all)

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    probs = model(obs)
    lp = torch.distributions.Categorical(probs).log_prob(acts)
    ratio = torch.exp(lp - old)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
    loss_pi = -torch.min(unclipped, clipped).mean()
    # Same reason as in policy_loss_a2c: `val` is detached (GAE ran under
    # no_grad), so the critic is re-run with its graph for the value loss.
    loss_v = critic_loss(critic(obs).squeeze(-1), ret)
    clip_frac = float((torch.abs(ratio - 1) > clip).float().mean())
    return loss_pi, loss_v, clip_frac


def grad_norm(module) -> float:
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total ** 0.5


# --------------------------------------------------------------- training
def train(mode: str, seed: int, episodes: int, gamma: float, lr: float,
          critic_lr: float, lam: float, ppo_epochs: int, batch: int,
          vehicles: int = DEFAULT_VEHICLES,
          outdir: Path | str | None = None,
          resume: bool = False,
          checkpoint_every: int = CHECKPOINT_EVERY):
    spec = get_variant(mode)
    if mode not in BATCH_MODES:
        raise SystemExit(
            f"{mode} is trained by experiments/train_reinforce.py, which does "
            f"one episode per update. Batch modes here: {BATCH_MODES}"
        )

    batch = max(batch, spec.min_batch)
    torch.manual_seed(seed)

    cfg = env_config(vehicles)
    envs = [gym.make("highway-v0", config=cfg) for _ in range(batch)]
    model = PolicyNetwork(obs_dim=25, n_actions=5)
    opt = Adam(model.parameters(), lr=lr)

    critic = None
    critic_opt = None
    if spec.uses_critic:
        critic = ValueNetwork(obs_dim=25)
        critic_opt = Adam(critic.parameters(), lr=critic_lr)

    # Re-seed after building the networks, for the same reason as in
    # train_reinforce.py: the critic's init draws from the global RNG, and the
    # comparison across variants must not include different sampling noise.
    torch.manual_seed(seed)

    n_updates = max(1, episodes // batch)
    log_dir = Path(outdir) if outdir else LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / f"batch_{seed}_{mode}.csv"

    start_update = 0
    state = checkpoint.load(csv_path) if resume else None
    if resume:
        if state is None:
            raise SystemExit(
                f"--resume was given but there is no usable checkpoint at "
                f"{checkpoint.checkpoint_path(csv_path)}.\n"
                f"A run that died before its first checkpoint cannot be "
                f"resumed; start it again (possibly with --overwrite)."
            )
        mismatch = checkpoint.config_matches(state, {
            "variant": mode, "seed": seed, "episodes": episodes,
            "vehicles": vehicles, "batch": batch, "gamma": gamma, "lam": lam,
            "lr": lr, "critic_lr": critic_lr, "ppo_epochs": ppo_epochs,
        })
        if mismatch:
            raise SystemExit(f"checkpoint does not belong to this run: "
                             f"{mismatch}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if critic is not None and state.get("critic") is not None:
            critic.load_state_dict(state["critic"])
            critic_opt.load_state_dict(state["critic_optimizer"])
        torch.set_rng_state(state["rng_state"])
        start_update = int(state["next_update"])
        kept = checkpoint.truncate_csv(csv_path, CSV_HEADER, start_update)
        print(f"[{mode} seed={seed}] resuming at update {start_update} "
              f"({kept} rows kept, checkpoint from "
              f"{state.get('saved_at', '?')})")
    else:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(CSV_HEADER)

    def write_checkpoint(next_update: int) -> None:
        checkpoint.save(csv_path, {
            "variant": mode, "seed": seed, "episodes": episodes,
            "vehicles": vehicles, "batch": batch, "gamma": gamma, "lam": lam,
            "lr": lr, "critic_lr": critic_lr, "ppo_epochs": ppo_epochs,
            "next_update": next_update,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_head": git_revision()[0],
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "critic": critic.state_dict() if critic is not None else None,
            "critic_optimizer": (critic_opt.state_dict()
                                 if critic_opt is not None else None),
        })

    print(f"Training {mode} seed={seed} updates={n_updates} batch={batch} "
          f"({n_updates * batch} episodes) gamma={gamma} lam={lam} "
          f"vehicles={vehicles}" + (f"  [resuming at {start_update}]"
                                    if resume else ""))

    for upd in range(start_update, n_updates):
        # Episode seeds depend on the UPDATE INDEX, not on how many updates this
        # process happens to have run, so a resumed update draws the same
        # episodes as the uninterrupted one would have.
        eps = collect_episodes(envs, model, seed + upd * batch)
        mean_return = sum(e["return"] for e in eps) / len(eps)
        mean_steps = sum(e["steps"] for e in eps) / len(eps)

        c_loss_value = float("nan")
        clip_frac = float("nan")

        if mode == "vanilla-doc-b8":
            loss = policy_loss_vanilla_batch(eps, model, gamma)
            opt.zero_grad()
            loss.backward()
            g_norm = grad_norm(model)
            opt.step()
            loss_value = float(loss.item())

        elif mode == "a2c-gae":
            loss_pi, loss_v = policy_loss_a2c(eps, model, critic, gamma, lam)
            # Two separate backwards: the critic loss must not flow into theta,
            # and the policy loss must not flow into phi. The two graphs are
            # disjoint (loss_pi touches model, loss_v touches critic), so
            # neither backward needs retain_graph.
            critic_opt.zero_grad()
            loss_v.backward()
            c_loss_value = float(loss_v.item())
            critic_opt.step()

            opt.zero_grad()
            loss_pi.backward()
            g_norm = grad_norm(model)
            opt.step()
            loss_value = float(loss_pi.item())

        else:  # ppo
            # K epochs over the same batch. The first epoch carries the real
            # gradient; later ones are where clipping starts to matter.
            clip_fracs = []
            for epoch in range(ppo_epochs):
                loss_pi, loss_v, cf = policy_loss_ppo(
                    eps, model, critic, gamma, lam)
                clip_fracs.append(cf)

                critic_opt.zero_grad()
                loss_v.backward()
                c_loss_value = float(loss_v.item())
                critic_opt.step()

                opt.zero_grad()
                loss_pi.backward()
                if epoch == 0:
                    g_norm = grad_norm(model)
                opt.step()
            clip_frac = sum(clip_fracs) / len(clip_fracs)
            loss_value = float(loss_pi.item())

        # Same reason as in train_reinforce.py: a nan logged for the remaining
        # updates produces a log that looks like a real run. Fail here instead so
        # the failure reaches the sidecar with a traceback.
        if not math.isfinite(loss_value):
            raise FloatingPointError(
                f"non-finite policy loss at update {upd} "
                f"(loss={loss_value!r}, lr={lr}, lam={lam}, ppo_epochs="
                f"{ppo_epochs}). The log up to update {upd} is kept.")

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                upd, round(mean_return, 6), round(mean_steps, 3),
                round(loss_value, 6), round(g_norm, 6),
                round(c_loss_value, 6) if spec.uses_critic else "",
                round(clip_frac, 4) if mode == "ppo" else "",
                mode, vehicles, (upd + 1) * batch,
            ])

        if checkpoint_every and (upd + 1) % checkpoint_every == 0:
            write_checkpoint(upd + 1)

        if (upd + 1) % 5 == 0 or upd == 0:
            extra = f"  critic {c_loss_value:8.4f}" if spec.uses_critic else ""
            if mode == "ppo":
                extra += f"  clip {clip_frac:.3f}"
            print(f"[{mode} seed={seed}] update {upd:3d}  "
                  f"return {mean_return:6.2f}  steps {mean_steps:5.1f}  "
                  f"loss {loss_value:8.4f}  |g| {g_norm:7.4f}{extra}")

    for env in envs:
        env.close()
    # Finished: the checkpoint exists only to survive an interruption.
    checkpoint.remove(csv_path)
    # `episodes` in the CSV counts what has actually been SAMPLED, not what was
    # asked for. A request of 300 episodes at batch 8 yields 37 updates = 296
    # episodes, and a reader comparing budgets between variants needs the 296.
    return csv_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(BATCH_MODES), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=300,
                    help="total episodes, rounded down to a multiple of batch")
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--lam", type=float, default=0.95,
                    help="GAE lambda; 1 = reward-to-go, 0 = one-step TD")
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--critic-lr", type=float, default=CRITIC_LR)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--vehicles", type=int, default=DEFAULT_VEHICLES,
                    help="traffic volume; upstream ships 50, this repo "
                         "defaults to 20 for speed. Different task, so logs "
                         "are not comparable across values.")
    ap.add_argument("--outdir", default=None,
                    help="where to write the log; defaults to results/logs")
    ap.add_argument("--note", default="",
                    help="free text stored in the sidecar, e.g. why this run "
                         "exists")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="continue the run whose CSV is already here, from its "
                         "last checkpoint. See src/checkpoint.py.")
    ap.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY,
                    help="write a checkpoint every N updates; 0 disables")
    args = ap.parse_args()

    log_dir = Path(args.outdir) if args.outdir else LOG_DIR
    csv_path = log_dir / f"batch_{args.seed}_{args.mode}.csv"
    if csv_path.exists() and not args.overwrite and not args.resume:
        with open(csv_path, encoding="utf-8") as f:
            n = max(0, sum(1 for _ in f) - 1)
        raise SystemExit(
            f"{csv_path} already exists ({n} updates). Pass --resume to "
            f"continue it, --overwrite to replace it, or pick another seed."
        )

    t0 = time.time()
    status, traceback_text = "failed", ""
    try:
        train(args.mode, args.seed, args.episodes, args.gamma, args.lr,
              args.critic_lr, args.lam, args.ppo_epochs, args.batch,
              vehicles=args.vehicles, outdir=log_dir, resume=args.resume,
              checkpoint_every=args.checkpoint_every)
        status = "ok"
        print(f"Done. CSV log: {csv_path}")
    except BaseException as exc:                       # noqa: BLE001
        import traceback as _tb
        traceback_text = _tb.format_exc()
        print(f"FAILED: {type(exc).__name__}: {exc}")
        raise
    finally:
        write_sidecar(csv_path, {
            "status": status,
            "variant": args.mode,
            "seed": args.seed,
            "episodes_requested": args.episodes,
            "vehicles": args.vehicles,
            "batch": args.batch,
            "gamma": args.gamma,
            "lam": args.lam,
            "lr": args.lr,
            "critic_lr": args.critic_lr,
            "ppo_epochs": args.ppo_epochs,
            "unit": "update",
            "resumed": bool(args.resume),
            "resumable": checkpoint.checkpoint_path(csv_path).exists(),
            "row_count": (sum(1 for _ in open(csv_path, encoding="utf-8")) - 1
                          if csv_path.exists() else 0),
            "wall_seconds": round(time.time() - t0, 1),
            "note": args.note,
            "traceback": traceback_text,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
