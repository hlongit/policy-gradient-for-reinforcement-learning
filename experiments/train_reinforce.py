"""REINFORCE training loop — every one-episode-per-update variant.

Variants (the authoritative list lives in src/variants.py)
----------------------------------------------------------
vanilla        weight = R(tau)                  whole-episode return, broadcast
vanilla-doc    weight = gamma^t * G_t           the form in docs/notation.md:51
rtg            weight = G_t                     reward-to-go, per step
rtg-tbaseline  weight = G_t - b_t               b_t from PAST episodes only
baseline       weight = G_t - V_phi(s_t)        reward-to-go minus a learned critic

All five are estimators of the same policy gradient and differ only in `w_t`;
`baseline` additionally trains a critic by regression onto the sampled returns,
which is why it needs a second optimiser. The weight functions themselves live
in `src/weights.py` so that this script and `measure_variance.py` cannot drift.

Architecture matches src/policy.py (25 -> 128 -> 128 -> 5 softmax) and
src/critic.py (25 -> 128 -> 128 -> 1).

Run with:
    python experiments/train_reinforce.py --mode rtg --seed 0 --epochs 30

Outputs:
    {outdir}/reinforce_{seed}_{mode}.csv      (outdir defaults to results/logs)
        columns: episode, total_return, steps, loss, grad_norm, critic_loss,
                 mode

`--outdir` exists so a difficulty or hyperparameter sweep can keep its logs
apart. Without it every new run would land in `results/logs/` and overwrite the
300-episode logs the report already cites — a 50-vehicle run and a 20-vehicle
run would share a filename while measuring two different tasks.

`grad_norm` is the L2 norm of the policy gradient before the optimiser step
(task 41). It is logged for every variant so the plots can show how the
gradient scale evolves, not just the return.

`mode` was appended to the header so a merged CSV stays self-describing. The
existing columns keep their names and order, so `plot_results.py`,
`run_batch.py` and `measure_variance.py` read the old logs unchanged.
"""

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import highway_env  # noqa: F401  (registers highway-v0)
import torch
from torch.optim import Adam

from src import checkpoint
from src.critic import ValueNetwork, critic_loss
from src.envs import DEFAULT_VEHICLES, env_config
from src.policy import PolicyNetwork
from src.returns import reward_to_go
from src.runmeta import git_revision, write_sidecar
from src.variants import TRAIN_MODES, get as get_variant
from src.weights import TimeBaseline, compute_weights

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 0
EPOCHS = 30
GAMMA = 0.99
LR = 1e-3
CRITIC_LR = 1e-2        # the critic regresses onto a bounded target; it can
                        # take a larger step than the policy without oscillating

MODES = TRAIN_MODES

#: Checkpoint every N episodes. 10 episodes is ~80 s of work at 50 vehicles, so
#: a power cut costs at most that much, and the write itself (a 21k-parameter
#: MLP plus Adam moments) is under a millisecond. Setting it to 0 disables
#: checkpointing; the sweep runner leaves it on.
CHECKPOINT_EVERY = 10

# Environment configuration used to live here as a literal. It now lives in
# src/envs.py so that the six scripts that needed it share one definition;
# read the comment there before comparing two logs, because `vehicles_count`
# changes the TASK, not just the speed.
ENV_CONFIG = env_config()


# `vehicles` is in the header because a log that does not say which task it
# came from cannot be compared to anything. A 20-vehicle and a 50-vehicle run
# are two different tasks that differ by 4.4x in wall-clock and by a lot in
# difficulty; without this column the only thing distinguishing them is which
# directory somebody happened to leave them in.
CSV_HEADER = ["episode", "total_return", "steps", "loss", "grad_norm",
              "critic_loss", "mode", "vehicles"]


def collect_trajectory(env, model, seed: int):
    """Run one episode under the current policy.

    Returns (obs_list, actions, log_probs, rewards). Every log_prob keeps its
    autograd graph — the loss is defined by its gradient.
    """
    obs, info = env.reset(seed=seed)
    log_probs: list[torch.Tensor] = []
    actions: list[int] = []
    obs_list: list[torch.Tensor] = []
    rewards: list[float] = []
    done = False
    while not done:
        obs_flat = torch.from_numpy(obs).flatten().float()
        obs_list.append(obs_flat)
        action, log_prob = model.act(obs_flat)
        actions.append(action)
        log_probs.append(log_prob.squeeze(-1))  # (T,) after stack
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
    return obs_list, actions, log_probs, rewards


def reinforce_loss(log_probs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Policy-gradient loss:  L = -mean( log_prob_t * weight_t ).

    Minimising this maximises E[weight * log pi(a|s)]. The weights are
    detached inside the callers — they are computed from recorded rewards and
    carry no theta.
    """
    return -(log_probs * weights).mean()


def grad_norm(module: torch.nn.Module) -> float:
    """L2 norm over all parameter gradients (task 41).

    Must be called AFTER backward() and BEFORE step(), otherwise the
    gradients have already been applied and zero_grad has cleared them.
    """
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total ** 0.5


def train_one_mode(mode: str, seed: int, epochs: int, gamma: float, lr: float,
                   critic_lr: float = CRITIC_LR,
                   vehicles: int = DEFAULT_VEHICLES,
                   outdir: Path | str | None = None,
                   resume: bool = False,
                   checkpoint_every: int = CHECKPOINT_EVERY):
    """Train one REINFORCE variant and return per-episode returns.

    `resume=True` continues the run recorded in the CSV of this (seed, variant):
    it loads the checkpoint next to it and continues at the next episode
    boundary. See src/checkpoint.py for why the episode boundary is enough —
    every episode is re-seeded from `seed + epoch`, so environment state never
    needs to be saved.
    """
    spec = get_variant(mode)          # raises ValueError listing valid modes

    if spec.min_batch > 1:
        raise SystemExit(
            f"{mode} needs a batch of at least {spec.min_batch} episodes per "
            f"update and is trained by experiments/train_batch.py, not by this "
            f"one-episode-per-update loop. Use:\n"
            f"    python experiments/train_batch.py --mode {mode} --seed {seed}"
        )

    torch.manual_seed(seed)

    env = gym.make("highway-v0", config=env_config(vehicles))
    # No render_mode: training never reads a frame. Verified bit-identical:
    # with render_mode="rgb_array" and without it, episode 0 gives the same
    # return (15.715115222733763), the same step count and the same gradient
    # norm, because rendering does not touch the RNG that samples actions.
    # Dropping it removes the pygame surface allocation, which dominated the
    # per-episode cost. Clips are recorded separately by record_demo.py.
    model = PolicyNetwork(obs_dim=25, n_actions=5)
    optimizer = Adam(model.parameters(), lr=lr)

    critic = None
    critic_opt = None
    if spec.uses_critic:
        critic = ValueNetwork(obs_dim=25)
        critic_opt = Adam(critic.parameters(), lr=critic_lr)

    # Running time-dependent baseline for rtg-tbaseline. Fed only AFTER the
    # weights of an episode have been computed, so b_t never sees the episode
    # it is scoring (see src/weights.py:TimeBaseline).
    t_baseline = TimeBaseline() if mode == "rtg-tbaseline" else None

    # Re-seed AFTER constructing the networks.
    #
    # `baseline` builds a second network, and its weight init draws from the
    # global RNG. Without this re-seed the variants would start from the same
    # policy but consume different random streams for action sampling, so
    # episode 0 would already differ — and the comparison across variants would
    # mix "different estimator" with "different sampling noise". Re-seeding
    # here gives every variant the same initial policy and the same action
    # stream, so the only difference left is the weight in the loss.
    torch.manual_seed(seed)

    returns_log: list[float] = []

    log_dir = Path(outdir) if outdir else LOG_DIR
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / f"reinforce_{seed}_{mode}.csv"

    start_epoch = 0
    state = checkpoint.load(csv_path) if resume else None
    if resume:
        if state is None:
            raise SystemExit(
                f"--resume was given but there is no usable checkpoint at "
                f"{checkpoint.checkpoint_path(csv_path)}.\n"
                f"A run that died before its first checkpoint cannot be "
                f"resumed; start it again (possibly with --overwrite) or "
                f"shorten --checkpoint-every."
            )
        mismatch = checkpoint.config_matches(state, {
            "variant": mode, "seed": seed, "epochs": epochs,
            "vehicles": vehicles, "gamma": gamma, "lr": lr,
            "critic_lr": critic_lr,
        })
        if mismatch:
            raise SystemExit(
                f"checkpoint does not belong to this run: {mismatch}\n"
                f"Resuming it would produce a log that claims to be one thing "
                f"and is another. Delete the .ckpt, or ask for the values the "
                f"checkpoint was made with."
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if critic is not None and state.get("critic") is not None:
            critic.load_state_dict(state["critic"])
            critic_opt.load_state_dict(state["critic_optimizer"])
        if t_baseline is not None and state.get("t_baseline") is not None:
            t_baseline.load_state_dict(state["t_baseline"])
        # The RNG position IS part of the run: action sampling is not re-seeded
        # per episode, so restoring weights without it would resume the right
        # policy with a different action stream.
        torch.set_rng_state(state["rng_state"])
        start_epoch = int(state["next_epoch"])
        # The CSV has one row per episode written as it happened, so it may hold
        # rows past the last checkpoint. Keep only the rows the checkpoint
        # covers, or the resumed run would write those episodes twice.
        kept = checkpoint.truncate_csv(csv_path, CSV_HEADER, start_epoch)
        print(f"[{mode} seed={seed}] resuming at episode {start_epoch} "
              f"({kept} rows kept, checkpoint from "
              f"{state.get('saved_at', '?')})")
    else:
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerow(CSV_HEADER)

    def write_checkpoint(next_epoch: int) -> None:
        checkpoint.save(csv_path, {
            "variant": mode, "seed": seed, "epochs": epochs,
            "vehicles": vehicles, "gamma": gamma, "lr": lr,
            "critic_lr": critic_lr,
            "next_epoch": next_epoch,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_head": git_revision()[0],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "critic": critic.state_dict() if critic is not None else None,
            "critic_optimizer": (critic_opt.state_dict()
                                 if critic_opt is not None else None),
            "t_baseline": (t_baseline.state_dict()
                           if t_baseline is not None else None),
        })

    for epoch in range(start_epoch, epochs):
        obs_list, actions, log_probs, rewards = collect_trajectory(
            env, model, seed + epoch
        )
        log_probs_t = torch.stack(log_probs)          # (T,)
        g_t = reward_to_go(rewards, gamma)            # (T,)

        c_loss_value = float("nan")

        # --- choose the weight ------------------------------------------
        # vanilla / vanilla-doc / rtg are pure functions of (rewards, gamma)
        # and live in src/weights.py so measure_variance.py shares them.
        if mode in ("vanilla", "vanilla-doc", "rtg"):
            weights = compute_weights(mode, rewards, log_probs_t, gamma)

        elif mode == "rtg-tbaseline":
            # Baseline from PAST episodes only. `value()` reads the accumulator
            # without touching it; `update()` below runs after the step.
            weights = g_t - t_baseline.value(g_t)

        else:  # baseline (learned critic)
            obs_batch = torch.stack(obs_list)          # (T, 25)
            values = critic(obs_batch).squeeze(-1)     # (T,) with graph in phi
            c_loss = critic_loss(values, g_t)

            # Baseline subtraction. `values.detach()` is essential: the weight
            # must carry no gradient into phi, or the policy update would
            # also try to move the critic toward whatever lowers the policy
            # loss — which is not the critic's objective.
            weights = g_t - values.detach()

            critic_opt.zero_grad()
            c_loss.backward()
            critic_opt.step()
            c_loss_value = float(c_loss.item())

        loss = reinforce_loss(log_probs_t, weights.detach())

        # A non-finite loss would otherwise be logged as nan for the remaining
        # 200 episodes and produce a log that looks like a real run. Failing
        # here instead makes the failure land in the sidecar with a traceback,
        # which is the difference between "this run diverged" and "this run is
        # suspicious but nobody noticed".
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite loss at episode {epoch} "
                f"(loss={loss.item()!r}, lr={lr}, gamma={gamma}). "
                f"Usually the learning rate is too high for this variant; the "
                f"log up to episode {epoch} is kept.")

        optimizer.zero_grad()
        loss.backward()
        g_norm = grad_norm(model)      # BEFORE step: grads still present
        optimizer.step()

        # Fold this episode into the running baseline AFTER the update, so the
        # next episode's b_t is built only from episodes already finished.
        if t_baseline is not None:
            t_baseline.update(g_t)

        episode_return = float(sum(rewards))
        returns_log.append(episode_return)

        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, episode_return, len(rewards),
                round(float(loss.item()), 6), round(g_norm, 6),
                round(c_loss_value, 6) if spec.uses_critic else "",
                mode, vehicles,
            ])

        # Checkpoint AFTER the CSV row is on disk, so the checkpoint never
        # claims more progress than the log shows.
        if checkpoint_every and (epoch + 1) % checkpoint_every == 0:
            write_checkpoint(epoch + 1)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            extra = f"  critic {c_loss_value:7.4f}" if spec.uses_critic else ""
            print(
                f"[{mode} seed={seed}] epoch {epoch:3d}  "
                f"return {episode_return:6.2f}  steps {len(rewards):2d}  "
                f"loss {loss.item():8.4f}  |g| {g_norm:7.4f}{extra}"
            )

    env.close()
    # Finished: the checkpoint exists only to survive an interruption.
    checkpoint.remove(csv_path)
    return returns_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(MODES), default="rtg")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--critic-lr", type=float, default=CRITIC_LR)
    parser.add_argument("--vehicles", type=int, default=DEFAULT_VEHICLES,
                        help="traffic volume; upstream ships 50, this repo "
                             "defaults to 20 for speed. Different task, so "
                             "logs are not comparable across values.")
    parser.add_argument("--outdir", default=None,
                        help="where to write the log; defaults to results/logs")
    parser.add_argument("--note", default="",
                        help="free text stored in the sidecar, e.g. why this "
                             "run exists")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing log for this (seed, mode)")
    parser.add_argument("--resume", action="store_true",
                        help="continue the run whose CSV is already here, from "
                             "its last checkpoint. Requires a .ckpt next to it; "
                             "see src/checkpoint.py for why an episode boundary "
                             "is enough to resume exactly.")
    parser.add_argument("--checkpoint-every", type=int,
                        default=CHECKPOINT_EVERY,
                        help="write a checkpoint every N episodes; 0 disables")
    args = parser.parse_args()

    log_dir = Path(args.outdir) if args.outdir else LOG_DIR
    csv_path = log_dir / f"reinforce_{args.seed}_{args.mode}.csv"

    # The log is opened with mode "w", so a run of a different length silently
    # destroys the previous one. That is how a 300-episode baseline can be
    # lost to a quick `--epochs 30` sanity run. Refuse by default; the batch
    # runner passes --overwrite because it does its own skip/resume logic.
    # `--resume` is the third case: the CSV is expected to exist, and it is
    # truncated to the checkpoint's position rather than rewritten.
    if csv_path.exists() and not args.overwrite and not args.resume:
        with open(csv_path, encoding="utf-8") as f:
            n_rows = max(0, sum(1 for _ in f) - 1)
        raise SystemExit(
            f"{csv_path} already exists ({n_rows} episodes).\n"
            f"Refusing to overwrite. Either:\n"
            f"  - pass --resume to continue it from its last checkpoint,\n"
            f"  - pick another seed, or\n"
            f"  - move the file aside, or\n"
            f"  - pass --overwrite if the old log is expendable."
        )

    print(f"Training REINFORCE ({args.mode}) seed={args.seed} "
          f"epochs={args.epochs} gamma={args.gamma} lr={args.lr} "
          f"vehicles={args.vehicles}"
          + (" [resuming]" if args.resume else ""))

    # ---------------------------------------------------------------- record
    # Written in a finally block so a crash still leaves the sidecar. A run that
    # died at 03:00 with a half-written CSV and no record of what it was is the
    # single least useful artifact a sweep can produce.
    t0 = time.time()
    status, traceback_text = "failed", ""
    try:
        train_one_mode(args.mode, args.seed, args.epochs, args.gamma, args.lr,
                       args.critic_lr, vehicles=args.vehicles,
                       outdir=log_dir, resume=args.resume,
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
            "epochs": args.epochs,
            "vehicles": args.vehicles,
            "gamma": args.gamma,
            "lr": args.lr,
            "critic_lr": args.critic_lr,
            "unit": "episode",
            "resumed": bool(args.resume),
            "resumable": checkpoint.checkpoint_path(csv_path).exists(),
            "row_count": (sum(1 for _ in open(csv_path, encoding="utf-8")) - 1
                          if csv_path.exists() else 0),
            "wall_seconds": round(time.time() - t0, 1),
            "note": args.note,
            "traceback": traceback_text,
        })


if __name__ == "__main__":
    main()
