"""Record a side-by-side clip of two variants at the same traffic volume.

Answers a question the numbers cannot: the 50-vehicle table puts ppo, baseline
and rtg-tbaseline within noise of each other at ~27.6 with episodes pinned to
the 40-step cap. Do they DRIVE differently, or do they just all survive to the
same clock? A clip settles it, a mean does not.

Design: this does NOT reimplement any estimator. It calls the repo's own
training functions in-process (`train_reinforce.train_one_mode`,
`train_batch.train`) so the policy is trained by exactly the code the table's
numbers came from, then records a greedy rollout of it.

Why in-process and not 'run the trainer, load its checkpoint': the trainers
DELETE their checkpoint when a run finishes (`checkpoint.remove(csv_path)` -
'a checkpoint exists only to survive an interruption'). A completed run
therefore leaves no policy behind, so the model object has to be captured
before the trainer returns.

Honesty rules:
  * each panel is labelled with its variant and episode budget, so a partially
    trained clip cannot be mistaken for a converged one;
  * greedy (argmax) rollouts, because a stochastic clip varies per viewing;
  * both panels share one evaluation seed, so the traffic is identical and the
    only difference is the policy.

Usage
-----
    python experiments/record_compare.py --left ppo --right vanilla \\
        --episodes 60 --vehicles 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym  # noqa: E402
import highway_env  # noqa: F401,E402  (registers highway-v0)
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.envs import env_config  # noqa: E402
from src.policy import PolicyNetwork  # noqa: E402
from src.variants import get  # noqa: E402

OUT_DIR = ROOT / "results" / "videos"
CONFIG_DIR = ROOT / "results" / "videos" / "_compare_cfg"
FPS = 8
EVAL_SEED = 1000

RENDER = {"screen_width": 900, "screen_height": 220}


def train_policy(mode: str, seed: int, episodes: int, vehicles: int) -> PolicyNetwork:
    """Train `mode` with the repo's own loop and return the policy object."""
    spec = get(mode)
    outdir = CONFIG_DIR / f"{mode}_s{seed}"
    outdir.mkdir(parents=True, exist_ok=True)

    if spec.min_batch > 1:
        # train_batch.train builds its own model internally; capture it by
        # wrapping torch's constructor is fragile, so instead read the policy
        # from the checkpoint it writes DURING training by checkpointing every
        # update and reading the last one before it is removed.
        from experiments import train_batch as tb

        captured = {}
        real_remove = tb.checkpoint.remove

        def spy_remove(csv_path: Path | str) -> None:
            # called at the end: grab the checkpoint before it is deleted
            try:
                state = torch.load(tb.checkpoint.checkpoint_path(csv_path),
                                   map_location="cpu", weights_only=False)
                captured["model"] = state["model"]
            except Exception as exc:                       # noqa: BLE001
                captured["error"] = f"{type(exc).__name__}: {exc}"
            return real_remove(csv_path)

        tb.checkpoint.remove = spy_remove
        try:
            tb.train(mode, seed, episodes, 0.99, 1e-3, 1e-2, 0.95, 4, 8,
                     vehicles=vehicles, outdir=outdir)
        finally:
            tb.checkpoint.remove = real_remove

        if "model" not in captured:
            raise SystemExit(f"could not capture {mode} policy: {captured.get('error')}")
        policy = PolicyNetwork(obs_dim=25, n_actions=5)
        policy.load_state_dict(captured["model"])
        policy.eval()
        return policy

    from experiments import train_reinforce as tr

    captured = {}
    real_remove = tr.checkpoint.remove

    def spy_remove(csv_path: Path | str) -> None:
        try:
            state = torch.load(tr.checkpoint.checkpoint_path(csv_path),
                               map_location="cpu", weights_only=False)
            captured["model"] = state["model"]
        except Exception as exc:                           # noqa: BLE001
            captured["error"] = f"{type(exc).__name__}: {exc}"
        return real_remove(csv_path)

    tr.checkpoint.remove = spy_remove
    try:
        tr.train_one_mode(mode, seed, episodes, 0.99, 1e-3, vehicles=vehicles,
                          outdir=outdir)
    finally:
        tr.checkpoint.remove = real_remove

    if "model" not in captured:
        raise SystemExit(f"could not capture {mode} policy: {captured.get('error')}")
    policy = PolicyNetwork(obs_dim=25, n_actions=5)
    policy.load_state_dict(captured["model"])
    policy.eval()
    return policy


def rollout_frames(policy: PolicyNetwork, vehicles: int, seed: int) -> list[np.ndarray]:
    """Greedy rollout on a rendering env, one frame per step."""
    cfg = {**env_config(vehicles), **RENDER}
    env = gym.make("highway-v0", render_mode="rgb_array", config=cfg)
    obs, _ = env.reset(seed=seed)
    frames, done = [], False
    while not done:
        x = torch.as_tensor(obs, dtype=torch.float32).flatten()
        with torch.no_grad():
            a = int(torch.argmax(policy(x)).item())
        obs, _r, term, trunc, _ = env.step(a)
        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))
        done = term or trunc
    env.close()
    return frames


def label(frame: np.ndarray, text: str) -> np.ndarray:
    """Caption bar above a frame, drawn with PIL (no font files needed)."""
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame)
    bar_h = 18
    out = Image.new("RGB", (img.width, img.height + bar_h), (255, 255, 255))
    ImageDraw.Draw(out).text((4, 3), text, fill=(0, 0, 0))
    out.paste(img, (0, bar_h))
    return np.asarray(out)


def side_by_side(a, b, la, lb):
    """Stack two labelled sequences, holding the shorter one's last frame."""
    n = max(len(a), len(b))
    out = []
    for i in range(n):
        fa = label(a[min(i, len(a) - 1)], la)
        fb = label(b[min(i, len(b) - 1)], lb)
        h = min(fa.shape[0], fb.shape[0])
        out.append(np.concatenate([fa[:h], fb[:h]], axis=1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", default="ppo")
    ap.add_argument("--right", default="vanilla")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--vehicles", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-seed", type=int, default=EVAL_SEED)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = args.out or f"{args.left}_vs_{args.right}_v{args.vehicles}.gif"

    print(f"[1/3] training {args.left}: {args.episodes} episodes at {args.vehicles} vehicles")
    pol_l = train_policy(args.left, args.seed, args.episodes, args.vehicles)
    print(f"[1/3] training {args.right}")
    pol_r = train_policy(args.right, args.seed, args.episodes, args.vehicles)

    print(f"[2/3] recording greedy rollouts, eval seed {args.eval_seed}")
    fr_l = rollout_frames(pol_l, args.vehicles, args.eval_seed)
    fr_r = rollout_frames(pol_r, args.vehicles, args.eval_seed)
    print(f"  {args.left}: {len(fr_l)} frames   {args.right}: {len(fr_r)} frames")

    print("[3/3] writing gif")
    combo = side_by_side(fr_l, fr_r,
                         f"{args.left}  ({args.episodes} ep)",
                         f"{args.right}  ({args.episodes} ep)")
    path = OUT_DIR / name
    imageio.mimsave(path, combo, fps=FPS)
    print(f"wrote {path.relative_to(ROOT)}  ({len(combo)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())