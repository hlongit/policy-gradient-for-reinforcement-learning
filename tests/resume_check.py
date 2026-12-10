"""Prove that a resumed run is bit-identical to an uninterrupted one.

This is the whole claim of src/checkpoint.py, so it is tested rather than
argued. The test builds two runs that must agree row for row:

    A  train to the end in one process
    B  train, die at episode K (an exception raised inside the loop, which is
       what a power cut or a killed process looks like to the code that
       survives it), then resume from the checkpoint at K and finish

If the RNG state, the Adam moments, the time-baseline accumulator or the CSV
truncation were wrong, B would diverge from A somewhere after K. Row-for-row
equality is a very sharp test: the sampled action at every step must match, so a
single wrong bit anywhere shows up immediately.

Run: python tests/resume_check.py
"""

from __future__ import annotations

import csv
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import torch  # noqa: E402

import train_batch  # noqa: E402
import train_reinforce  # noqa: E402

EPISODES = 12          # episode-level: 12 is above one checkpoint interval
DIE_AT = 7             # ...and the death is mid-interval, not on a checkpoint
CHECKPOINT_EVERY = 3

UPDATES = 6            # batch-level: 6 updates
BATCH = 8              # every batch variant has min_batch 8; a smaller value
                       # is raised to 8 by train(), so the test must use 8
BATCH_DIE_AT = 3


def read_rows(path: Path) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def die_after(call_limit: int, original):
    """Wrap a collect_* function so the (call_limit+1)-th call raises."""
    state = {"n": 0}

    def wrapper(*a, **k):
        if state["n"] >= call_limit:
            raise RuntimeError("simulated power cut")
        state["n"] += 1
        return original(*a, **k)

    return wrapper


def check_reinforce(tmp: Path) -> bool:
    print("episode-level (train_reinforce, rtg-tbaseline)")
    straight = tmp / "straight"
    interrupted = tmp / "interrupted"

    train_reinforce.train_one_mode(
        "rtg-tbaseline", 0, EPISODES, 0.99, 1e-3,
        vehicles=20, outdir=straight, checkpoint_every=CHECKPOINT_EVERY,
    )

    original = train_reinforce.collect_trajectory
    train_reinforce.collect_trajectory = die_after(DIE_AT, original)
    died = False
    try:
        train_reinforce.train_one_mode(
            "rtg-tbaseline", 0, EPISODES, 0.99, 1e-3,
            vehicles=20, outdir=interrupted, checkpoint_every=CHECKPOINT_EVERY,
        )
    except RuntimeError as exc:
        died = "power cut" in str(exc)
    finally:
        train_reinforce.collect_trajectory = original

    if not died:
        print("  FAIL: the run did not actually die")
        return False

    ckpt = interrupted / "reinforce_0_rtg-tbaseline.ckpt"
    rows_before = len(read_rows(interrupted / "reinforce_0_rtg-tbaseline.csv")) - 1
    print(f"  died after {rows_before} rows; checkpoint present: {ckpt.exists()}")
    if not ckpt.exists():
        print("  FAIL: no checkpoint to resume from")
        return False

    # The checkpoint is at episode 6 (every 3), while the CSV holds 7 rows. The
    # resume must truncate that extra row, or episode 6 would be logged twice.
    train_reinforce.train_one_mode(
        "rtg-tbaseline", 0, EPISODES, 0.99, 1e-3,
        vehicles=20, outdir=interrupted, checkpoint_every=CHECKPOINT_EVERY,
        resume=True,
    )

    a = read_rows(straight / "reinforce_0_rtg-tbaseline.csv")
    b = read_rows(interrupted / "reinforce_0_rtg-tbaseline.csv")
    same = a == b
    print(f"  rows: straight {len(a)-1}, resumed {len(b)-1}")
    if not same:
        for i, (ra, rb) in enumerate(zip(a, b)):
            if ra != rb:
                print(f"  first difference at row {i}:\n    straight {ra}\n"
                      f"    resumed  {rb}")
                break
        if len(a) != len(b):
            print(f"  row count differs by {abs(len(a)-len(b))}")
    print(f"  identical: {same}")
    return same


def check_batch(tmp: Path) -> bool:
    print(f"batch-level (train_batch, a2c-gae, batch {BATCH})")
    straight = tmp / "b_straight"
    interrupted = tmp / "b_interrupted"

    train_batch.train(
        "a2c-gae", 0, UPDATES * BATCH, 0.99, 1e-3, 1e-2, 0.95, 4, BATCH,
        vehicles=20, outdir=straight, checkpoint_every=2,
    )

    original = train_batch.collect_episodes
    train_batch.collect_episodes = die_after(BATCH_DIE_AT, original)
    died = False
    try:
        train_batch.train(
            "a2c-gae", 0, UPDATES * BATCH, 0.99, 1e-3, 1e-2, 0.95, 4, BATCH,
            vehicles=20, outdir=interrupted, checkpoint_every=2,
        )
    except RuntimeError as exc:
        died = "power cut" in str(exc)
    finally:
        train_batch.collect_episodes = original

    if not died:
        print("  FAIL: the run did not actually die")
        return False

    csv_in = interrupted / "batch_0_a2c-gae.csv"
    rows_before = len(read_rows(csv_in)) - 1
    print(f"  died after {rows_before} updates; resuming")

    train_batch.train(
        "a2c-gae", 0, UPDATES * BATCH, 0.99, 1e-3, 1e-2, 0.95, 4, BATCH,
        vehicles=20, outdir=interrupted, checkpoint_every=2, resume=True,
    )

    a = read_rows(straight / "batch_0_a2c-gae.csv")
    b = read_rows(csv_in)
    same = a == b
    print(f"  rows: straight {len(a)-1}, resumed {len(b)-1}; identical: {same}")
    if not same:
        for i, (ra, rb) in enumerate(zip(a, b)):
            if ra != rb:
                print(f"  first difference at row {i}:\n    straight {ra}\n"
                      f"    resumed  {rb}")
                break
    return same


def check_config_guard(tmp: Path) -> bool:
    print("config guard (a checkpoint must not be resumed into another run)")
    d = tmp / "guard"
    train_reinforce.train_one_mode(
        "rtg", 0, 6, 0.99, 1e-3, vehicles=20, outdir=d,
        checkpoint_every=3,
    )
    # train_one_mode deletes the checkpoint on success, so make one by hand.
    from src import checkpoint
    csv_path = d / "reinforce_0_rtg.csv"
    checkpoint.save(csv_path, {
        "variant": "rtg", "seed": 0, "epochs": 6, "vehicles": 20,
        "gamma": 0.99, "lr": 1e-3, "critic_lr": 1e-2, "next_epoch": 3,
    })
    state = checkpoint.load(csv_path)
    bad = checkpoint.config_matches(state, {"vehicles": 50})
    ok = checkpoint.config_matches(state, {"vehicles": 20})
    print(f"  mismatched vehicles -> {bad!r}")
    print(f"  matching vehicles   -> {ok!r}")
    return bool(bad) and not ok


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="resume_check_"))
    try:
        results = [
            check_reinforce(tmp),
            check_batch(tmp),
            check_config_guard(tmp),
        ]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if all(results):
        print("PASS — a resumed run reproduces the uninterrupted run row for row")
        return 0
    print("FAIL — resume is not exact; the log of a resumed run is not the log "
          "of the run it claims to be")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())