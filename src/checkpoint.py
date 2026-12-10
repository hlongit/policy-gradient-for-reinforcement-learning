"""Mid-run checkpoints, so a run survives the power going out.

Why this is possible at all here
-------------------------------
A mid-run resume normally means snapshotting the environment, which highway-env
cannot do: there is no way to serialise a road full of cars mid-episode. This
repo does not need to, because **every episode is re-seeded from a known seed**:

    train_reinforce.py : env.reset(seed=seed + epoch)
    train_batch.py     : env.reset(seed=seed + update * batch + i)

So the state at the START of episode k is fully determined by (config, k). The
only thing that must survive a crash is what the agent itself carries:

    model, optimizer, critic, critic optimizer, the running time-baseline,
    the index of the next episode, and the torch RNG state

and that is exactly what these files hold. Resume therefore continues at an
episode boundary with **the same action stream the interrupted run would have
produced** — which is what makes a resumed run still comparable to its siblings
in the same block. Without the RNG state a resume would silently become a
different run.

Why the RNG state is not optional
---------------------------------
Action sampling draws from the global torch RNG, and it is NOT re-seeded per
episode. So the action at episode k depends on every draw since episode 0. A
checkpoint that saved the weights but not the RNG position would resume from the
right policy but a different action stream: the log would look plausible, the
episode-0..k prefix would match, and only the results after the resume would
differ. That is the worst kind of bug to find, so it is handled here.

What is deliberately NOT saved
------------------------------
No environment state (impossible, and unnecessary — see above). No numpy RNG
(nothing in the training loop draws from it). No `git_head` enforcement on
resume: a checkpoint from an older commit is accepted, but the sidecar records
which commit made it, so a mixed-commit block is visible in the data rather than
silently plausible.

Atomic writes
-------------
Saved to `.part` then `replace()`d, so a power cut during the checkpoint write
leaves the previous good checkpoint rather than a truncated file that would fail
to load.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch

#: Bumped when the checkpoint layout changes, so an old file is rejected with a
#: message instead of loading the wrong keys into the wrong tensors.
CHECKPOINT_VERSION = 1


def checkpoint_path(csv_path: Path | str) -> Path:
    return Path(csv_path).with_suffix(".ckpt")


def save(csv_path: Path | str, payload: dict[str, Any]) -> Path:
    """Write the checkpoint atomically. `payload` must include torch RNG state."""
    path = checkpoint_path(csv_path)
    payload = dict(payload)
    payload["version"] = CHECKPOINT_VERSION
    payload.setdefault("rng_state", torch.get_rng_state())
    tmp = path.with_suffix(".ckpt.part")
    torch.save(payload, tmp)
    tmp.replace(path)          # atomic on one filesystem
    return path


def load(csv_path: Path | str) -> dict[str, Any] | None:
    """The checkpoint for a CSV, or None when there is none.

    `weights_only=False` is required because the payload holds a byte tensor
    (the RNG state) and plain python scalars; it is our own file, written by the
    function above, never a download.
    """
    path = checkpoint_path(csv_path)
    if not path.exists():
        return None
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:                       # noqa: BLE001 - corrupt file
        return None
    if state.get("version") != CHECKPOINT_VERSION:
        return None
    return state


def remove(csv_path: Path | str) -> None:
    """Delete the checkpoint of a run that has finished successfully."""
    path = checkpoint_path(csv_path)
    if path.exists():
        path.unlink()


def truncate_csv(csv_path: Path | str, header: list[str], keep: int) -> int:
    """Keep the header and the first `keep` data rows; return how many survived.

    Needed because the CSV is written one row per episode as it happens, so a
    crash leaves rows BEYOND the last checkpoint. Resuming from checkpoint k
    would then append a second copy of episodes k.. and the file would contain
    the same episode twice. Truncating first is what makes "resume" mean
    "continue" rather than "duplicate".

    Rewritten through a temp file so an interrupted truncate cannot leave half a
    CSV.
    """
    path = Path(csv_path)
    if not path.exists():
        return 0
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    body = rows[1:]
    kept = body[:keep]
    tmp = path.with_suffix(".csv.part")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(kept)
    tmp.replace(path)
    return len(kept)


def config_matches(state: dict[str, Any], expected: dict[str, Any]) -> str:
    """Empty string when the checkpoint belongs to this run, else why not.

    A checkpoint is only valid for the same variant, seed, difficulty, episode
    budget and learning rates. Resuming a 300-episode checkpoint into a
    200-episode request, or a 20-vehicle checkpoint into a 50-vehicle run, would
    produce a log that claims to be one thing and is another.
    """
    for key, want in expected.items():
        have = state.get(key)
        if have is None:
            # A key the checkpoint does not carry cannot be shown to match. For
            # a resume guard, "absent" has to mean "different", otherwise a
            # checkpoint written before a field existed passes the check that
            # exists to catch exactly that.
            return (f"{key} is missing from the checkpoint, which asks for "
                    f"{want!r}; it was written by a version that did not "
                    f"record it")
        if isinstance(want, float):
            if abs(float(have) - want) > 1e-12:
                return (f"{key} differs: checkpoint has {have!r}, this run "
                        f"asks for {want!r}")
        elif have != want:
            return (f"{key} differs: checkpoint has {have!r}, this run "
                    f"asks for {want!r}")
    return ""