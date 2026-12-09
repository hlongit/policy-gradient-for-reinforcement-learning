"""Per-run provenance: every run writes a JSON sidecar its CSV cannot carry.

Why this exists
---------------
A CSV of returns answers "how did it go" but not "what was it". Eight months
from now the only things distinguishing a 20-vehicle log from a 50-vehicle one,
or a run at gamma 0.95 from one at 0.99, would be which directory somebody
happened to leave the file in — and directories get reorganised. The result of
a sweep that runs unattended overnight is worthless if a run that crashed at
03:00 leaves nothing but a half-written CSV and no record of why.

So each run writes `{csv_stem}.json` next to its CSV with:

    what was asked for    variant, seed, epochs, vehicles, gamma, lr, lam, ...
    what it ran under     git revision + dirty flag, python, torch, numpy,
                          platform, the env vars that change behaviour
    how it ended          ok / failed / interrupted, the traceback, wall time

This is written in a `finally` block, so a CRASH also leaves a record. That is
the whole point: the sidecar for a failed run is more informative than the one
for a successful run.

What is deliberately NOT recorded
---------------------------------
No absolute machine paths beyond the repo root, no environment dump (it would
contain tokens), no timing that has to be trusted. `wall_seconds` is written to
answer "did this run differently the second time", not to plan with.

Usage
-----
    from src.runmeta import write_sidecar
    write_sidecar(csv_path, {"variant": "ppo", "seed": 0, "status": "ok"})
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

#: Environment variables that measurably change how a run behaves, so they
#: belong in the record. `KMP_DUPLICATE_LIB_OK` in particular: without it torch
#: refuses to start on this machine, and a run that had it set is not the same
#: run as one that did not.
TRACKED_ENV = (
    "KMP_DUPLICATE_LIB_OK",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PYTHONHASHSEED",
)


def git_revision() -> tuple[str, bool]:
    """(HEAD sha, whether the worktree had uncommitted changes).

    A dirty worktree is recorded rather than refused: during a sweep the
    manifest itself is usually uncommitted, and refusing would make the record
    impossible to produce precisely when it matters. But the flag has to be
    there, because a log from a dirty tree cannot be reproduced from the sha.
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )
        if head.returncode != 0:
            return "", False
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else False
        return head.stdout.strip(), dirty
    except (OSError, subprocess.SubprocessError):
        return "", False


def environment() -> dict[str, Any]:
    """The part of the environment a run's numbers depend on."""
    sha, dirty = git_revision()
    info: dict[str, Any] = {
        "git_head": sha,
        "git_dirty": dirty,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "env": {k: os.environ.get(k, "") for k in TRACKED_ENV},
    }
    # Imported lazily so that a caller which only wants the git sha (the sweep
    # does, before deciding what to run) does not pay torch's import cost.
    for mod, key in (("torch", "torch"), ("numpy", "numpy")):
        try:
            info[key] = __import__(mod).__version__
        except Exception:                      # noqa: BLE001 - record, don't fail
            info[key] = "unavailable"
    return info


def sidecar_path(csv_path: Path | str) -> Path:
    return Path(csv_path).with_suffix(".json")


def write_sidecar(csv_path: Path | str, payload: dict[str, Any]) -> Path:
    """Write `{csv_stem}.json` with `payload` plus the environment block.

    Never raises: failing to write the record must not turn a finished run into
    a failed one, and the caller is running this inside a `finally` where an
    exception would mask the original error.
    """
    path = sidecar_path(csv_path)
    try:
        body = dict(payload)
        body.setdefault("environment", environment())
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.part")
        tmp.write_text(json.dumps(body, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(path)          # atomic on the same filesystem: no half file
    except Exception:              # noqa: BLE001
        pass
    return path


def read_sidecar(csv_path: Path | str) -> dict[str, Any]:
    """The sidecar for a CSV, or {} when there is none (old logs have none)."""
    path = sidecar_path(csv_path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}