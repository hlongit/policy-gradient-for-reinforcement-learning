"""Readers that normalise the two log formats into one shape.

Two files now exist in `results/logs/`:

    reinforce_{seed}_{mode}.csv   one row per EPISODE   (train_reinforce.py)
    batch_{seed}_{mode}.csv       one row per UPDATE    (train_batch.py)

They answer the same question ("how did the return evolve?") at different
sampling densities, and plotting them without normalising would silently mix
an x axis measured in episodes with one measured in updates. Worse, the return
columns have different names (`total_return` vs `mean_return`) and different
meanings (one episode vs the mean of the batch), so a naive concat would put
two different quantities on one line.

`load_run` returns a common record with an explicit `unit` field, so every
caller has to decide what it is doing with a per-update series instead of
finding out later.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "results" / "logs"


@dataclass
class Run:
    """One (seed, variant) run in a format-independent shape."""

    mode: str
    seed: int
    unit: str                      # "episode" or "update"
    x: np.ndarray                  # episode index or update index
    ret: np.ndarray                # return (episode) or mean return (batch)
    steps: np.ndarray = field(default_factory=lambda: np.array([]))
    grad_norm: np.ndarray = field(default_factory=lambda: np.array([]))
    critic_loss: np.ndarray = field(default_factory=lambda: np.array([]))
    path: Path | None = None
    #: Traffic volume this run was on, or 0 when the log predates the column.
    #: Two runs at different `vehicles` are two different TASKS and must not be
    #: averaged together; a caller that pools seeds should assert they agree.
    vehicles: int = 0

    @property
    def n(self) -> int:
        return len(self.ret)

    def __bool__(self) -> bool:
        return self.n > 0


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _floats(rows, key) -> np.ndarray:
    out = []
    for r in rows:
        raw = r.get(key, "")
        if raw not in ("", None):
            try:
                out.append(float(raw))
            except ValueError:
                pass
    return np.asarray(out, dtype=float)


def _vehicles(rows) -> int:
    """The traffic volume a log was produced at, 0 when the column is absent.

    Absent is not an error: every log written before this column existed was
    produced at 20 vehicles (that was the only value the trainer could use), so
    the caller wanting a real answer for an old log reads `LEGACY_VEHICLES`.
    Reporting 0 rather than guessing 20 keeps "unknown" distinguishable.
    """
    for r in rows:
        raw = r.get("vehicles", "")
        if raw not in ("", None):
            try:
                return int(float(raw))
            except ValueError:
                return 0
    return 0


def load_run(seed: int, mode: str, log_dir: Path | None = None) -> Run:
    """Load either log format for (seed, mode). Empty Run when neither exists.

    The per-episode file wins when both exist, because it is the more detailed
    one; a batch run never writes a per-episode file, so in practice only one
    of the two is ever present.
    """
    log_dir = log_dir or LOG_DIR

    ep_path = log_dir / f"reinforce_{seed}_{mode}.csv"
    if ep_path.exists():
        rows = _read_csv(ep_path)
        return Run(
            mode=mode, seed=seed, unit="episode",
            x=_floats(rows, "episode"),
            ret=_floats(rows, "total_return"),
            steps=_floats(rows, "steps"),
            grad_norm=_floats(rows, "grad_norm"),
            critic_loss=_floats(rows, "critic_loss"),
            path=ep_path,
            vehicles=_vehicles(rows),
        )

    up_path = log_dir / f"batch_{seed}_{mode}.csv"
    if up_path.exists():
        rows = _read_csv(up_path)
        return Run(
            mode=mode, seed=seed, unit="update",
            x=_floats(rows, "update"),
            ret=_floats(rows, "mean_return"),
            steps=_floats(rows, "mean_steps"),
            grad_norm=_floats(rows, "grad_norm"),
            critic_loss=_floats(rows, "critic_loss"),
            path=up_path,
            vehicles=_vehicles(rows),
        )

    return Run(mode=mode, seed=seed, unit="episode",
               x=np.array([]), ret=np.array([]))


def discover_seeds(modes=(), log_dir: Path | None = None) -> list[int]:
    """Every seed that has a log for at least one of `modes` (or any mode)."""
    log_dir = log_dir or LOG_DIR
    seeds: set[int] = set()
    for p in log_dir.glob("*.csv"):
        parts = p.stem.split("_")
        if len(parts) < 3:
            continue
        if parts[0] not in ("reinforce", "batch") or not parts[1].isdigit():
            continue
        if modes and parts[2] not in modes:
            continue
        seeds.add(int(parts[1]))
    return sorted(seeds)


def stack_runs(seeds, mode: str, attribute: str = "ret",
               log_dir: Path | None = None, unit: str | None = None):
    """Return (x, matrix) over seeds, truncated to the shortest run.

    `unit` filters which log format is acceptable. Plotting a per-update series
    on the same axis as per-episode ones is the mistake this parameter exists
    to prevent: pass unit="episode" when the figure's x axis says Episode.

    Raises when the seeds disagree about `vehicles_count`. Stacking a 20-vehicle
    run next to a 50-vehicle one and taking a mean across them produces a
    number that describes neither task, and it would look perfectly normal on
    the plot. Logs written before the column existed read as 0; those are
    allowed through with a warning because they were all 20 vehicles, but a
    zero mixed with a real value is exactly the case where nobody can tell.
    """
    runs = [load_run(s, mode, log_dir) for s in seeds]
    runs = [r for r in runs
            if r.ret.size and getattr(r, attribute).size
            and (unit is None or r.unit == unit)]
    if not runs:
        return None, None

    levels = {r.vehicles for r in runs if r.vehicles}
    has_legacy = any(r.vehicles == 0 for r in runs)
    if len(levels) > 1 or (levels and has_legacy):
        raise ValueError(
            f"{mode}: seeds {seeds} are not on the same task "
            f"(vehicles = {[r.vehicles for r in runs]}). Averaging across "
            f"difficulty levels produces a number that describes neither; "
            f"filter the seeds, or re-run the mismatched ones."
        )
    if has_legacy:
        print(f"  note: {mode} includes {sum(r.vehicles == 0 for r in runs)} "
              f"log(s) with no `vehicles` column (written before it existed; "
              f"those runs were all at 20)")

    n = min(r.n for r in runs)
    if n == 0:
        return None, None
    mat = np.vstack([getattr(r, attribute)[:n] for r in runs])
    x = runs[0].x[:n]
    return x, mat