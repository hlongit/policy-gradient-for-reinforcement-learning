"""Guards on the sweep runner's resume/skip decisions.

These exist because each one was, at some point this repo's real behaviour and
each failure was silent: a run logged `failed` when a fresh start would have
worked, or a `failed` record overwrote the `ok` record of a finished run.

Every check here is filesystem-level, so most of it runs without torch. The two
checks that read a checkpoint need torch (the checkpoint is a torch.save dict),
and those are skipped with a printed reason when it is missing rather than
passing quietly.

Run: python tests/sweep_resume_guards.py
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

import sweep  # noqa: E402

try:
    import torch
    from src import checkpoint
except ImportError:                                   # noqa: BLE001
    torch = None
    checkpoint = None


def write_csv(path: Path, rows: int) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "return"])
        for i in range(rows):
            w.writerow([i, 0.0])


def spec_at(outdir: Path, *, trainer: str = "reinforce", variant: str = "vanilla",
            hyper: dict | None = None, epochs: int = 304,
            vehicles: int = 50) -> "sweep.RunSpec":
    return sweep.RunSpec(block="t1-seed", trainer=trainer, variant=variant,
                         seed=0, vehicles=vehicles, epochs=epochs,
                         hyper=hyper or {}, outdir=outdir)


def check_num_arg() -> bool:
    """An int hyperparameter must not crash command construction.

    `f"{5:g}"` raises ValueError, which used to kill the run before a trainer
    started, leaving a `failed` record and no stdout file to explain it.
    """
    ok = True
    for value, want in ((5, "5"), (0.9, "0.9"), (1e-3, "0.001"), (8, "8")):
        got = sweep.num_arg(value)
        good = got == want
        ok &= good
        print(f"  num_arg({value!r}) -> {got!r} (want {want!r}) "
              f"{'ok' if good else 'WRONG'}")

    d = Path(tempfile.mkdtemp(prefix="num_arg_"))
    try:
        for hyper in ({"batch": 8}, {"ppo_epochs": 4}, {"lr": 1e-3}):
            spec = spec_at(d, trainer="batch", variant="ppo", hyper=hyper)
            try:
                cmd = spec.command()
                joined = " ".join(cmd)
                good = all(isinstance(c, str) for c in cmd)
                print(f"  batch cmd with {hyper} -> built "
                      f"({'ok' if good else 'NON-STR ARG'})")
                ok &= good
                del joined
            except Exception as exc:                  # noqa: BLE001
                print(f"  batch cmd with {hyper} -> {type(exc).__name__}: {exc}")
                ok = False
    finally:
        shutil.rmtree(d, ignore_errors=True)
    return ok


def check_header_only_csv_cleans_checkpoint(tmp: Path) -> bool:
    """A header-only CSV plus a .ckpt must not leave the .ckpt behind.

    With the .ckpt left behind, the next attempt sees "resumable", passes
    --resume, and the trainer refuses it because there are no rows to truncate.
    That repeats on every run, because a failed run never cleans the .ckpt.
    """
    d = tmp / "header_only"
    d.mkdir()
    spec = spec_at(d)
    write_csv(spec.csv_path, 0)
    spec.checkpoint_path.write_bytes(b"not a real checkpoint")
    moved = sweep.set_aside_partial(spec)
    ok = (moved == "" and not spec.csv_path.exists()
          and not spec.checkpoint_path.exists())
    print(f"  set_aside -> {moved!r}; csv exists: {spec.csv_path.exists()}; "
          f"ckpt exists: {spec.checkpoint_path.exists()} "
          f"{'ok' if ok else 'LEAKED .ckpt'}")
    return ok


def check_stale_checkpoint_is_not_resumed(tmp: Path) -> bool:
    """A checkpoint from another configuration must not be resumed.

    Without this check the sweep passes --resume, the trainer exits with
    "checkpoint does not belong to this run", and the sweep logs `failed`,
    which then overwrites the `ok` record of a finished run in the status.
    """
    if torch is None or checkpoint is None:
        print("  SKIP: torch not installed, cannot write a real checkpoint")
        return True

    d = tmp / "stale"
    d.mkdir()
    spec = spec_at(d, variant="ppo", trainer="batch", hyper={"batch": 8},
                   epochs=64)
    write_csv(spec.csv_path, 4)
    checkpoint.save(spec.csv_path, {
        "variant": "ppo", "seed": 0, "episodes": 64, "vehicles": 20,
        "batch": 8, "gamma": 0.99, "lam": 0.95, "lr": 1e-3,
        "critic_lr": 1e-2, "ppo_epochs": 4, "next_update": 1,
    })
    why = spec.checkpoint_mismatch()
    ok = spec.can_resume() is False and "vehicles" in why
    print(f"  20-vehicle ckpt on a 50-vehicle run -> can_resume: "
          f"{spec.can_resume()}, reason: {why!r} {'ok' if ok else 'WRONG'}")

    # And the matching case must still resume, including the batch trainer's
    # "episodes" key, which is named differently from the REINFORCE "epochs".
    checkpoint.save(spec.csv_path, {
        "variant": "ppo", "seed": 0, "episodes": 64, "vehicles": 50,
        "batch": 8, "gamma": 0.99, "lam": 0.95, "lr": 1e-3,
        "critic_lr": 1e-2, "ppo_epochs": 4, "next_update": 1,
    })
    why2 = spec.checkpoint_mismatch()
    ok2 = spec.can_resume() is True and why2 == ""
    print(f"  matching 50-vehicle batch ckpt   -> can_resume: "
          f"{spec.can_resume()}, reason: {why2!r} {'ok' if ok2 else 'WRONG'}")
    return ok and ok2


def check_missing_key_is_a_mismatch(tmp: Path) -> bool:
    """config_matches must treat an absent key as a mismatch, not as a pass."""
    if torch is None or checkpoint is None:
        print("  SKIP: torch not installed")
        return True
    state = {"variant": "vanilla", "seed": 0, "vehicles": 50}
    absent = checkpoint.config_matches(state, {"vehicles": 50, "gamma": 0.99})
    present = checkpoint.config_matches(state, {"vehicles": 50})
    ok = bool(absent) and present == ""
    print(f"  absent gamma -> {absent!r}")
    print(f"  matching keys -> {present!r} {'ok' if ok else 'WRONG'}")
    return ok


def check_finished_run_drops_checkpoint(tmp: Path) -> bool:
    """A skipped (already complete) run must not keep a stray checkpoint."""
    d = tmp / "finished"
    d.mkdir()
    spec = spec_at(d)
    write_csv(spec.csv_path, spec.expected_rows)
    spec.checkpoint_path.write_bytes(b"stray")
    rec = sweep.run_one(spec)
    ok = rec["status"] == "skipped" and not spec.checkpoint_path.exists()
    print(f"  status {rec['status']}, ckpt exists: "
          f"{spec.checkpoint_path.exists()} {'ok' if ok else 'LEFT BEHIND'}")
    return ok


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="sweep_guards_"))
    # run_one writes an append-only log and a status snapshot next to the real
    # results, so point them at the temp dir: this test must not touch results/.
    old_root, old_machine = sweep.SWEEP_ROOT, sweep.MACHINE
    sweep.SWEEP_ROOT = tmp / "sweep"
    sweep.MACHINE = "guardtest"
    try:
        print("num_arg / command construction")
        results = [check_num_arg()]
        print("\nheader-only CSV cleanup")
        results.append(check_header_only_csv_cleans_checkpoint(tmp))
        print("\nstale checkpoint is not resumed")
        results.append(check_stale_checkpoint_is_not_resumed(tmp))
        print("\nmissing key in config_matches")
        results.append(check_missing_key_is_a_mismatch(tmp))
        print("\nfinished run drops its checkpoint")
        results.append(check_finished_run_drops_checkpoint(tmp))
    finally:
        sweep.SWEEP_ROOT, sweep.MACHINE = old_root, old_machine
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if all(results):
        print("PASS - resume/skip guards behave as documented")
        return 0
    print("FAIL - a guard is not doing what its docstring says")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())