"""Unattended sweep runner: expand a manifest into runs, execute, log every one.

What this is for
----------------
The reports' numbers come from a matrix of runs (several variants x several
seeds x several difficulties), not from one command. Running that matrix by
hand has three failure modes, and this script exists for all three:

1. **A crash at 03:00 erases the night.** Every run is a fresh subprocess whose
   stdout is captured to a file, and a run's outcome is appended to
   `sweep_log.jsonl` the moment it finishes. One hung process cannot take the
   batch with it.

2. **A finished run silently gets redone, or a good log gets overwritten.** A
   run is skipped when its CSV already has the expected number of rows. A run
   whose CSV is SHORT is a crashed run: its partial log is moved aside
   (`*.partial-<stamp>.csv`, never deleted) and the run is retried into a clean
   file. `--overwrite` is therefore never passed on a path that holds a
   complete log.

3. **Nobody can tell afterwards what was actually run.** `sweep_log.jsonl` is
   append-only, so it survives a crash mid-write of anything else;
   `sweep_status.json` is a rewritten snapshot for reading; and each trainer
   additionally writes a per-run JSON sidecar next to its CSV
   (src/runmeta.py) carrying the git revision, the environment flags, and — for
   a failure — the traceback.

Design
------
    manifest (JSON)  ->  run specs (deterministic expansion)
                     ->  subprocess per spec, `--workers` at a time
                     ->  {outdir}/reinforce_{seed}_{mode}.csv  (+ .json sidecar)
                     ->  {outdir}/stdout_{seed}_{mode}.txt
                     ->  sweep_log.jsonl, sweep_status.json

`--dry-run` prints the commands without running anything, which is the right
way to check a manifest before trusting it with a night.

Usage
-----
    python experiments/sweep.py --dry-run
    python experiments/sweep.py --blocks t2-difficulty t4-variance --workers 4
    python experiments/sweep.py --status
    python experiments/sweep.py --blocks t1-seed --limit 2      # smoke test

Notes on threads
----------------
Each worker subprocess gets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
Measured on this machine: a single run costs ~1.03 s/episode, while the same
runs launched concurrently without that pin cost ~11.5 s/episode each -- the
workers were oversubscribing the BLAS thread pool rather than doing more work
in parallel. With the pin, N workers cost roughly N x, which is what makes
`--workers` meaningful at all. `KMP_DUPLICATE_LIB_OK=TRUE` is required for
torch to start here at all (it ships a conflicting OpenMP runtime); the trainer
records it in its sidecar so a log produced without it cannot be mistaken for
one produced with it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs import DEFAULT_VEHICLES  # noqa: E402
from src.runmeta import git_revision  # noqa: E402
from src.variants import VARIANTS, get as get_variant  # noqa: E402

MANIFEST = ROOT / "experiments" / "sweep_manifest.json"
SWEEP_ROOT = ROOT / "results" / "sweep"

#: Trainers this runner knows how to drive.
TRAINERS = ("reinforce", "batch", "variance")

#: Variants each trainer can actually run. `vanilla-doc-b8`, `a2c-gae` and
#: `ppo` need a batch per update; the other five are defined one episode per
#: update. Validated here rather than discovered as an exit code at 04:00.
REINFORCE_MODES = tuple(k for k, v in VARIANTS.items() if v.min_batch == 1)
BATCH_MODES = ("vanilla-doc-b8", "a2c-gae", "ppo")

ERR_RE = re.compile(r"(Traceback \(most recent call last\)|\b\w*Error\b)")


# ------------------------------------------------------------------ manifest
@dataclass
class RunSpec:
    """One (block, variant, seed, difficulty, hyper) run, fully resolved."""

    block: str
    trainer: str
    variant: str
    seed: int
    vehicles: int
    epochs: int
    hyper: dict = field(default_factory=dict)
    n_traj: int = 0                 # variance trainer only
    outdir: Path = Path()
    note: str = ""

    @property
    def cfg_slug(self) -> str:
        return cfg_slug(self.hyper)

    @property
    def csv_path(self) -> Path:
        stem = ("batch" if self.trainer == "batch" else "reinforce")
        return self.outdir / f"{stem}_{self.seed}_{self.variant}.csv"

    @property
    def variance_json(self) -> Path:
        return self.outdir / "variance_stats.json"

    @property
    def expected_rows(self) -> int:
        """Rows the log must have for the run to count as finished."""
        if self.trainer == "batch":
            spec = get_variant(self.variant)
            batch = max(self.hyper.get("batch", 8), spec.min_batch)
            return max(1, self.epochs // batch)
        if self.trainer == "variance":
            return 1
        return self.epochs

    @property
    def output_path(self) -> Path:
        return self.variance_json if self.trainer == "variance" else self.csv_path

    def command(self) -> list[str]:
        py = sys.executable
        note = self.note or f"sweep/{self.block}/{self.cfg_slug}"
        if self.trainer == "reinforce":
            cmd = [py, str(ROOT / "experiments" / "train_reinforce.py"),
                   "--mode", self.variant, "--seed", str(self.seed),
                   "--epochs", str(self.epochs),
                   "--vehicles", str(self.vehicles),
                   "--outdir", str(self.outdir), "--note", note]
            for k in ("gamma", "lr", "critic_lr"):
                if k in self.hyper:
                    cmd += [f"--{k.replace('_', '-')}", f"{self.hyper[k]:g}"]
            return cmd
        if self.trainer == "batch":
            cmd = [py, str(ROOT / "experiments" / "train_batch.py"),
                   "--mode", self.variant, "--seed", str(self.seed),
                   "--episodes", str(self.epochs),
                   "--vehicles", str(self.vehicles),
                   "--outdir", str(self.outdir), "--note", note]
            for k in ("gamma", "lam", "lr", "critic_lr", "ppo_epochs", "batch"):
                if k in self.hyper:
                    cmd += [f"--{k.replace('_', '-')}", f"{self.hyper[k]:g}"]
            return cmd
        return [py, str(ROOT / "experiments" / "measure_variance.py"),
                "--n", str(self.n_traj), "--epochs", str(self.epochs),
                "--seed", str(self.seed),
                "--vehicles", str(self.vehicles),
                "--outdir", str(self.outdir)]


def load_manifest(path: Path = MANIFEST) -> dict:
    if not path.exists():
        raise SystemExit(f"no manifest at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class DeferredBlock(Exception):
    """A block whose inputs do not exist yet (it ranks a block that has not run).

    Raised rather than skipped silently: a block that quietly produced zero runs
    looks exactly like a block that was never written, and a manifest with a
    typo in a block name would then spend a night doing nothing without saying
    so.
    """


def slugs_of(block: dict) -> list[str]:
    """Variants for a block, resolving `variants_from` against a finished block."""
    if "variants" in block:
        return list(block["variants"])
    source = block.get("variants_from")
    if not source:
        raise SystemExit(f"block {block.get('name')!r} names neither variants "
                         f"nor variants_from")
    # Slow, but run at expansion time on purpose: resolving the top-2 requires
    # the logs of the block being ranked, and a wrong guess is a whole matrix
    # spent on the wrong two variants.
    from src.logs import load_run
    rank_dir = Path(block["rank_logdir"])
    stats = []
    for key in VARIANTS:
        tail = []
        for seed in block.get("rank_seeds", []):
            run = load_run(seed, key, rank_dir)
            if run:
                tail.append(float(run.ret[-50:].mean()))
        if tail:
            stats.append((sum(tail) / len(tail), key))
    if not stats:
        raise DeferredBlock(
            f"{block['name']}: ranks {source!r} but no usable logs were found "
            f"in {rank_dir}")
    stats.sort(reverse=True)
    top_n = block.get("top_n", 2)
    print(f"  {block['name']} ranked {source}: " +
          ", ".join(f"{k} {v:.2f}" for v, k in stats))
    return [k for _, k in stats[:top_n]]


def cfg_slug(hyper: dict) -> str:
    """A filesystem-safe name for a hyperparameter combination.

    Values are printed with `%g` so 1e-3 becomes `0.001` rather than
    `0.0010000000000000002`; the dot becomes `p` so the string survives a
    directory name on every platform. An empty combination is `base`, which is
    what every non-swept block uses.
    """
    if not hyper:
        return "base"
    parts = []
    for key in sorted(hyper):
        val = hyper[key]
        txt = f"{val:g}" if isinstance(val, (int, float)) else str(val)
        parts.append(f"{key.replace('_', '')}{txt}".replace(".", "p"))
    return "-".join(parts)


def expand(manifest: dict,
           blocks: list[str] | None = None) -> tuple[list[RunSpec], list[str]]:
    """Manifest -> (flat deterministic list of runs, deferred-block reasons).

    Hyperparameter combinations are declared per block and are either

        "hyper":            [ {...}, {...} ]   applied to EVERY variant
        "hyper_by_family":  {batch: [...], reinforce: [...]}
        "hyper_by_variant": {variant: [...]}   highest precedence

    `hyper_by_family` exists because the same knob means different things in
    different families: `lam` is GAE's λ for a2c-gae/ppo and does nothing for
    rtg-tbaseline, whose natural third axis is γ. Pretending one grid fits both
    would produce a table whose columns mean nothing. A block that ranks its
    variants from a finished block cannot name them at authoring time, so
    per-family is what makes that block expressible.

    `vehicles` may be a single int or a list; a list runs the block once per
    difficulty level, which is what the difficulty block is.
    """
    specs: list[RunSpec] = []
    deferred: list[str] = []
    for block in manifest["blocks"]:
        name = block["name"]
        if blocks and name not in blocks:
            continue
        declared = block.get("trainer", "auto")
        if declared not in TRAINERS + ("auto",):
            raise SystemExit(f"block {name!r}: unknown trainer {declared!r}")

        trainer_hint = declared
        try:
            if trainer_hint == "variance":
                # measure_variance.py produces ONE table covering every
                # offline-measurable variant from one frozen policy. The seed is
                # the only thing that varies here, so a "variant" would be a
                # fiction; the table already contains all of them.
                variants = ["all"]
            else:
                variants = slugs_of(block)
        except DeferredBlock as exc:
            deferred.append(str(exc))
            continue

        vehicles_list = block.get("vehicles", DEFAULT_VEHICLES)
        if isinstance(vehicles_list, int):
            vehicles_list = [vehicles_list]
        epochs = int(block.get("epochs", 300))
        n_traj = int(block.get("n", 500))
        per_variant = block.get("hyper_by_variant", {})
        per_family = block.get("hyper_by_family", {})
        shared = block.get("hyper")

        for vehicles in vehicles_list:
            for variant in variants:
                # The trainer follows from the variant, not from the block. A
                # hyperparameter sweep whose top-2 happens to be one one-episode
                # variant and one batch variant is the likely outcome here, and
                # forcing a single trainer per block would make that block
                # impossible to express.
                if trainer_hint == "auto":
                    trainer = ("batch" if variant in BATCH_MODES else "reinforce")
                else:
                    trainer = trainer_hint
                if trainer == "reinforce" and variant not in REINFORCE_MODES:
                    raise SystemExit(
                        f"block {name!r}: {variant} needs min_batch "
                        f"{get_variant(variant).min_batch}; use the batch trainer")
                if trainer == "batch" and variant not in BATCH_MODES:
                    raise SystemExit(
                        f"block {name!r}: {variant} is a one-episode variant; "
                        f"the batch trainer takes {BATCH_MODES}")

                combos = (per_variant.get(variant)
                          or per_family.get(trainer)
                          or shared or [{}])
                for hyper in combos:
                    hyper = dict(hyper)
                    outdir = SWEEP_ROOT / name / f"v{vehicles}" / cfg_slug(hyper)
                    for seed in block["seeds"]:
                        specs.append(RunSpec(
                            block=name, trainer=trainer, variant=variant,
                            seed=int(seed), vehicles=int(vehicles),
                            epochs=epochs, hyper=hyper, n_traj=n_traj,
                            # A variance table is one JSON with a fixed
                            # filename, so three seeds in one directory would
                            # overwrite each other and leave one table claiming
                            # to be three.
                            outdir=(outdir / f"seed{seed}"
                                    if trainer == "variance" else outdir),
                            note=block.get("note", ""),
                        ))
    return specs, deferred


# --------------------------------------------------------------------- state
def rows_in(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def produced_rows(spec: RunSpec) -> int:
    """How much output a run has on disk, in its own unit."""
    if spec.trainer == "variance":
        return 1 if spec.variance_json.exists() else 0
    return rows_in(spec.csv_path)


def already_done(spec: RunSpec) -> bool:
    if spec.trainer == "variance":
        if not spec.variance_json.exists():
            return False
        try:
            body = json.loads(spec.variance_json.read_text(encoding="utf-8"))
        except Exception:                            # noqa: BLE001
            return False
        # A table produced at a different difficulty describes a different task.
        return int(body.get("vehicles", -1)) == spec.vehicles
    return rows_in(spec.csv_path) >= spec.expected_rows


def set_aside_partial(spec: RunSpec) -> str:
    """Move a short log aside instead of deleting or overwriting it.

    A crashed run's partial CSV is still evidence: it says how far the run got
    and what the returns were up to then. Deleting it destroys that; passing
    `--overwrite` destroys it too. Renaming keeps both the data and a clean
    target for the retry.

    A variance run has no CSV; its partial artifact is the JSON, and it is only
    ever written at the very end, so there is nothing half-finished to preserve
    — an existing JSON there means the previous run is complete (the caller
    checks that first).
    """
    if spec.trainer == "variance":
        return ""

    path = spec.csv_path
    if not path.exists():
        return ""
    if rows_in(path) == 0:
        path.unlink()
        return ""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = path.with_name(f"{path.stem}.partial-{stamp}.csv")
    shutil.move(str(path), str(dest))
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        shutil.move(str(sidecar), str(dest.with_suffix(".json")))
    return dest.name


def append_log(record: dict) -> None:
    """Append-only, one JSON object per line. Never rewritten, so a crash while
    writing the snapshot cannot lose the history of what already ran."""
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    with open(SWEEP_ROOT / "sweep_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def write_status() -> None:
    """A rewritten snapshot for reading. Built from the append-only log, so it
    can be regenerated after a crash and cannot disagree with the history."""
    path = SWEEP_ROOT / "sweep_log.jsonl"
    runs: dict[str, dict] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue          # a torn last line from a kill -9
                runs[rec["run_id"]] = rec
    body = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": dict(zip(("head", "dirty"), git_revision())),
        "counts": {},
        "runs": sorted(runs.values(), key=lambda r: (r["block"], r["variant"],
                                                    r["seed"], r["cfg"])),
    }
    for rec in body["runs"]:
        body["counts"][rec["status"]] = body["counts"].get(rec["status"], 0) + 1
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = SWEEP_ROOT / "sweep_status.json.part"
    tmp.write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(SWEEP_ROOT / "sweep_status.json")


# ----------------------------------------------------------------- execute
def worker_env() -> dict:
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"     # torch fails to start without it
    env["OMP_NUM_THREADS"] = "1"             # measured: see module docstring
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "0"
    # Trainers and tests print labels that are not in cp1252 (Δθ, ‖∇‖, −). With
    # an unattended run the console codepage is whatever the shell happened to
    # have, and a UnicodeEncodeError in a print() kills a finished run at 90%.
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def run_one(spec: RunSpec, timeout: float = 0.0) -> dict:
    """Execute one run. Returns a record; never raises."""
    run_id = f"{spec.block}|{spec.variant}|{spec.seed}|{spec.cfg_slug}|v{spec.vehicles}"
    rec = {
        "run_id": run_id, "block": spec.block, "trainer": spec.trainer,
        "variant": spec.variant, "seed": spec.seed, "vehicles": spec.vehicles,
        "epochs": spec.epochs, "cfg": spec.cfg_slug, "hyper": spec.hyper,
        "outdir": str(spec.outdir), "expected_rows": spec.expected_rows,
        "command": spec.command(),
    }

    if already_done(spec):
        rec.update(status="skipped", rows=produced_rows(spec),
                   wall_seconds=0.0, note="already complete on disk")
        append_log(rec)
        return rec

    moved = set_aside_partial(spec)
    rec["set_aside"] = moved
    spec.outdir.mkdir(parents=True, exist_ok=True)
    stdout_path = spec.outdir / f"stdout_{spec.seed}_{spec.variant}.txt"

    t0 = time.time()
    rec["started_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with open(stdout_path, "w", encoding="utf-8") as out:
            proc = subprocess.run(
                spec.command(), cwd=str(ROOT), stdout=out,
                stderr=subprocess.STDOUT, text=True, env=worker_env(),
                timeout=timeout or None,
            )
        rc = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        rc, timed_out = -1, True
    rec["wall_seconds"] = round(time.time() - t0, 1)
    rec["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rec["returncode"] = rc
    rec["stdout_file"] = str(stdout_path)

    # A run that exits 0 but logged too little is still a failed run: the whole
    # point of the row check is that it is the log, not the exit code, that a
    # later analysis will read.
    produced = produced_rows(spec)
    rec["rows"] = produced
    ok = (not timed_out) and rc == 0 and produced >= spec.expected_rows
    rec["status"] = "timeout" if timed_out else ("ok" if ok else "failed")
    if not ok:
        try:
            tail = stdout_path.read_text(encoding="utf-8",
                                         errors="replace").strip().splitlines()
        except OSError:
            tail = []
        hits = [ln for ln in tail if ERR_RE.search(ln)]
        rec["error_hint"] = (hits or tail)[-6:]
    append_log(rec)
    return rec


def fmt(rec: dict) -> str:
    mark = {"ok": "ok  ", "skipped": "skip", "failed": "FAIL",
            "timeout": "TIME"}.get(rec["status"], rec["status"][:4])
    return (f"[{mark}] {rec['block']:<14} {rec['variant']:<16} "
            f"seed={rec['seed']} v={rec['vehicles']:<3} cfg={rec['cfg']:<18} "
            f"{rec.get('rows', 0):>4}/{rec['expected_rows']:<4} rows  "
            f"{rec.get('wall_seconds', 0):>7.1f}s")


def print_status() -> int:
    path = SWEEP_ROOT / "sweep_log.jsonl"
    if not path.exists():
        print(f"nothing has run yet ({path} does not exist)")
        return 1
    write_status()
    body = json.loads((SWEEP_ROOT / "sweep_status.json").read_text(encoding="utf-8"))
    print(f"status as of {body['generated_at']}\n")
    print("  counts: " + ", ".join(f"{k}={v}" for k, v in sorted(body["counts"].items())))
    print()
    for rec in body["runs"]:
        print(fmt(rec))
    bad = [r for r in body["runs"] if r["status"] in ("failed", "timeout")]
    if bad:
        print(f"\n{len(bad)} run(s) did not finish:")
        for rec in bad:
            print(f"\n  {rec['run_id']}")
            for line in rec.get("error_hint", []):
                print("    " + line)
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--blocks", nargs="+", default=None,
                    help="only these block names (default: the manifest's "
                         "'default_blocks')")
    ap.add_argument("--all", action="store_true",
                    help="every block, including ones the manifest does not "
                         "enable by default")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent run subprocesses; each gets one BLAS "
                         "thread (see the module docstring)")
    ap.add_argument("--timeout", type=float, default=0.0,
                    help="per-run wall-clock limit in seconds; 0 = none. A "
                         "run that exceeds it is killed and logged as timeout")
    ap.add_argument("--limit", type=int, default=0,
                    help="stop after N runs — for a smoke test")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the resolved command per run and stop")
    ap.add_argument("--status", action="store_true",
                    help="print what has run so far and stop")
    args = ap.parse_args()

    if args.status:
        return print_status()

    manifest = load_manifest(Path(args.manifest))
    blocks = args.blocks
    if blocks is None and not args.all:
        blocks = manifest.get("default_blocks")

    specs, deferred = expand(manifest, blocks)
    for reason in deferred:
        print(f"  DEFERRED  {reason}")
    if not specs:
        print("no runs matched"
              + ("; see the deferred blocks above" if deferred else ""))
        return 1

    if args.dry_run:
        n_blocks = len({s.block for s in specs})
        n_levels = len({s.vehicles for s in specs})
        print(f"{len(specs)} runs ({n_blocks} blocks, "
              f"{n_levels} difficulty level(s))\n")
        for spec in specs:
            print("  " + " ".join(spec.command()))
        return 0

    def rel(p: Path) -> str:
        try:
            return str(p.relative_to(ROOT))
        except ValueError:
            return str(p)

    print(f"{len(specs)} runs, {args.workers} worker(s), "
          f"root={rel(SWEEP_ROOT)}")
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    write_status()

    todo = specs[:args.limit] if args.limit else specs
    counts = {"ok": 0, "skipped": 0, "failed": 0, "timeout": 0}
    t0 = time.time()

    if args.workers <= 1:
        for i, spec in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] ", end="", flush=True)
            rec = run_one(spec, args.timeout)
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            print(fmt(rec), flush=True)
            write_status()
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_one, spec, args.timeout): spec
                       for spec in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                rec = fut.result()
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                print(f"[{i}/{len(todo)}] {fmt(rec)}", flush=True)
                write_status()

    write_status()
    print(f"\n{counts}  in {time.time() - t0:.0f}s")
    print(f"log    : {rel(SWEEP_ROOT / 'sweep_log.jsonl')}")
    print(f"status : {rel(SWEEP_ROOT / 'sweep_status.json')}")
    return 0 if counts.get("failed", 0) == 0 and counts.get("timeout", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())