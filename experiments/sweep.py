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
import socket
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

#: Name of the machine writing the log, so two machines' logs are two files
#: instead of one file both of them append to. That is the difference between
#: "git merge" succeeding and "git merge" asking a human to resolve a conflict
#: in an append-only log — a conflict nobody can resolve correctly, because the
#: right answer is "keep both halves in arrival order".
MACHINE = socket.gethostname().split(".")[0].lower() or "local"

#: The shard this process owns, as "I/N", set once from --shard in main() and
#: stamped into every record. Without it a result file records *that* a run was
#: written but not *which partition of the manifest* claimed it, so a sweep
#: killed and resumed on a different --shard (or a block rebalanced across
#: machines) leaves no trace of the change and no way to prove two boxes never
#: claimed the same run id.
SHARD: str = ""


def log_path(machine: str | None = None) -> Path:
    """One append-only log per machine. `write_status` reads all of them."""
    return SWEEP_ROOT / f"sweep_log.{machine or MACHINE}.jsonl"


def all_log_paths() -> list[Path]:
    """Every machine's log that exists, oldest first by name for stability."""
    if not SWEEP_ROOT.exists():
        return []
    return sorted(SWEEP_ROOT.glob("sweep_log*.jsonl"))

#: Trainers this runner knows how to drive.
TRAINERS = ("reinforce", "batch", "variance")

#: Variants each trainer can actually run. `vanilla-doc-b8`, `a2c-gae` and
#: `ppo` need a batch per update; the other five are defined one episode per
#: update. Validated here rather than discovered as an exit code at 04:00.
REINFORCE_MODES = tuple(k for k, v in VARIANTS.items() if v.min_batch == 1)
BATCH_MODES = ("vanilla-doc-b8", "a2c-gae", "ppo")

ERR_RE = re.compile(r"(Traceback \(most recent call last\)|\b\w*Error\b)")


def num_arg(value) -> str:
    """Format a CLI numeric argument.

    `f"{v:g}"` is the right format for a float hyperparameter but raises
    `ValueError` on an int, which would kill the run at command-construction
    time, before a trainer ever starts and before a stdout file exists. Every
    value the manifest can carry must survive here.
    """
    return f"{value:g}" if isinstance(value, float) else str(value)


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

    def command(self, resume: bool = False) -> list[str]:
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
                    cmd += [f"--{k.replace('_', '-')}", num_arg(self.hyper[k])]
            if resume:
                cmd.append("--resume")
            return cmd
        if self.trainer == "batch":
            cmd = [py, str(ROOT / "experiments" / "train_batch.py"),
                   "--mode", self.variant, "--seed", str(self.seed),
                   "--episodes", str(self.epochs),
                   "--vehicles", str(self.vehicles),
                   "--outdir", str(self.outdir), "--note", note]
            for k in ("gamma", "lam", "lr", "critic_lr", "ppo_epochs", "batch"):
                if k in self.hyper:
                    cmd += [f"--{k.replace('_', '-')}", num_arg(self.hyper[k])]
            if resume:
                cmd.append("--resume")
            return cmd
        return [py, str(ROOT / "experiments" / "measure_variance.py"),
                "--n", str(self.n_traj), "--epochs", str(self.epochs),
                "--seed", str(self.seed),
                "--vehicles", str(self.vehicles),
                "--outdir", str(self.outdir)]

    @property
    def checkpoint_path(self) -> Path:
        return self.csv_path.with_suffix(".ckpt")

    def config_expected(self) -> dict:
        """The values a checkpoint must agree with before it is resumable.

        Only the keys that actually reach the trainer command line, plus the
        three that identify the run itself. Anything else (a default the
        manifest does not set) is left to the trainer's own `config_matches`,
        which sees the fully resolved arguments.
        """
        expected = {"variant": self.variant, "seed": self.seed,
                    "vehicles": self.vehicles}
        # The two trainers name the episode budget differently in the
        # checkpoint: train_reinforce stores "epochs" (one episode per update),
        # train_batch stores "episodes" (batch per update). Using the wrong key
        # here would not fail loudly, it would make every batch run
        # non-resumable, because a missing key now counts as a mismatch.
        expected["episodes" if self.trainer == "batch" else "epochs"] = self.epochs
        for k in ("gamma", "lam", "lr", "critic_lr", "ppo_epochs", "batch"):
            if k in self.hyper:
                expected[k] = self.hyper[k]
        if self.trainer == "batch":
            # train() raises a too-small batch to the variant's minimum, so the
            # checkpoint records the effective value, not the requested one.
            expected["batch"] = max(self.hyper.get("batch", 8),
                                    get_variant(self.variant).min_batch)
        return expected

    def checkpoint_mismatch(self) -> str:
        """Why the on-disk checkpoint cannot continue this run ('' = it can).

        Checking here matters more than it looks. Without it the sweep passes
        `--resume` for a checkpoint that belongs to some other configuration,
        the trainer exits non-zero with "checkpoint does not belong to this
        run", and the sweep records `failed`. Since `read_log` keeps the latest
        record per run_id, that `failed` record then overwrites the `ok` record
        of an earlier good attempt: one stale .ckpt makes a finished run look
        broken in sweep_status.json, and the .ckpt itself is gitignored so it
        exists on exactly one disk nobody can see.

        `torch` is imported lazily because sweep.py otherwise runs without it.
        An ImportError means no trainer can run here either, so the honest
        answer is "cannot tell", and the caller restarts rather than resumes.
        """
        try:
            import torch
            from src.checkpoint import CHECKPOINT_VERSION, config_matches
        except ImportError:
            return "no torch here to read the checkpoint"
        try:
            state = torch.load(self.checkpoint_path, map_location="cpu",
                               weights_only=False)
        except Exception as exc:                  # noqa: BLE001 - corrupt file
            return f"checkpoint is unreadable ({type(exc).__name__})"
        if not isinstance(state, dict):
            return "checkpoint file is not a checkpoint"
        if state.get("version") != CHECKPOINT_VERSION:
            return (f"checkpoint version {state.get('version')!r} != "
                    f"{CHECKPOINT_VERSION}")
        return config_matches(state, self.config_expected())

    def can_resume(self) -> bool:
        """True when a partial run has a usable checkpoint to continue from.

        This is the difference between a power cut costing 10 episodes and
        costing the whole run. The checkpoint is written every N episodes, so a
        run interrupted at 4h of a 6h budget resumes from ~4h, not from 0.

        "Usable" is load-bearing: a file named `.ckpt` is not enough. It must
        also belong to this run (see `checkpoint_mismatch`), or resuming it
        produces a failed run instead of a fresh one.
        """
        if self.trainer == "variance":
            return False            # one-shot job, nothing to continue
        if not self.checkpoint_path.exists() or rows_in(self.csv_path) <= 0:
            return False
        return self.checkpoint_mismatch() == ""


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

    # Refuse to rank a block that is not finished. With two of 64 t1-seed runs
    # on disk this happily produced "top 2 = vanilla, ..." from a single variant
    # that had logged a bad score — a sweep of the wrong two variants, decided
    # from almost no data, and looking exactly like a legitimate result. The
    # check is on the number of usable (variant, seed) pairs, not on the number
    # of files, so a half-finished block is still refused.
    rank_seeds = block.get("rank_seeds", [])
    expected = len(VARIANTS) * len(rank_seeds)
    have = len(stats) * len(rank_seeds)
    if have < expected:
        raise DeferredBlock(
            f"{block['name']}: ranks {source!r} but only {len(stats)} of "
            f"{len(VARIANTS)} variants have logs in {rank_dir} "
            f"({have} of {expected} variant-seed pairs). Ranking a block that "
            f"is still running picks the top two from whoever finished first.")

    # A variant scoring far below the field is almost always a run that has not
    # learned yet, because it was measured over the last 50 points of a log that
    # is still short. Ranking would then promote the two most complete runs
    # rather than the two best methods. This is a guard against a half-finished
    # block whose files all LOOK complete enough to read.
    top_n = block.get("top_n", 2)
    best = stats[0][0]
    weak = [(k, v) for v, k in stats if v < 0.5 * best]
    if weak:
        raise DeferredBlock(
            f"{block['name']}: ranks {source!r} but {len(weak)} variant(s) "
            f"score below half the leader ({best:.2f}): "
            + ", ".join(f"{k} {v:.2f}" for k, v in weak)
            + ". Those look like runs that have not trained yet rather than "
              "weaker methods; ranking now would pick by completeness.")

    print(f"  {block['name']} ranked {source}: " +
          ", ".join(f"{k} {v:.2f}" for v, k in stats[:top_n]))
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

    Only called when the run CANNOT be resumed (no checkpoint). When one exists,
    the resume path keeps the CSV and truncates it to the checkpoint position
    inside the trainer.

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
        # Header only: a run that died before its first logged episode. There is
        # no evidence to keep, so the CSV goes, but the checkpoint must go with
        # it. Leaving a .ckpt next to a deleted CSV strands a file that the next
        # attempt reads as "resumable", and the trainer then refuses it because
        # there are no rows to truncate. That failure repeats forever, because
        # the .ckpt is never cleaned on a failed run either.
        path.unlink()
        stale = spec.checkpoint_path
        if stale.exists():
            stale.unlink()
        return ""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = path.with_name(f"{path.stem}.partial-{stamp}.csv")
    shutil.move(str(path), str(dest))
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        shutil.move(str(sidecar), str(dest.with_suffix(".json")))
    # A checkpoint without its CSV is ambiguous: it cannot be resumed (the
    # trainer truncates the CSV to its position) and it would make the retry
    # think it is resumable. Move it with the CSV.
    ckpt = spec.checkpoint_path
    if ckpt.exists():
        shutil.move(str(ckpt), str(dest.with_suffix(".ckpt")))
    return dest.name


def append_log(record: dict) -> None:
    """Append-only, one JSON object per line. Never rewritten, so a crash while
    writing the snapshot cannot lose the history of what already ran.

    Per machine, deliberately. Two machines appending to one file means a git
    merge conflict in a file whose correct resolution is "both", which no merge
    tool offers — so the file is never shared in the first place.
    """
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    with open(log_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def read_log() -> dict[str, dict]:
    """Every machine's records, keyed by run_id. Later records win.

    Re-running a failed run appends a new record for the same run_id, so the
    dict keeps the latest attempt — which is the one whose CSV is on disk.

    A record with no `machine` field predates per-machine logs. Its machine is
    taken from the filename, which is where the information actually lives —
    otherwise those records show up as "?" in the status and there is no way to
    tell a migrated local log from a file somebody renamed by hand.
    """
    runs: dict[str, dict] = {}
    for path in all_log_paths():
        # sweep_log.<machine>.jsonl -> <machine>; the legacy sweep_log.jsonl
        # has no machine component and is left as "unknown".
        parts = path.stem.split(".")
        file_machine = parts[1] if len(parts) > 1 else "unknown"
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue          # a torn last line from a kill -9
                rec.setdefault("machine", file_machine)
                runs[rec["run_id"]] = rec
    return runs


def write_status() -> None:
    """A rewritten snapshot for reading. Built from the append-only logs, so it
    can be regenerated after a crash and cannot disagree with the history."""
    runs = read_log()
    body = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": dict(zip(("head", "dirty"), git_revision())),
        "machines": sorted({r.get("machine", "?") for r in runs.values()}),
        "shards": sorted({r.get("shard") or "none" for r in runs.values()}),
        "logs": [p.name for p in all_log_paths()],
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
        "machine": MACHINE, "shard": SHARD,
        "command": spec.command(),
    }

    if already_done(spec):
        rec.update(status="skipped", rows=produced_rows(spec),
                   wall_seconds=0.0, note="already complete on disk")
        # A finished run has no use for a checkpoint, and one left behind is
        # invisible (gitignored) litter that makes the next reader wonder
        # whether the run was interrupted. The trainer deletes its own on a
        # clean finish; this covers a checkpoint restored from a copy.
        stale = spec.checkpoint_path
        if stale.exists():
            stale.unlink()
            rec["removed_checkpoint"] = True
        append_log(rec)
        return rec

    # A short CSV can mean two different things, and they need opposite
    # handling:
    #
    #  * a checkpoint exists -> the run was interrupted by something outside
    #    this harness (power cut, reboot, killed process). Resuming continues
    #    from the last checkpoint instead of throwing away hours of work. This
    #    is the case the whole of src/checkpoint.py exists for.
    #  * no checkpoint -> the run died before its first checkpoint, or died
    #    inside a checkpoint write. Nothing is resumable; move the partial log
    #    aside rather than delete it (it is still evidence of how far it got).
    resume = spec.can_resume()
    if resume:
        rec["resumed"] = True
        rec["set_aside"] = ""
    else:
        rec["resumed"] = False
        rec["set_aside"] = set_aside_partial(spec)
    spec.outdir.mkdir(parents=True, exist_ok=True)
    stdout_path = spec.outdir / f"stdout_{spec.seed}_{spec.variant}.txt"

    t0 = time.time()
    rec["started_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    # Append for a resume (the log already holds earlier episodes; mode "w"
    # would destroy them), overwrite-free otherwise because a clean run starts a
    # fresh file inside the trainer.
    try:
        with open(stdout_path, "a" if resume else "w", encoding="utf-8") as out:
            if resume:
                out.write(f"\n=== resumed at {rec['started_at']} ===\n")
            proc = subprocess.run(
                spec.command(resume=resume), cwd=str(ROOT), stdout=out,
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


def shard(specs: list[RunSpec], spec: str) -> list[RunSpec]:
    """Take shard I of N. `spec` is "I/N", 1-based.

    Round-robin over the run ids sorted, so each machine gets a mix of variants
    and seeds rather than one machine getting all of `ppo` (expensive) and
    another all of `vanilla` (cheap). Determinism matters more than balance
    here: if two machines disagreed about the split, both would train the same
    run and one would overwrite the other's log.

    Sorted by run_id, which contains block, variant, seed, cfg and vehicles —
    so the order depends on nothing but the manifest, not on dict iteration or
    on how many workers this machine happens to have.
    """
    try:
        index_text, count_text = spec.split("/")
        index, count = int(index_text), int(count_text)
    except ValueError:
        raise SystemExit(f"--shard wants I/N, e.g. 2/3 (got {spec!r})") from None
    if not (1 <= index <= count):
        raise SystemExit(f"--shard {spec}: I must be in 1..{count}")
    ordered = sorted(specs, key=lambda s: (
        s.block, s.variant, s.seed, s.cfg_slug, s.vehicles))
    return ordered[index - 1::count]


def fmt(rec: dict) -> str:
    mark = {"ok": "ok  ", "skipped": "skip", "failed": "FAIL",
            "timeout": "TIME"}.get(rec["status"], rec["status"][:4])
    return (f"[{mark}] {rec['block']:<14} {rec['variant']:<16} "
            f"seed={rec['seed']} v={rec['vehicles']:<3} cfg={rec['cfg']:<18} "
            f"{rec.get('rows', 0):>4}/{rec['expected_rows']:<4} rows  "
            f"{rec.get('wall_seconds', 0):>7.1f}s")


def print_status() -> int:
    paths = all_log_paths()
    if not paths:
        print(f"nothing has run yet (no {log_path().name} under "
              f"{SWEEP_ROOT})")
        return 1
    write_status()
    body = json.loads((SWEEP_ROOT / "sweep_status.json").read_text(encoding="utf-8"))
    print(f"status as of {body['generated_at']}\n")
    print(f"  logs read: {', '.join(body['logs'])}")
    print(f"  machines : {', '.join(body['machines'])}\n")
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
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="only these seeds. This is how a block is SPLIT ACROSS "
                         "MACHINES: log filenames already contain the seed, so "
                         "disjoint seed sets never collide and the results "
                         "merge by copying directories, with no renaming and "
                         "no per-machine bookkeeping. See docs/multi-machine.md.")
    ap.add_argument("--machine", default="",
                    help="free-text name of the machine doing the work; "
                         "recorded in every sweep_log record so a merged log "
                         "still says where a run happened. Defaults to the "
                         "hostname.")
    ap.add_argument("--shard", default=None, metavar="I/N",
                    help="run only shard I of N (1-based, e.g. 2/3). The split "
                         "is ROUND-ROBIN over sorted run ids, not a contiguous "
                         "block: contiguous blocks would hand one machine all "
                         "the short runs and another all the long ones. "
                         "Disjoint shards never write the same CSV.")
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

    # The machine name decides the log filename, so it has to be set before any
    # command that touches the log. `--machine` overrides the hostname because
    # two students can have laptops with the same default Windows hostname, and
    # a collision would put two machines' records in one file — the exact
    # problem the per-machine log exists to avoid.
    global MACHINE
    if args.machine:
        MACHINE = re.sub(r"[^a-z0-9_-]+", "-", args.machine.lower()).strip("-")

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

    if args.seeds:
        wanted = set(args.seeds)
        specs = [s for s in specs if s.seed in wanted]
        if not specs:
            print(f"no runs for seeds {sorted(wanted)} in the selected blocks")
            return 1

    if args.shard:
        specs = shard(specs, args.shard)
        # Record it on every line this process writes. The partition is the
        # thing that makes a kill-and-resume safe, so it has to be auditable
        # from the results alone, not from the shell history of whoever
        # launched it.
        global SHARD
        SHARD = args.shard

    if args.dry_run:
        n_blocks = len({s.block for s in specs})
        n_levels = len({s.vehicles for s in specs})
        n_seeds = len({s.seed for s in specs})
        print(f"{len(specs)} runs ({n_blocks} blocks, "
              f"{n_levels} difficulty level(s), {n_seeds} seed(s)), "
              f"machine={MACHINE}, log={log_path().name}\n")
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
    print(f"log    : {rel(log_path())}")
    print(f"status : {rel(SWEEP_ROOT / 'sweep_status.json')}")
    return 0 if counts.get("failed", 0) == 0 and counts.get("timeout", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())