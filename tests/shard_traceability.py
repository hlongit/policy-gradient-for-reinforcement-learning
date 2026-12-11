"""The shard a run belongs to must be recorded, not inferred.

A sweep that is killed and resumed on a different --shard, or a block that is
rebalanced across machines, is only safe if the results themselves say which
partition claimed each run. Otherwise "these 56 runs were shard 1/2" lives in
somebody's shell history, and a resumed sweep cannot be shown to have avoided
double-claiming a run id.

These checks run without torch: they exercise the partition function and the
record shape, not the trainer.
"""

import json
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import sweep  # noqa: E402


def check_shard_is_deterministic():
    specs = _load_specs()
    a = sweep.shard(specs, "1/2")
    b = sweep.shard(specs, "1/2")
    assert [s.variant for s in a] == [s.variant for s in b]
    assert [s.seed for s in a] == [s.seed for s in b]
    return f"shard 1/2 is stable across calls ({len(a)} runs)"


def check_shards_are_disjoint():
    specs = _load_specs()
    one = {(s.block, s.variant, s.seed, s.cfg_slug, s.vehicles) for s in sweep.shard(specs, "1/2")}
    two = {(s.block, s.variant, s.seed, s.cfg_slug, s.vehicles) for s in sweep.shard(specs, "2/2")}
    overlap = one & two
    assert not overlap, f"two shards claim the same run: {sorted(overlap)[:3]}"
    assert one | two == {(s.block, s.variant, s.seed, s.cfg_slug, s.vehicles) for s in specs}
    return f"shards 1/2 and 2/2 are disjoint and cover all {len(one) + len(two)} runs"


def check_shard_lands_in_record():
    """Build a real record and confirm the shard is in it.

    Source-grepping is not proof: the record is assembled inside run_one, so this
    calls run_one for a run whose CSV is already complete (the `already_done`
    path, which does no training) and inspects the dict it returns.
    """
    assert hasattr(sweep, "SHARD"), "sweep.SHARD is missing"

    original_log = sweep.append_log
    sweep.append_log = lambda rec: None          # do not touch the real log
    original_shard = sweep.SHARD
    try:
        sweep.SHARD = "2/2"
        spec = _a_seed_spec()
        rec = sweep.run_one(spec)
    finally:
        sweep.append_log = original_log
        sweep.SHARD = original_shard

    assert "shard" in rec, f"record has no shard field: {sorted(rec)}"
    assert rec["shard"] == "2/2", f"record carries {rec['shard']!r}, expected '2/2'"
    assert rec["machine"], "record lost the machine field"
    return f"record carries shard={rec['shard']!r} machine={rec['machine']!r}"


def check_status_reports_shards():
    src = (ROOT / "experiments" / "sweep.py").read_text(encoding="utf-8")
    assert '"shards":' in src, "write_status() does not expose the shard set"
    return "write_status() exposes the set of shards that produced results"


def check_shard_gates_selection():
    """--shard must actually reduce the run set, not be accepted and ignored."""
    specs = _load_specs()
    full = len(specs)
    half = len(sweep.shard(specs, "1/2"))
    assert half < full, "shard 1/2 returned everything"
    assert half == full // 2 or half == full // 2 + 1, f"unexpected split {half} of {full}"
    return f"--shard 1/2 reduces {full} runs to {half}"


def _load_specs():
    manifest = sweep.load_manifest()
    specs, _deferred = sweep.expand(manifest, ["t1-seed", "t2-difficulty"])
    return specs


def _a_seed_spec():
    """A run whose CSV is already complete, so run_one takes the skip path and
    returns a record without starting a trainer."""
    for spec in _load_specs():
        if sweep.already_done(spec):
            return spec
    raise AssertionError("no completed run on disk to build a record from")


CHECKS = [
    check_shard_is_deterministic,
    check_shards_are_disjoint,
    check_shard_lands_in_record,
    check_status_reports_shards,
    check_shard_gates_selection,
]


def main() -> int:
    failures = 0
    for check in CHECKS:
        try:
            print(f"  PASS  {check.__name__}: {check()}")
        except Exception as exc:
            failures += 1
            print(f"  FAIL  {check.__name__}: {type(exc).__name__}: {exc}")
    print()
    if failures:
        print(f"{failures} of {len(CHECKS)} checks failed")
        return 1
    print(f"all {len(CHECKS)} shard-traceability checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())