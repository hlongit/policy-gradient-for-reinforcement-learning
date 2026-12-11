"""Manually trace a sweep: reconcile the log, the CSVs and the shard.

The sweep harness writes three things per run, and a claim like "everything on
this machine is recorded" is only true if all three agree:

  * an append-only JSONL record (status, rows, wall seconds, shard)
  * the CSV the trainer wrote (row count)
  * a sidecar .json the trainer wrote (its own status)

This tool reads all three for one machine and reports, per expected run in the
shard, whether the run is present, complete, and consistent across the three.
It is deliberately independent of the harness's own bookkeeping: it recomputes
the shard from the manifest rather than trusting a stored field, so a log that
was written by older code (no `shard` key) can still be attributed.

Usage:
    python experiments/trace_sweep.py --root results/sweep --shard 2/2 \
        --blocks t1-seed t2-difficulty

Exit code is 0 only when every run in the shard is complete and consistent.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import sweep  # noqa: E402


def load_logs(root: Path) -> dict:
    runs = {}
    for path in sorted(root.glob("sweep_log.*.jsonl")):
        machine = path.stem.split(".")[1] if "." in path.stem else "unknown"
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec.setdefault("machine", machine)
            runs[rec["run_id"]] = rec
    return runs


def trace(root: Path, shard_spec: str | None, blocks: list[str]) -> int:
    manifest = sweep.load_manifest()
    specs, deferred = sweep.expand(manifest, blocks)
    if shard_spec:
        specs = sweep.shard(specs, shard_spec)

    logs = load_logs(root)
    missing, incomplete, inconsistent, extra = [], [], [], []

    print(f"{'run':<58}{'csv':>7}{'want':>6}  {'log':<8}{'side':<6}{'shard':<7}")
    print("-" * 96)
    for spec in sorted(specs, key=lambda s: (s.block, s.variant, s.seed, s.vehicles)):
        csv = spec.csv_path
        rows = 0
        if csv.exists():
            rows = max(0, sum(1 for _ in csv.open(encoding="utf-8", errors="replace")) - 1)
        side = spec.csv_path.with_suffix(".json")
        side_status = ""
        if side.exists():
            try:
                side_status = json.loads(side.read_text(encoding="utf-8")).get("status", "?")
            except Exception:
                side_status = "unparseable"

        rec = logs.get(f"{spec.block}|{spec.variant}|{spec.seed}|"
                       f"{spec.cfg_slug}|v{spec.vehicles}")
        log_status = rec.get("status", "-") if rec else "-"
        # Older records have no shard key; that is why the shard is recomputed.
        rec_shard = rec.get("shard") if rec else None
        label = f"{spec.block}/{spec.variant}/s{spec.seed}/v{spec.vehicles}"
        print(f"{label:<58}{rows:>7}{spec.expected_rows:>6}  "
              f"{log_status:<8}{(side_status or '-'):<6}"
              f"{(rec_shard or '(none)'):<7}")

        if rows == 0 and log_status == "-":
            missing.append(label)
        elif rows != spec.expected_rows:
            incomplete.append((label, rows, spec.expected_rows))
        elif log_status == "ok" and side_status not in ("ok", ""):
            inconsistent.append((label, log_status, side_status))

    # Files present that the shard does not claim
    claimed = {spec.csv_path.name for spec in specs}
    for csv in sorted(root.rglob("*.csv")):
        if csv.name in claimed:
            continue
        if _belongs_to_blocks(csv, blocks):
            extra.append(csv.relative_to(root).as_posix())

    print()
    if deferred:
        print(f"deferred blocks (not traced): {deferred}")
    print(f"expected runs in this shard : {len(specs)}")
    print(f"complete and consistent     : {len(specs) - len(missing) - len(incomplete) - len(inconsistent)}")
    if missing:
        print(f"missing (no csv, no log)    : {len(missing)}")
        for m in missing[:10]:
            print(f"    {m}")
    if incomplete:
        print(f"incomplete (csv short)      : {len(incomplete)}")
        for label, got, want in incomplete[:10]:
            print(f"    {label}: {got}/{want}")
    if inconsistent:
        print(f"log/sidecar disagree        : {len(inconsistent)}")
        for label, l, s in inconsistent[:10]:
            print(f"    {label}: log={l} sidecar={s}")
    if extra:
        print(f"files present but not in shard: {len(extra)}")
        for e in extra[:10]:
            print(f"    {e}")

    ok = not (missing or incomplete or inconsistent)
    print()
    print("VERDICT:", "all runs in the shard are complete and consistent" if ok
          else "NOT complete")
    return 0 if ok else 1


def _belongs_to_blocks(csv: Path, blocks: list[str]) -> bool:
    parts = csv.relative_to(csv.parents[len(csv.parents) - 1]).parts
    return any(b in parts for b in blocks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "sweep"))
    ap.add_argument("--shard", default=None, metavar="I/N")
    ap.add_argument("--blocks", nargs="+", default=["t1-seed", "t2-difficulty"])
    args = ap.parse_args()
    return trace(Path(args.root), args.shard, args.blocks)


if __name__ == "__main__":
    raise SystemExit(main())