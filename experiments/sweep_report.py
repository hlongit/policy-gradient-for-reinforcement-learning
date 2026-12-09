"""Summarise a finished sweep block: point estimate, CI, and paired tests.

What this answers that a plain mean does not
-------------------------------------------
Two variants trained on the same seed share their initialisation and their
action stream (both trainers re-seed after building the networks for exactly
this reason). So the honest comparison is PAIRED: for each seed, the difference
between variant A and variant B, then ask whether those differences are
consistently one-sided. Averaging each variant's seeds separately and comparing
two means throws that pairing away and inflates the noise enormously.

The paired sign test is used rather than a t-test because it makes no
distributional assumption and because with n seeds its power is easy to read
off: with n=8 the smallest attainable two-sided p is 2 * 2^-8 = 0.0078. If the
manifest uses fewer seeds than that, this script says so instead of printing a
p-value that could never clear 0.05 — that failure mode (a "significant" result
that is arithmetically impossible) is worth more to prevent than a fancier test
is to gain.

What is deliberately NOT claimed
--------------------------------
No "best variant". The table reports differences and their uncertainty; which
difference matters is a judgement about what the report is arguing, and a
script that printed a winner would have made that judgement silently.

Usage
-----
    python experiments/sweep_report.py --block t1-seed
    python experiments/sweep_report.py --block t1-seed --tail 50 --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logs import load_run  # noqa: E402
from src.variants import LABELS, VARIANTS  # noqa: E402

SWEEP_ROOT = ROOT / "results" / "sweep"
FIG_DIR = ROOT / "results" / "figures"

#: The smallest two-sided p a sign test can produce at a given n. Printed
#: beside every result so a reader can see how much resolution the seed count
#: actually bought.
def min_two_sided_p(n: int) -> float:
    return 2.0 * (0.5 ** n)


def sign_test_p(diffs: np.ndarray) -> tuple[int, int, float]:
    """(wins for A, decisive pairs, exact two-sided p).

    Ties are dropped from the test — a tie carries no evidence either way, and
    counting it as half a success would let a variant with many exact nulls look
    significant. The number of DECISIVE pairs is returned alongside, because a
    "1-3" that is really "1 win, 1 tie, 2 losses" reads like four losses and
    overstates how much evidence there was in the wrong direction.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    d = d[d != 0]
    k = int((d > 0).sum())
    n = len(d)
    if n == 0:
        return 0, 0, 1.0
    # Two-sided exact p: double the smaller tail of Binomial(n, 1/2).
    #
    # The tail is the OUTER part of the distribution — P(K <= m) with
    # m = min(k, n-k) — not the inner part. Summing from m upward instead
    # computes P(K >= m), which for k=1, n=4 gives 15/16 and then a p of 1.0
    # after the cap, i.e. it reports "no evidence" for the very case (a clean
    # 1-3 split) that carries the most evidence a 4-seed run can carry.
    m = min(k, n - k)
    tail = sum(comb(n, i) for i in range(m + 1)) / (2 ** n)
    return k, n, min(1.0, 2 * tail)


def summarise(block_dir: Path, tail: int, seeds: list[int] | None) -> dict:
    """Collect per-seed scores for every variant present in the block dir.

    Seeds are DISCOVERED from the directory rather than scanned over a fixed
    range: a block may legitimately use seed 90 for a smoke test or seed 40 for
    a continuation of an earlier set, and a hard-coded `range(64)` would report
    such a run as absent while its log sits right there.
    """
    from src.logs import discover_seeds
    seed_list = seeds if seeds else discover_seeds(log_dir=block_dir)
    out: dict[str, dict] = {}
    for key in VARIANTS:
        per_seed = {}
        unit = None
        levels = set()
        for seed in seed_list:
            run = load_run(seed, key, block_dir)
            if not run:
                continue
            n = len(run.ret)
            if n == 0:
                continue
            take = min(tail, n) if tail > 0 else n
            per_seed[seed] = float(np.mean(run.ret[-take:]))
            unit = run.unit
            if run.vehicles:
                levels.add(run.vehicles)
        if not per_seed:
            continue
        if len(levels) > 1:
            raise SystemExit(
                f"{key}: seeds in {block_dir} span vehicles {sorted(levels)}; "
                f"that directory mixes two tasks and its mean would describe "
                f"neither")
        vals = np.asarray(sorted(per_seed.values()), dtype=float)
        mean = float(vals.mean())
        # 95% CI for the mean across seeds. t at 95% two-sided, small-n values
        # inlined because scipy is not a dependency of this repo.
        n = len(vals)
        if n > 1:
            t = _t975(n - 1)
            half = t * float(vals.std(ddof=1)) / np.sqrt(n)
        else:
            half = float("nan")
        out[key] = {
            "label": LABELS[key], "unit": unit, "vehicles": max(levels) if levels else 0,
            "seeds": sorted(per_seed), "per_seed": per_seed,
            "mean": mean, "ci95_half": half, "sd": float(vals.std(ddof=1)) if n > 1 else 0.0,
            "min": float(vals.min()), "max": float(vals.max()),
        }
    return out


#: Two-sided 97.5% points of Student's t for df 1..20. Above 20 the normal
#: approximation is within 2% and the table stops being the limiting factor.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
         13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
         19: 2.093, 20: 2.086}


def _t975(df: int) -> float:
    return _T975.get(df, 1.960 + 2.4 / max(df, 1))


def paired_table(summary: dict) -> list[dict]:
    """Every pair of variants, paired by seed, with a sign test on the diffs."""
    rows = []
    for a, b in combinations(sorted(summary), 2):
        sa, sb = summary[a], summary[b]
        common = sorted(set(sa["per_seed"]) & set(sb["per_seed"]))
        if len(common) < 2:
            continue
        da = np.asarray([sa["per_seed"][s] for s in common])
        db = np.asarray([sb["per_seed"][s] for s in common])
        diff = da - db
        k, n_decisive, p = sign_test_p(diff)
        rows.append({
            "a": a, "b": b, "n_paired": len(common),
            "n_decisive": n_decisive,
            "mean_diff": float(diff.mean()),
            "sd_diff": float(diff.std(ddof=1)),
            "wins_a": k, "losses_a": n_decisive - k,
            "ties": len(common) - n_decisive,
            "p_two_sided": p,
            "verdict": ("b > a" if diff.mean() < 0 else "a > b"),
        })
    rows.sort(key=lambda r: r["p_two_sided"])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--vehicles", type=int, default=0,
                    help="which difficulty subdirectory; default = the only one")
    ap.add_argument("--tail", type=int, default=50,
                    help="average the last N logged points; 0 = all")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--json", default=None, help="also write the table as JSON")
    args = ap.parse_args()

    block_dir = SWEEP_ROOT / args.block
    if not block_dir.exists():
        raise SystemExit(f"no such block directory: {block_dir}")

    if args.vehicles:
        block_dir = block_dir / f"v{args.vehicles}"
    else:
        subs = [p for p in block_dir.iterdir()
                if p.is_dir() and p.name.startswith("v")]
        if len(subs) == 1:
            block_dir = subs[0]
        elif len(subs) > 1:
            raise SystemExit(
                f"{block_dir} holds several difficulty levels "
                f"({[p.name for p in subs]}); pass --vehicles. Reading across "
                f"them would average two different tasks.")
    # A hyperparameter block nests one more level per configuration, and even a
    # non-swept block writes into `base/`. So: if there are no subdirectories,
    # the logs are here; if there are, they are in those.
    cfg_dirs = sorted(p for p in block_dir.iterdir() if p.is_dir())
    if not cfg_dirs:
        cfg_dirs = [block_dir]

    # A variance block writes a JSON table, not CSVs, so this script has
    # nothing to summarise for it. Say that plainly rather than printing "no
    # logs", which sounds like the runs failed.
    if not any(block_dir.glob("**/reinforce_*.csv")) and \
            not any(block_dir.glob("**/batch_*.csv")):
        if any(block_dir.glob("**/variance_stats.json")):
            tables = sorted(block_dir.glob("**/variance_stats.json"))
            print(f"{block_dir} holds {len(tables)} variance table(s), not "
                  f"training logs. Those are summarised by reading the JSON "
                  f"directly (see experiments/measure_variance.py); there is "
                  f"no per-seed return series to report here.")
            return 1
        print(f"no logs under {block_dir}")
        return 1

    print(f"block : {block_dir.relative_to(ROOT) if block_dir.is_relative_to(ROOT) else block_dir}")
    print(f"tail  : last {args.tail or 'all'} logged points per run")
    print()

    payload = {}
    for cfg_dir in cfg_dirs:
        summary = summarise(cfg_dir, args.tail, args.seeds)
        if not summary:
            print(f"  {cfg_dir.name}: no logs")
            continue

        units = {s["unit"] for s in summary.values()}
        unit = "episode" if "episode" in units else "update"
        n_seeds = max(len(s["seeds"]) for s in summary.values())
        print(f"=== {cfg_dir.name}  ({unit}-level, "
              f"{n_seeds} seed(s), smallest attainable two-sided p = "
              f"{min_two_sided_p(n_seeds):.4f}) ===")
        print(f"{'variant':<16}{'mean':>8}{'+/- 95% CI':>14}{'sd':>8}"
              f"{'min':>8}{'max':>8}{'n':>4}")
        print("-" * 66)
        for key, s in sorted(summary.items(), key=lambda kv: -kv[1]["mean"]):
            print(f"{key:<16}{s['mean']:>8.2f}{s['ci95_half']:>14.2f}"
                  f"{s['sd']:>8.2f}{s['min']:>8.2f}{s['max']:>8.2f}"
                  f"{len(s['seeds']):>4}")
        print()

        pairs = paired_table(summary)
        if pairs:
            print(f"  paired comparisons (same seed on both sides)")
            print(f"  {'pair':<36}{'diff':>9}{'w/l/t':>11}{'p':>9}")
            print("  " + "-" * 65)
            for r in pairs:
                wlt = f"{r['wins_a']}/{r['losses_a']}/{r['ties']}"
                flag = " *" if r["p_two_sided"] <= 0.05 else ""
                print(f"  {r['a'] + ' vs ' + r['b']:<36}"
                      f"{r['mean_diff']:>9.2f}{wlt:>11}"
                      f"{r['p_two_sided']:>9.4f}{flag}")
            print(f"\n  diff = mean of (a - b) over seeds; w/l/t counts seeds "
                  f"where a won / b won / tied.")
            print()
            if n_seeds >= 2 and min_two_sided_p(n_seeds) > 0.05:
                print(f"  NOTE: {n_seeds} seeds cannot reach p <= 0.05 at all "
                      f"(minimum is {min_two_sided_p(n_seeds):.3f}); the p "
                      f"column cannot report a significant difference no "
                      f"matter what the means do.")
                print()

        payload[cfg_dir.name] = {
            "unit": unit, "tail": args.tail, "seeds": n_seeds,
            "min_two_sided_p": min_two_sided_p(n_seeds),
            "variants": summary, "pairs": pairs,
        }

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {out}")
    return 0 if payload else 1


if __name__ == "__main__":
    raise SystemExit(main())