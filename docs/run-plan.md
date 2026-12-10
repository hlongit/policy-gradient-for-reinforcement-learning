# Run plan: two machines, one day

Written after the environment was verified, not before. Every number below is
either measured on the box it is quoted for, or marked as an estimate.

## The fleet as it stands (verified 2026-12-10)

| | station-1 | laptop |
|---|---|---|
| CPU | <cpu>, 10 physical / 16 logical | <cpu>, 8 physical / 12 logical |
| RAM | 31.8 GB (17.7 GB free) | 15.8 GB |
| Disk | E: 5.5 TB free | D: 71.6 GB free |
| Repo | `<repo>` | `<repo>` |
| Python env | `C:\ProgramData\miniconda3\envs\ml_env\python.exe` | same path |
| Python | 3.12.13 | 3.12.16 |
| torch | 2.14.1+cpu | 2.14.1+cpu |
| gymnasium / highway-env | 1.3.0 / 1.12.1 | 1.3.0 / 1.12.1 |
| numpy | 2.5.0 | 2.5.0 |
| Power | High performance, sleep disabled on AC, desktop (no battery) | Balanced, no sleep on AC, **10 min sleep on battery**, lid close = suspend |
| `grad_check` max diff | 3.273e-11 | 3.273e-11 (identical) |

The two envs are version-matched on everything the trainer touches, and they
agree numerically: the same analytic-vs-numeric gradient error to the last
digit. That is the evidence that a log from one box is comparable to a log from
the other, and it is why the laptop was rebuilt rather than run on its old
Python 3.10 env (which caps numpy at 2.2.6, i.e. no exact match).

Laptop caveats that will silently halve a run if ignored: keep it **plugged in**,
and either keep the **lid open** or change the lid action, because
`LIDACTION` currently suspends on both AC and DC. Sleeping loses at most one
checkpoint interval (10 episodes, ~2.5 min at 50 vehicles) because the sweep
resumes from `.ckpt`, but a machine that sleeps for hours is not participating.

## What the sweep harness gives us already

- `--machine <name>` writes `results/sweep/sweep_log.<name>.jsonl`, so the two
  boxes never append to one file.
- `--shard I/N` splits a block round-robin over **sorted run ids**, so the split
  depends only on the manifest. Two boxes given disjoint shards cannot collide,
  even if they disagree about worker count.
- Resume is a rerun: a full CSV is skipped, a short CSV with a matching `.ckpt`
  continues from its checkpoint, and a short CSV without one is renamed
  `*.partial-<stamp>.csv` and restarted. Nothing is deleted.
- A run that exits 0 with too few rows is recorded `failed`, because the row
  count, not the exit code, is what the analysis reads.

## Order of work

The dependency graph decides this, not preference:

```
t0-pilot ──> t1-seed ──> t3-hyper
         └─> t2-difficulty        (independent of t1)
         └─> t4-variance          (independent of everything)
```

`t2` and `t4` do not read `t1`'s logs. `t3` does: it ranks `t1`'s variants and
prints `DEFERRED` until enough of `t1` exists, so it runs **only after the merge**.

### Phase 0 — calibrate (about 2 h, station only)

Not optional, and cheap. `t0-pilot` is one run and takes ~5 min; `steps-probe`
is 8 runs and answers the single number the whole budget hangs on: how many
steps an episode lasts at 50 vehicles, per variant.

```
python experiments/sweep.py --blocks t0-pilot steps-probe --workers 4 --machine station
```

Read `results/sweep/steps-probe/v50/base/*.csv` and take `steps` from the last
50 rows of each. Until this exists, the budget is a 1.6x-wide guess.

### Phase 1 — the headline block (t1-seed), split across both boxes

`t1-seed` is 8 variants x 8 seeds x 304 episodes at 50 vehicles = **64 runs**,
and it produces 6 of the 8 figures the report needs.

Run it with **5 seeds** (0-4 = 40 runs) rather than 8. The manifest's own
argument for 8 is that a paired sign test cannot reach p<0.05 below 8, but 5
seeds still gives usable CIs and cuts 37% off the longest pole, which is the
difference between "finishes tonight" and "finishes tomorrow". If the timeline
turns out to have slack, seeds 5-7 are a later top-up: the same command with
`--seeds 5 6 7` adds rows without touching what exists.

**station-1** (fastest box, and the one holding the existing 2 vanilla logs):

```
python experiments/sweep.py --blocks t1-seed --seeds 0 1 2 3 4 \
    --shard 1/2 --machine station --workers 6
```

**laptop**:

```
python experiments/sweep.py --blocks t1-seed --seeds 0 1 2 3 4 \
    --shard 2/2 --machine laptop --workers 4
```

Unequal workers are deliberate: the desktop has more physical cores and is not
being carried around. If Phase 0 shows the laptop is under half station's
per-core speed, shift the split (laptop `--shard 3/5` style) rather than
lowering its worker count, since the shard is what decides how many runs it owns.

### Phase 2 — t2-difficulty on whichever box finishes t1 first

48 runs, 4 core variants x 4 seeds x vehicles {30, 40, 50}. Independent, so it
can start the moment a box is free, and it is what makes the ranking survive a
difficulty change.

```
python experiments/sweep.py --blocks t2-difficulty --shard 1/2 --machine station --workers 6
python experiments/sweep.py --blocks t2-difficulty --shard 2/2 --machine laptop --workers 4
```

### Phase 3 — merge, then t3-hyper on station

Merging is copying directories, not concatenating logs, because every result
file already carries its seed in the name:

```powershell
# on station, after the laptop's t1 shard is complete
Copy-Item D:\...\results\sweep\t1-seed\v50\base\* `
          E:\...\results\sweep\t1-seed\v50\base\
python experiments/sweep.py --status     # ok-count must equal the block size
```

Then, and only then:

```
python experiments/sweep.py --blocks t3-hyper --machine station --workers 6
```

`t3-hyper` reads `results/sweep/t1-seed/v50/base` to pick the top two. Run it
before the merge and it either prints `DEFERRED` or, worse, ranks whoever
finished first.

### Phase 4 — t4-variance, the cheapest figure

4 runs, ~1.5 h, produces the estimator-variance table. Independent of
everything, so it is the right thing to run first or last, never in the middle
of the critical path.

```
python experiments/sweep.py --blocks t4-variance --machine station --workers 4
```

## Wall clock, honestly

The repo's cost model, measured on station-1: **423 ms per env step at 50
vehicles**, and parallel efficiency of **2.96x at 4 workers** and **3.68x at 8**
(heavily sublinear, so adding a second box is worth more than adding workers to
the first).

From the sweep plan's own table, single box at 8 workers:

| block | runs | wall @8w |
|---|---|---|
| t1-seed (8 seeds) | 64 | 11-18 h |
| t1-seed (5 seeds) | 40 | 7-11 h |
| t2-difficulty | 48 | 7.5-12.5 h |
| t3-hyper | 30 | 6.3-10.5 h |
| t4-variance | 4 | 1.4 h |

Two boxes at 6 + 4 workers give roughly **1.6-1.8x** the throughput of one box
at 8, so the critical path `t1 -> t3` lands at **8-14 h** on 5 seeds, and
**13-20 h** on all 8. This is an estimate built from a measured per-step cost
and a measured parallel efficiency, not a measurement of the fleet; Phase 0
replaces the episode-length half of it with a real number, after which the
remaining spread is small.

The number that is still genuinely unknown is **steps per episode at 50
vehicles**, because only `vanilla` has ever been measured there and it barely
learns. A variant that survives to the 40-step limit costs 3.6x more per
episode than one that crashes in 11. `steps-probe` exists for exactly this and
should run before the matrix, not after.

## Rules that keep the results valid

1. **One shard scheme.** `--shard I/N` on both boxes, with the same `N`. Do not
   mix shard-by-index on one box with shard-by-seed on the other; given the same
   manifest they are different partitions of the same 40 run ids.
2. **Same commit on both.** `git rev-parse --short HEAD` must match on both
   boxes before launching, and the sidecar records it per run. A block built
   from two commits is not one block.
3. **Never `--overwrite`.** It destroys the log a previous attempt produced.
4. **Let it resume.** If a box reboots mid-block, rerun the identical command.
   Finished runs skip, interrupted ones continue from their checkpoint.
5. **Do not run two sweeps at once on one box.** They would fight for cores and
   both slow down; the harness has no lock.
6. **`t3` never leaves station**, and never runs before the merge.

## Launching detached

A sweep has to outlive the SSH session that started it. On Windows, `start /b`
loses console output (a healthy run and a dead one look identical), so use
`Start-Process` with explicit redirection:

```powershell
$py = 'C:\ProgramData\miniconda3\envs\ml_env\python.exe'
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$env:PYTHONIOENCODING     = 'utf-8'
$env:PYTHONUTF8           = '1'
Start-Process -FilePath $py `
  -ArgumentList 'experiments\sweep.py','--blocks','t1-seed','--seeds','0','1','2','3','4','--shard','1/2','--machine','station','--workers','6' `
  -WorkingDirectory '<repo>' `
  -RedirectStandardOutput "$env:TEMP\pg-t1-station.log" `
  -RedirectStandardError  "$env:TEMP\pg-t1-station.err" `
  -WindowStyle Hidden -PassThru
```

Progress is then read either from the log file or, better, from the source of
truth: `sweep.py --status` counts rows written to disk.

## Checking on it without touching it

```
python experiments/sweep.py --status
```

prints per-run `rows/expected` and the machine that wrote each record. The ok
count against the block size is the completion test; nothing else is.

## Known caveat to state in the report

`rtg` uses `w_t = G_t`, which is the gradient of the discounted objective only
at gamma = 1. At gamma = 0.99 it over-weights the update by ~1.05x at T=11 and
~1.21x at T=40 (measured, deterministic, in `tests/estimator_math_audit.py`).
Direction and variant ordering are unaffected, but the deck should not call
`rtg` the unbiased minimum-variance form. `vanilla` and `vanilla-doc` are
unbiased at gamma<1.