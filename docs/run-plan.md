# Run plan: two machines, one day

> **THIS DOCUMENT HAS A SUPERSEDED SECTION.** The plan from "Order of work" down
> to "The repo's cost model" was written before `steps-probe` was measured and
> specifies **5 seeds**. It is kept only as the record of what was planned and
> why it changed. **Execute the section "The plan, revised" instead**, which uses
> 8 seeds, the projected episode lengths, and the WMI launch that actually
> survives an SSH disconnect.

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

> **SUPERSEDED: this whole block is the pre-probe plan (5 seeds). See "The plan,
> revised" below before running anything.**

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

## Phase 0 RESULTS (measured 2026-12-10, station-1, 6 workers)

`t0-pilot` was already complete from the earlier session (40/40 rows, 314.7 s).
`steps-probe` ran 8 runs in 1836 s: `ok=7, skipped=1` (the `vanilla` run was
already done), `failed=0`. Mean steps per episode at 50 vehicles:

| variant | rows | mean steps/ep | last quarter | steps for a 304-ep run |
|---|---|---|---|---|
| `vanilla` | 64 | 14.4 | 16.8 | 4,370 |
| `vanilla-doc` | 64 | 11.4 | 9.1 | 3,453 |
| `rtg` | 64 | 12.7 | 12.9 | 3,847 |
| `vanilla-doc-b8` | 8 | 14.9 | 16.4 | 4,531 |
| `a2c-gae` | 8 | 15.4 | 18.2 | 4,669 |
| `ppo` | 8 | 22.8 | 36.9 | 6,925 |
| `rtg-tbaseline` | 64 | 24.9 | 39.3 | 7,557 |
| `baseline` | 64 | 24.6 | 36.8 | 7,467 |

**The 1.6x budget spread is resolved, and it resolved high.** The variants that
actually learn reach the 40-step time limit (last-quarter 36-39 for
`rtg-tbaseline`, `baseline`, `ppo`), so they cost 3.6x more per episode than
`vanilla`, which crashes in ~14. Any plan sized on the `vanilla` number alone
underestimates by a factor of about 2.

One seed of all 8 variants at 304 episodes is **42,821 env-steps**.

### Wall clock at the measured 423 ms/step

Speedups are the repo's measured parallel-efficiency factors, and they **add
per box** rather than dividing: one box at 8 workers is 3.68x, and station at
6 workers (~3.4x) plus the laptop at 4 workers (~2.96x) is ~6.4x together. A
common mistake is to treat a second box as another multiplier on a single box's
time; it is a separate term.

| block | env-steps | serial | 1 box @8w | 2 boxes |
|---|---|---|---|---|
| t1 (5 seeds) | 214,106 | 25.2 h | 6.8 h | **4.0 h** |
| t1 (8 seeds) | 342,570 | 40.3 h | 10.9 h | 6.3 h |
| t2-difficulty | 203,447 | 23.9 h | 6.5 h | 3.8 h |
| t3-hyper | 204,045 | 24.0 h | 6.5 h | 3.8 h |
| t4-variance | 43,200 | 5.1 h | 1.4 h | 0.8 h |

- critical path `t1 -> t3`, 5 seeds, both boxes: **~7.7 h**
- critical path `t1 -> t3`, 8 seeds, both boxes: **~10.1 h**
- whole matrix, 5 seeds, both boxes: **~12.3 h**, which fits a single day

The method is calibrated: my estimate for t1 at 8 seeds on one 8-worker box is
10.9 h, inside the 11-18 h range the repo's own table gives for that block.

**Revised recommendation: use all 8 seeds.** With the real episode lengths, the
critical path at 8 seeds is ~10 h on two boxes, comfortably inside a day, so the
seeds no longer need trimming and the paired-sign-test argument for 8 survives
intact.

## REVISION after Phase 0 (2026-12-10): what changed and why

The plan above was written before `steps-probe` existed. Four things changed
once it was measured, and two of them change the commands.

### 1. Seed count: 5 -> 8. The recommendation reverses.

The original plan trimmed `t1` to 5 seeds to fit the day. With measured episode
lengths that trim is unnecessary: `t1` at 8 seeds is 6.3-8.5 h on the two boxes,
not the 11-18 h the pre-probe table assumed. Keeping 8 also keeps the paired
sign test able to reach p<0.05, which is the only honest justification for the
seed count in the first place. **The 5-seed top-up logic is deleted.**

### 2. Episode length resolved HIGH, so every block costs more than the probe implies.

The probe measures only the first 64 episodes. The variants that learn are still
climbing at episode 64 and drift toward the 40-step limit, so a 304-episode run
costs more per episode than the probe average. Projecting the final quarter
forward, instead of multiplying the probe mean by 304:

| variant | probe mean | tail | 304-run estimate |
|---|---|---|---|
| `rtg-tbaseline` | 24.9 | 39.3 | 36.3 |
| `baseline` | 24.6 | 36.8 | 34.2 |
| `ppo` | 22.8 | 36.9 | 33.9 |
| `a2c-gae` | 15.4 | 18.2 | 17.6 |
| `vanilla` | 14.4 | 16.8 | 16.3 |
| `vanilla-doc-b8` | 14.9 | 16.4 | 16.1 |
| `rtg` | 12.7 | 12.9 | 12.8 |
| `vanilla-doc` | 11.4 | 9.1 | 9.5 |

Plan against the projected column and treat ~25% as the residual uncertainty,
not as a fresh wide range: the driver is now measured, and what remains is how
far the drift continues between episode 64 and 304.

### 3. The two boxes are NOT equal, so equal shards are not optimal.

Same 32 runs each looks balanced by count and is balanced by work (25.2 h each),
but the laptop does that work with 8 physical cores against the desktop's 10, at
a measured 2.96x speedup versus ~3.32x. Equal halves leave the laptop the
straggler by about an hour. An integer-shard search over N=2,3,4,5 found `N=2`
(one shard each) already optimal for both blocks, and the alternates worse:

| block | shard options tried | best | station | laptop | wall |
|---|---|---|---|---|---|
| `t1-seed` | N=2,3,4,5 | **N=2** | 32 runs, 25.2 h | 32 runs, 25.2 h | 8.5 h |
| `t2-difficulty` | N=2,3,4,5 | **N=2** | 24 runs, 16.7 h | 24 runs, 16.7 h | 5.6 h |

The load-bearing point is not the shard number, it is that **the wall clock is
set by the slower box**, not by total work divided by total speed. Two boxes are
~6.3x together, but only ~5.9x effective when the halves are equal and the laptop
binds.

### 4. The laptop is a single point of failure, and it is a laptop.

It can leave, sleep on battery, or close its lid. If it drops for more than a few
minutes, station alone re-runs what is missing at ~8.5 h for `t1`, so the day
survives. No data is lost beyond one checkpoint interval (10 episodes, ~2.5 min).

### Revised budget, whole matrix

| block | runs | serial work | both boxes | note |
|---|---|---|---|---|
| `t1-seed` | 64 (8 seeds) | 50.5 h | 8.5 h | the slow half sets it |
| `t2-difficulty` | 48 | 33.4 h | 5.6 h | independent of t1 |
| `t3-hyper` | 30 | ~37 h | ~6 h | blocked on t1's merge |
| `t4-variance` | 4 | ~5 h | ~0.8 h | independent |
| **total** | **146** | **~126 h** | **~20.5 h** | critical path `t1 -> t3` |

Critical path is `t1` (8.5 h, both boxes) then merge then `t3` (~6 h) =
**~14.5 h**, with `t2`/`t4` fitting around it. That is a day with slack for one
box dropping out. It is NOT the ~12.3 h my first post-probe estimate said: that
one used the probe mean rather than the projected tail, and assumed the two boxes
were interchangeable.

## The plan, revised (use this, not the version above)

### Phase 0 - DONE

`t0-pilot` 40/40 rows (314.7 s, earlier session); `steps-probe` 8 runs, 1836 s,
`ok=7 skipped=1 failed=0`. Committed as `be864c8`.

### Phase 1 - `t1-seed`, 8 seeds, both boxes

**station-1** (6 workers):

```
python experiments/sweep.py --blocks t1-seed --seeds 0 1 2 3 4 5 6 7 \
    --shard 1/2 --machine station --workers 6
```

**laptop** (4 workers, plugged in, lid open):

```
python experiments/sweep.py --blocks t1-seed --seeds 0 1 2 3 4 5 6 7 \
    --shard 2/2 --machine laptop --workers 4
```

Launch on station through WMI, not `Start-Process` (see the trap below).
Expectation: whichever half lands on the laptop sets the wall, ~8.5 h.

### Phase 2 - `t2-difficulty` on station as soon as its `t1` half finishes

Station finishes its `t1` half before the laptop (same work, faster box), so it
starts `t2` rather than idling. Keep `--shard 1/2`; give the laptop `2/2` when it
catches up. Do not run both halves on station and leave the laptop idle.

```
python experiments/sweep.py --blocks t2-difficulty --shard 1/2 --machine station --workers 6
```

### Phase 3 - merge, then `t3-hyper` on station

Merging is copying directories. The laptop's files must be in station's tree
before `t3` ranks anything:

```powershell
Copy-Item <laptop>\results\sweep\t1-seed\v50\base\* `
          E:\...\results\sweep\t1-seed\v50\base\ -Force
python experiments\sweep.py --status     # ok-count 64, machines must list both
```

Then, and only then:

```
python experiments/sweep.py --blocks t3-hyper --machine station --workers 6
```

`t3-hyper` is 30 runs, ~6 h on one box. It ranks the top two from the merged
`t1` logs; run it early and it either prints `DEFERRED` or ranks whoever finished
first, which is the worst failure because it looks like a result.

### Phase 4 - `t4-variance` in any gap

4 runs, ~0.8 h, touches no other block. Run it during the merge window or while
the laptop catches up.

```
python experiments/sweep.py --blocks t4-variance --machine station --workers 4
```

### Unchanged from the original plan

The shard scheme (`--shard I/N` round-robin over sorted run ids on both boxes,
never mixed with shard-by-seed), the same commit on both boxes, `--machine` per
box, never `--overwrite`, one sweep per box, and `t3` never leaving station
before the merge. Those rules are what keep the comparison valid.

## The repo's cost model, measured on station-1

**423 ms per env step at 50
vehicles**, and parallel efficiency of **2.96x at 4 workers** and **3.68x at 8**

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

## Launching detached (corrected: Start-Process does not survive the session)

**This replaces the `Start-Process` recipe earlier in this file, which does not
work on Windows over SSH.** Windows OpenSSH places the session in a job object,
and every child process is killed when that connection closes. The symptom is
brutal to debug: the launcher exits cleanly, the log and err files are created at
0 bytes, no python process exists, and nothing is recorded as failed. It was
verified by launching, disconnecting, then finding zero `python` processes and an
empty log.

The fix is to spawn the process from the WMI service, outside the session's job
object, through a `.cmd` launcher so nothing needs quoting:

```cmd
:: C:\Users\<user>\run_t1_station.cmd
@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
cd /d "<repo>"
"C:\ProgramData\miniconda3\envs\ml_env\python.exe" experiments\sweep.py ^
  --blocks t1-seed --seeds 0 1 2 3 4 5 6 7 --shard 1/2 ^
  --machine station --workers 6 > "C:\Users\<user>\pg-t1.log" 2>&1
echo DONE_EXIT_%ERRORLEVEL% >> "C:\Users\<user>\pg-t1.log"
```

```powershell
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
  CommandLine      = 'cmd.exe /c "C:\Users\<user>\run_t1_station.cmd"'
  CurrentDirectory = 'C:\Users\<user>'
}
```

`ReturnValue=0` means the spawn succeeded; the PID it returns is the `cmd.exe`
wrapper. Verify survival by reconnecting and counting `python` processes, not by
trusting the spawn result. The same shape works for resuming after a reboot:
rerun the identical `.cmd` and completed runs are skipped, interrupted ones
continue from their checkpoint.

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