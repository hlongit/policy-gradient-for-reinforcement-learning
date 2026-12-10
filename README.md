# Policy Gradient for Reinforcement Learning

A from-scratch implementation and mathematical derivation of the
**REINFORCE** policy gradient algorithm, evaluated on
**highway-env's `highway-v0`** (Gymnasium): a lane-keeping
driving task with 5 discrete driving actions. The project pairs
working PyTorch code with step-by-step analytical proofs and a
comparative variance-reduction study (vanilla return vs.
reward-to-go vs. baseline).

## Repository Structure

```
.
├── README.md               # this file: overview + reproduction commands
├── requirements.txt        # torch, highway-env, matplotlib, numpy, imageio, jupyterlab
├── src/                    # core library code
│   ├── __init__.py
│   ├── policy.py           #   policy network (25 -> 128 ReLU -> 128 ReLU -> 5 Softmax) + Categorical act
│   └── returns.py          #   return / reward-to-go estimators (vanilla vs RTG)
├── experiments/            # runnable experiment scripts
│   └── train_reinforce.py  #   REINFORCE training (vanilla / rtg) + Adam step
├── tests/                  # verification notebooks & scripts
│   ├── smoke_test_highway.ipynb      # Week 1: env + spec check, 5-episode baseline, one GIF per episode
│   ├── reinforce_implementation.ipynb  # Week 3: tasks 27-30, return/loss/Adam — verified numerically
│   ├── build_notebook.py             #   regenerates reinforce_implementation.ipynb from source
│   └── rollout_test.py               # policy network shape validation
├── docs/                   # written deliverables
│   ├── notation.md         #   1-page notation cheat sheet
│   └── highway_spec.md     #   Kinematics obs matrix + action definitions
└── results/                # experiment outputs
    ├── logs/               #   CSV training logs (returns, per seed)
    └── videos/             #   untrained agent baseline clips
```

> **Slide material lives outside this repo.**
> The deck, its builder, rendered previews and LaTeX equation cache are in
> `../Slide/`. Nothing here depends on them, so the repo builds and runs on a
> clean checkout.

## Docs
- [Notation cheat sheet](docs/notation.md)
- [highway-v0 spec table](docs/highway_spec.md)
- [Experiment guide for newcomers](docs/experiment-guide.md) — the whole project explained from zero, with the six slide figures

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute tests/smoke_test_highway.ipynb
# ...or open it interactively: jupyter lab tests/smoke_test_highway.ipynb
```

The smoke-test notebook prints the highway observation/action spaces,
records the lengths and returns of 5 random-policy episodes, and saves
one animated GIF per episode to `results/videos/` — a passing run means
the local environment is ready.

### Windows: one environment variable

`torch` and `highway-env` each ship their own Intel OpenMP runtime. Importing
both into one process aborts with `OMP: Error #15` and the kernel dies with no
Python traceback. Set this before launching Jupyter:

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
```

`tests/reinforce_implementation.ipynb` sets it inside its first cell, so a
top-to-bottom run works without shell configuration; the smoke test still
needs it in the environment.

## Reproduction Commands

```bash
# 1. Environment smoke test (Week 1): spec check + 5 baseline episodes + GIFs
jupyter nbconvert --to notebook --execute tests/smoke_test_highway.ipynb

# 2. Implementation walkthrough (Week 3, tasks 27-30)
#    Verifies returns, the REINFORCE loss gradient and one Adam step.
jupyter nbconvert --to notebook --execute tests/reinforce_implementation.ipynb

# 3. Policy-network shape check
python tests/rollout_test.py

# 4. Train one variant (writes results/logs/reinforce_<seed>_<mode>.csv)
python experiments/train_reinforce.py --mode rtg --seed 0 --epochs 30

# 5. Full batch: 3 seeds x {vanilla, rtg, baseline} (Week 4, tasks 39-41)
#    300 episodes, not 30: REINFORCE needs ~150+ updates before the return
#    moves at all (measured: 8.19 -> 27.12 over 300). At 30 episodes every
#    variant just flatlines and the comparison is meaningless.
python experiments/run_batch.py --seeds 0 1 2 --epochs 300

# 6. Plots from the logs (Week 4, tasks 44-46)
python experiments/plot_results.py

# 7. Estimator-variance measurement (task 46) — projected gradient variance,
#    not return spread. Fits the baseline on the first half and measures on
#    the second, so the critic never sees the trajectories it de-noises.
python experiments/measure_variance.py --n 400 --epochs 40

# 8. Baseline-quality ablation: rtg vs rtg+constant vs rtg+linear critic
python experiments/baseline_quality.py

# 9. Record the trained-agent clips (task 43)
python experiments/record_demo.py --epochs 300 --episodes 2

# 10. The two new episode-level variants (2026-12 additions)
python experiments/run_batch.py --seeds 0 1 2 --modes vanilla-doc rtg-tbaseline --epochs 300

# 11. Batched variants: A2C+GAE, PPO, and the batch control
python experiments/train_batch.py --mode vanilla-doc-b8 --seed 0 --episodes 300
python experiments/train_batch.py --mode a2c-gae --seed 0 --episodes 300
python experiments/train_batch.py --mode ppo --seed 0 --episodes 300
python experiments/plot_batch.py

# 12. Verify the estimators before quoting any of these numbers
python tests/variant_sanity.py
python tests/ppo_clip_check.py
python tests/baseline_bias_check.py --n 120
```

## Environment configuration (read before comparing numbers)

`highway-v0` ships with `vehicles_count: 50`. On this machine that costs
~680 ms per `env.step()`, so a single 15-step episode takes ~10 s and a
training run long enough to actually learn takes hours. Everything reported in
this README was therefore run at

```python
ENV_CONFIG = env_config(20)              # ~155 ms/step, 4.4x faster
```

which is a **different, easier task** than the upstream default (less traffic).
Numbers produced with 20 vehicles are therefore not comparable to any run made
with 50.

Since the sweep (`experiments/sweep.py`) does run at 50, that warning is now
enforced rather than trusted:

* `vehicles_count` is a command-line flag (`--vehicles`) on every trainer,
  defined once in `src/envs.py` — it used to be a literal repeated in six
  scripts;
* every CSV carries a `vehicles` column and every run a JSON sidecar
  (`src/runmeta.py`) recording the git revision, the environment flags and, for
  a failed run, the traceback;
* `src/logs.stack_runs` **raises** if the seeds it is given disagree about
  `vehicles` — pooling a 20-vehicle run with a 50-vehicle one produces a number
  that describes neither task, and it looks perfectly normal on a plot;
* `plot_results.py` and `plot_batch.py` take `--logdir`, so the sweep's logs
  are read in place instead of being copied back into `results/logs/`.

## The run matrix (`experiments/sweep.py`)

`experiments/sweep_manifest.json` declares the blocks; `sweep.py` expands them
into runs and executes them unattended. The three failure modes it exists for,
and what it does about each:

| Failure | Handling |
|---|---|
| A crash at 03:00 erases the night | one subprocess per run, stdout to its own file, outcome appended to `results/sweep/sweep_log.jsonl` the moment it finishes |
| A finished run gets redone, or a good log gets overwritten | skip when the CSV has the expected rows; a **short** CSV means a crashed run — it is renamed `*.partial-<stamp>.csv` (never deleted) and retried into a clean path. `--overwrite` is never passed |
| Nobody can say afterwards what was run | append-only `sweep_log.jsonl` (survives a crash), `sweep_status.json` snapshot, plus a per-run JSON sidecar next to each CSV |

```bash
python experiments/sweep.py --dry-run             # print commands, run nothing
python experiments/sweep.py --blocks t0-pilot     # one block
python experiments/sweep.py --workers 6           # the manifest's default blocks
python experiments/sweep.py --status              # what has run so far
python experiments/sweep.py --blocks t1-seed --shard 1/3 --machine an --workers 6
python experiments/sweep_report.py --block t1-seed --vehicles 50 --tail 50
```

### Splitting a block across machines

`--shard I/N` and `--seeds` select disjoint parts of a block, and the log
filename already contains the seed, so two machines never write the same CSV.
`--machine <name>` decides the log filename (`sweep_log.<name>.jsonl`); two
machines therefore produce two append-only logs instead of two machines
appending to one file, which git cannot merge sensibly because the correct
resolution is "keep both halves". `--status` reads every `sweep_log*.jsonl` and
reports which machines contributed.

Sharding is round-robin over sorted run ids, not a contiguous split: a
contiguous split would hand one machine all the expensive `ppo` runs and another
all the cheap `vanilla` ones. Verified on `t1-seed` (64 runs): 3 shards give
22/21/21 with zero overlap and zero gaps.

`docs/multi-machine.md` is written to be handed to a teammate who does not have
the repo or the environment yet.

### Cost, measured rather than estimated

All three numbers come from runs in this repo, not from guesses:

| Quantity | Measured | Source |
|---|---|---|
| per `env.step()` at 50 vehicles | **423 ms** | `t0-pilot`, 310.8 s / 735 steps, 1 worker |
| per `env.step()` at 20 vehicles | 155 ms | the logs in `results/logs/` |
| 4 workers vs serial | **2.96x** | 8 runs, 5,650 steps, 808 s span |
| 8 workers vs serial | **3.68x** | same batch, 649 s span |

Cost is `steps x 423 ms / speedup`, and per-step cost scales with
`vehicles_count`, so the 30- and 40-vehicle runs in the difficulty block are
cheaper per step than the 50-vehicle ones.

`s/episode` is deliberately not the unit: episode length varies by variant
(measured 11.2 steps/episode for `vanilla` over 304 episodes, 18.4 for
`rtg-tbaseline` over a 40-episode pilot) and by how far training has got.
Comparing `s/episode` across runs made with different worker counts produced a
wrong conclusion once — the correction is recorded in
`docs/experiment-guide.md`.

Two things worth knowing before writing a manifest:

* `trainer: "auto"` picks the trainer **from the variant**, because a hyperparameter
  block whose top two turn out to be one one-episode variant and one batch
  variant is the likely outcome, and one trainer per block could not express it.
* `hyper_by_family` replaces a single shared grid. `lam` is GAE's λ for
  `a2c-gae`/`ppo` and means **nothing** to `rtg-tbaseline`, whose natural third
  axis is γ; a shared grid would produce a table whose column means nothing.

`sweep_report.py` compares variants PAIRED by seed and uses an exact sign test,
printing the smallest p the seed count could have produced — with 4 seeds that
is 0.125, so no result could be called significant no matter how large the
effect, and the script says so instead of printing a p-value that looks
serious. It deliberately does not name a "best variant": which difference
matters is a judgement about what the report is arguing.

## Two bugs worth knowing about (both fixed)

1. `measure_variance.py` appended `log_prob` **without** `.squeeze(-1)`, so the
   stacked tensor was `(T, 1)`. Multiplying by a `(T,)` weight vector then
   broadcast to `(T, T)`, making the loss a product of two sums. Every variant's
   gradient became collinear (cosine = 1.000000) and `trace(Cov)` came out
   proportional to `‖E[g]‖²` — which *looked* like a 0.28x variance reduction
   that was purely a change of gradient scale. `tests/estimator_sanity.py`
   catches this class of bug on a 4-step problem with a known answer.

2. `trace(Cov)` in ~20k dimensions cannot be estimated from a few hundred
   trajectories (rank ≤ n-1). The scripts now report `E[Var(u·ĝ)]` over random
   unit directions instead, which estimates the mean per-coordinate variance.

Run the batch before the plots: `plot_results.py` reads whatever CSVs exist in
`results/logs/` and will silently plot a single seed if the batch was not run.

`measure_variance.py` is separate from `plot_results.py` on purpose — see the
note under "Variance: two different measurements".


## Start here

`docs/experiment-guide.md` explains the whole experiment from zero — the
problem, the single update rule, all eight variants, the results table, the
variance measurement and its trap, and the three code traps. It is written for a
reader who has not seen this repo, and every section has a figure with a caption
that can be pasted straight into a slide.

```bash
python experiments/slide_figures_v2.py   # writes docs/figures/slide_v2_*.png
```

The figures live under `docs/` rather than `results/figures/` because
`.gitignore` excludes `results/figures/` (regenerable and large). A figure the
guide embeds by relative path has to be in the repository, or the markdown shows
a broken image everywhere except the machine that built it.

## Variants

The authoritative list is `src/variants.py`; nothing else enumerates variants.
Every script reads it, so adding one means editing that file and the trainer
that knows how to run it, not eleven call sites across four scripts.

| Key | Weight `w_t` | Batch | Trains a critic | Log |
|---|---|---|---|---|
| `vanilla` | `R(τ)` — whole-episode return, broadcast | 1 | no | per episode |
| `vanilla-doc` | `γ^t · G_t` — the form in `docs/notation.md:51` | 1 | no | per episode |
| `rtg` | `G_t` — reward-to-go (missing the `γ^t` factor, see note below) | 1 | no | per episode |
| `rtg-tbaseline` | `G_t − b_t`, `b_t` from **past** episodes | 1 | no | per episode |
| `baseline` | `G_t − V_φ(s_t)` | 1 | yes | per episode |
| `vanilla-doc-b8` | `γ^t · G_t`, averaged over 8 episodes | 8 | no | per update |
| `a2c-gae` | `Â_t` from GAE(λ) | 8 | yes | per update |
| `ppo` | clipped surrogate on `Â_t`, K epochs per batch | 8 | yes | per update |

Two trainers, because the variants genuinely differ in shape:

```bash
# one episode per update
python experiments/train_reinforce.py --mode vanilla-doc --seed 0 --epochs 300
python experiments/run_batch.py --seeds 0 1 2 --epochs 300

# one batch per update (A2C, PPO, and the batch control)
python experiments/train_batch.py --mode ppo --seed 0 --episodes 300
python experiments/train_batch.py --mode a2c-gae --seed 0 --episodes 300
python experiments/train_batch.py --mode vanilla-doc-b8 --seed 0 --episodes 300

# plots: per-episode figures and per-update figures have separate axes
python experiments/plot_results.py
python experiments/plot_batch.py
```

`train_reinforce.py` refuses to overwrite an existing log unless `--overwrite`
is passed. It opens the file with mode `"w"`, so a quick `--epochs 30` sanity
run used to destroy a 300-episode log silently.

### Why `vanilla-doc` exists

`docs/notation.md:51` writes the policy gradient as

```
∇J(θ) = E_τ [ Σ_t γ^t · G_t · ∇log π_θ(a_t | s_t) ]
```

but `train_reinforce.py` originally weighted every step by the single scalar
`G_0`. Those are two different estimators, and the code's version is the
weaker one: it drops the per-step `γ^t` factor and scores every step with the
whole episode's return. `vanilla-doc` implements the documented form, so the
report can say which one it measured. `tests/variant_sanity.py` shows the
documented form is also strictly less noisy than the broadcast one on a toy
problem with a known answer.

### Why `vanilla-doc-b8` is a control, not a contribution

It is `vanilla-doc` with 8 episodes averaged into each update, and nothing
else. Its only purpose is to separate two effects that a naive comparison
would merge:

```
vanilla-doc  →  vanilla-doc-b8   = what batch averaging alone buys
vanilla-doc-b8 → ppo / a2c-gae   = what the rest of the algorithm buys
```

Without it, "PPO beats vanilla" credits the algorithm for the batch.

### `rtg` is the documented gradient WITHOUT the `γ^t` factor

`rtg` uses `w_t = G_t`. At `γ < 1` that is **not** the gradient of
`J(θ) = E[Σ_t γ^t r_t]`. Expanding `Σ_t G_t ∇log π_t` gives
`Σ_k T_k γ^k r_k ∇log π_k`, where `T_k` is the number of steps before step k,
so the step-k term is weighted `T_k` instead of `γ^k`. The two agree only at
`γ = 1`, and at `γ = 0.9` the mismatch is already ~10% (measured by
`tests/estimator_math_audit.py`, which computes `dJ` by finite differences
rather than from any estimator).

The practical effect is a **rescaling, not a wrong direction**: the estimator
stays parallel to the true gradient (cosine 1.000000 in the audit), it just
over-weights the whole update by `T/Σ_t γ^t`, which is ×1.05 at T=11,
×1.10 at T=20 and ×1.21 at T=40 for the episode lengths this repo produces.
So `rtg` ascends the right objective faster than the exact gradient would;
with Adam the effect is smaller still. But any claim that `rtg` is the
unbiased minimum-variance form of the estimator is wrong, and a table that
compares it to `vanilla-doc` should state the factor. The fix, if it is ever
wanted as a variant, is `w_t = γ^t · G_t`, which is exactly `vanilla-doc`.

### Why `rtg-tbaseline` is locked to batch 1

Its baseline is the mean of `G_t` at each timestep over **past** episodes
(Greensmith et al., 2004). If that mean were taken from the current batch, it
would be a function of the sampled actions in that batch, the score-function
identity `E[b_t · ∇log π] = 0` would stop holding, and the estimator would
pick up real bias. `src/variants.py:resolve_batch` refuses a batch > 1 for this
variant rather than quietly producing a biased number.

### Verify the estimators before trusting them

```bash
python tests/variant_sanity.py    # E[ĝ] matches g* for vanilla, vanilla-doc, rtg-tbaseline
python tests/estimator_math_audit.py  # every weight checked against dJ by finite differences
python tests/ppo_clip_check.py    # clipping is live; 1 epoch of PPO == 1 A2C step
python tests/estimator_sanity.py  # the original three, independent of src/weights
```

`ppo_clip_check.py` is worth reading if you ever write PPO by hand. With one
update per batch the ratio `π_new/π_old` is exactly 1, `min(unclipped, clipped)`
always picks the unclipped term, and the algorithm is REINFORCE with extra
bookkeeping. At `lr = 1e-3` the ratio moves by ~0.5% per epoch and the clip
fraction stays at 0.000 for every update — which looks like a healthy run and
proves nothing. The test forces `lr = 0.15` to show the clip term does engage.


## Variants considered and rejected

### SAC (Soft Actor-Critic)

Considered as a "different family" comparison and rejected. Three independent
reasons, each sufficient on its own:

1. **It does not share the update rule.** Every variant in this repo estimates
   the same quantity,

   ```
   ∇J(θ) = E_τ [ Σ_t w_t ∇log π_θ(a_t|s_t) ]
   ```

   and differs only in `w_t`. That is what makes the comparison a comparison of
   *estimators* and what lets the report claim "same update rule, different
   weight". SAC is off-policy: it learns `Q_φ(s,a)` from a replay buffer, uses
   twin critics with a `min` target, target networks with Polyak averaging, and
   a learned entropy temperature. It is a different algorithm family, not a
   different weight. Putting it in the same table would break the deck's one
   organising claim instead of extending it.

2. **The environment is the wrong shape.** `highway-v0` ships
   `DiscreteMetaAction` — five buttons. SAC's advantages come from continuous
   control, where the squashed-Gaussian policy and the entropy term do real
   work. A discrete-action SAC exists but in that form it is a different, less
   well-tested algorithm, and its sample efficiency edge — the main reason to
   reach for it — is measured in environment steps, which is not the unit this
   project logs.

3. **The comparison would be invalid as drawn.** SAC is off-policy and is
   fairly measured in *steps*; every curve here is in *episodes* (and the
   batched ones in *updates*). Overlaying them answers a question nobody asked
   and invites the reader to conclude "SAC learns faster" when the two lines
   are counting different things.

If an off-policy comparison is wanted later, the honest version is a separate
report with a step-based x axis, a replay buffer, and a target network — not
one more row in this table. What this project uses instead, to answer "did we
learn anything at all", is a random-policy baseline evaluated on the same seeds
(`experiments/record_demo.py`).


## Weekly Progress

| Week | Goal | Status |
|---|---|---|
| 1 | Foundations: repo skeleton, requirements, notation sheet, env verified | ✅ scaffold + smoke test + GIFs |
| 2 | Core derivations, policy network, first architecture draft | ✅ policy.py, returns.py |
| 3 | REINFORCE implementation & reward-to-go | ✅ returns + loss + Adam, verified in `reinforce_implementation.ipynb` |
| 4 | Variance reduction experiments & media recording | 🟡 training learns (8.19 → 27.12 over 300 ep); variance measured with the corrected estimator |
| 5 | Integration, slide polish & mock defense | ⬜ |

## Team

| Member | Role | Responsibilities |
|---|---|---|
| M1 | Lead | Repo, network code, training loop, experiments, final assembly |
| M2 | Math | Derivations, proofs, notation consistency, limitations slides |
| M3 | Foundations / Experiments | Env setup, baseline runs, plotting, results slides |
