# results

Experiment outputs live here (created by the training scripts):

- `results/logs/` — CSV training logs, one file per (seed, variant)
- `results/figures/` — plots and the JSON behind them
- `results/videos/` — untrained / trained agent screen recordings

Everything here is produced by the commands in the top-level README and is
small enough to commit, so a fresh checkout has the numbers and clips without
needing to re-run training.

## Two log formats

| File | Written by | One row per | Return column |
|---|---|---|---|
| `reinforce_{seed}_{mode}.csv` | `experiments/train_reinforce.py` | **episode** | `total_return` (one episode) |
| `batch_{seed}_{mode}.csv` | `experiments/train_batch.py` | **update** | `mean_return` (mean of the batch) |

Both formats carry `mode` in every row, so a file stays self-describing after
it is copied or concatenated.

The two are deliberately not merged. One row of a batch log is the average of
8 episodes, so putting the two on one x axis would compare sampling densities
dressed up as learning speed. `src/logs.py:load_run` normalises them into one
record with an explicit `unit` field, and every reader has to say which unit it
wants — `plot_results.py` asks for `unit="episode"`, `plot_batch.py` draws the
per-update series with an episode axis on the secondary scale.

## Figures

| File | Script | What it shows |
|---|---|---|
| `learning_curves.png` | `plot_results.py` | mean return per episode, ±1 std across seeds |
| `return_spread.png` | `plot_results.py` | spread across seeds and within a run |
| `gradient_norms.png` | `plot_results.py` | ‖∇L‖ per episode |
| `batch_learning_curves.png` | `plot_batch.py` | mean return per update (A2C, PPO, control) |
| `batch_ppo_diagnostics.png` | `plot_batch.py` | PPO clip fraction per update |
| `variance_comparison.png` | `measure_variance.py` | gradient-estimator variance on a frozen policy |
| `variance_stats.json` | `measure_variance.py` | the numbers behind the above |

`variance_comparison.png` and `return_spread.png` used to share a filename;
whichever script ran last silently replaced the other. They answer different
questions (variance of the *gradient estimator* vs spread of the *return*) and
now have separate names.

## Not committed

Checkpoints (`*.pt`) are gitignored by design — they are regenerable, and
`record_demo.py` retrains in-process rather than loading one.
