# Run plan

This file deliberately contains no machine details.

The concrete run plan (host inventory, shard assignment, launch commands,
measured per-step costs, and the per-block budget) is kept outside this
repository, because it records local paths, account names and host identities
that do not belong in a public repo.

## What this repo does contain

- `experiments/sweep.py` — the sweep harness: `--blocks`, `--seeds`,
  `--shard I/N`, `--machine <name>`, `--workers N`, `--limit`, `--status`,
  `--dry-run`, `--overwrite`. Skip-if-exists, checkpoint resume, and a
  per-machine outcome log.
- `experiments/sweep_manifest.json` — the block matrix: which variants, seeds,
  vehicle counts, episode budgets and hyperparameter configs each block covers.
- `docs/sweep-plan.md` — what each block is for and how the blocks depend on
  each other.
- `results/sweep/` — per-run CSVs, JSON sidecars and stdout, named
  `<trainer>_<seed>_<variant>`.

## Block dependency order

```
pilot ──> t1-seed ──> t3-hyper
      └─> t2-difficulty        (independent of t1)
      └─> t4-variance          (independent of everything)
```

`t3-hyper` ranks the top variants from `t1-seed`, so it must not start until
`t1-seed` is complete and its results have been collected from every machine that
ran a shard. `t2-difficulty` and `t4-variance` read no other block.

## Notes for running a sweep

- Use one shard scheme per block: `--shard I/N` with the same `N` on every host.
  Given the same manifest this partitions the run ids deterministically, so two
  hosts cannot claim the same run.
- Give each host its own `--machine` name; each writes its own outcome log.
- Resume is a rerun. A complete result is skipped, an interrupted one continues
  from its checkpoint, and a short result with no matching checkpoint is renamed
  aside rather than deleted.
- Never pass `--overwrite` on results you want to keep.
- Check completion with `--status`, which reports rows written per run, rather
  than trusting a process exit code.
- Run at most one sweep per host. The harness has no lock, so two concurrent
  sweeps compete for the same cores.

## Known results, no host details

`tests/estimator_math_audit.py` measures each estimator against a finite
difference of the objective. `vanilla` and `vanilla-doc` reproduce the gradient;
`rtg` matches it only in direction below gamma = 1, over-weighting the update by
roughly `T / sum(gamma^t)`. `tests/ppo_advantage_fixity.py` shows the PPO variant
recomputes advantages inside its epoch loop, so it is not textbook PPO.