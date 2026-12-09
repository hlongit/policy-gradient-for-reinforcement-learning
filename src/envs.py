"""Environment config — the one place that says which task a run is on.

Why this is a module and not a literal
--------------------------------------
The upstream `highway-v0` ships with `vehicles_count: 50`. This repo runs at
20 by default because 50 costs ~680 ms per `env.step()` on the machine used for
these experiments, against ~155 ms at 20 — a 4.4x difference that decides
whether a run fits in a night.

That is a *different, easier task*, not a faster version of the same one. Two
logs produced at different `vehicles_count` are not comparable, so:

    * the value is a parameter, not a constant, and every trainer takes it
      from the command line (`--vehicles`);
    * every CSV carries a `vehicles` column and every run writes a JSON
      sidecar (src/runmeta.py), so a log cannot be separated from its task by
      being moved to another directory;
    * `env_config()` is defined ONCE here. Before, `train_reinforce.py`,
      `train_batch.py`, `measure_variance.py`, `baseline_quality.py`,
      `crash_detail.py` and `crash_diagnostic.py` each carried their own
      `ENV_CONFIG = {"vehicles_count": 20}` — six literals that had to be
      edited together whenever a difficulty sweep needed a new value.

`obs_dim` stays 25 at every vehicle count. The policy observes the 5 nearest
vehicles (5 features x 5 cars), which is a property of the observation
configuration, not of how many cars are on the road.
"""

from __future__ import annotations

#: What this repo's long-running experiments use, and why the report's numbers
#: are not comparable to the highway-v0 benchmarks in the literature (which
#: assume 50).
DEFAULT_VEHICLES = 20

#: The upstream default, kept named so a run at the benchmark difficulty is
#: spelled out rather than appearing as a bare 50.
UPSTREAM_VEHICLES = 50


def env_config(vehicles: int = DEFAULT_VEHICLES) -> dict:
    """The gym config for a given traffic volume."""
    n = int(vehicles)
    if n < 1:
        raise ValueError(f"vehicles_count must be >= 1, got {n}")
    return {"vehicles_count": n}