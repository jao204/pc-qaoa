# Penalty-rule pilot

The saved manifest contains the 20 COPs used to compare the five penalty rules. Each rule uses five layers, ten restarts, 50 Adam steps per restart, learning rate 0.01, and 10,000 evaluation shots.

Recompute the table from the saved per-depth results:

```bash
uv run python -m experiments.penalty_pilot.analysis
```

Rerun the pilot in a separate folder:

```bash
uv run python -m experiments.penalty_pilot.runner --output /path/to/pilot --workers 2 --threads 6
```
