# `cc_bench_agentic_small` Evaluation Test

Fast verification subset of [`cc_bench_agentic`](../cc_bench_agentic/README.md).
Uses the first **2** task IDs (`[25, 59]`, 10 source rows, ~349 turns, ~6.88M
tokens) from the exact same `seed=42` deterministic ordering of the 15 held-out
CC-Bench test task IDs as the primary test (`[25, 59, 22, 21, 70, 41]`).

All model, tokenizer, eviction policy (`SimpleHYBRID`), block size (`16`),
memory capacity (`50000` GPU / `100000` CPU blocks), `max_model_len` (`131072`),
compaction handling (`split`), and synthetic timing (`mu=1.81, sigma=1.092`)
settings are identical to `cc_bench_agentic`.

```bash
# Prepare and validate
/opt/conda-envs/simulator/bin/python evaluation/tests/cc_bench_agentic_small/init.py --prepare-missing --json

# Dry-run
/opt/conda-envs/simulator/bin/python evaluation/tests/cc_bench_agentic_small/run.py --dry-run

# Run end-to-end
/opt/conda-envs/simulator/bin/python evaluation/tests/cc_bench_agentic_small/run.py

# List runs through the existing framework
python3 evaluation/list_runs.py --test cc_bench_agentic_small
```

See [`../cc_bench_agentic/README.md`](../cc_bench_agentic/README.md) for full
provenance, compaction analysis, recorded-timing design note, feasibility
estimates, limitations, and future CacheWise scope.
