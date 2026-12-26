# Hybrid test1 baseline

This test is a repeatable UniCache baseline based on the six task categories used by
the existing `TaskData/Hybrid/test1/tasks_config.yaml`. It is not an exact
reproduction of the paper's private traces or its three heterogeneous trace mixes.

## Fixed baseline choices

- Model/tokenizer: `Llama-3.1-8B-Instruct`
- Eviction policy: `SimpleHYBRID`
- No simple-hybrid ablation environment flags
- Block size: `16`
- Single baseline cache-block count: `50000`
- Deterministic task and session seeds: from `config.yaml`
- ALFRED: unscaled `AgentBank_alfred_session_data.jsonl`, with `max_record: 500`

The ALFRED choice is documented because the existing `scale_5000` file is missing.
The simulator uses vLLM's `load_format="dummy"` path, so checkpoint weight shards
are not required; the model and tokenizer configuration files must still be present.
Dummy weights are randomly initialized and are not used to produce model responses
in this trace-replay simulation.

## Validate

```bash
python evaluation/tests/hybrid_test1_baseline/init.py --json
```

To record provenance for existing and newly prepared session files:

```bash
python evaluation/tests/hybrid_test1_baseline/init.py --write-manifests --json
```

## Prepare missing Llama 3.1 session data

```bash
python evaluation/tests/hybrid_test1_baseline/init.py --prepare-missing
```

The initializer now follows each dataset's existing dependency pipeline:

- AgentBank Apps/ALFRED: existing AgentBank JSON or `prepare_agentbank_data.py`,
  then `prepare_session_data.py`.
- CodeParrot: `prepare_data.py`, then `prepare_session_data.py`.
- MASH-QA: existing three MASH-QA JSON inputs, `prepare_data.py`, then
  `prepare_session_data.py`.
- ToolBench: existing UCSD G1 workload, `prepare_data.py`, then
  `prepare_session_data.py`.
- ShareGPT: Hugging Face raw split, cleaning, deduplication, then
  `prepare_session_data.py`.

Existing intermediate and final files are reused when present. Missing required
inputs fail explicitly instead of silently using a different dataset or tokenizer.
The runner can also prepare before execution:

```bash
python evaluation/tests/hybrid_test1_baseline/run.py --prepare-missing
```

## Dry-run the simulator command

```bash
python evaluation/tests/hybrid_test1_baseline/run.py --dry-run
```

The dry-run does not create result directories or write resolved task files.

## Run

```bash
python evaluation/tests/hybrid_test1_baseline/run.py
```

The runner creates a unique folder under
`evaluation/results/hybrid_test1_baseline/<run-id>/` and stores the resolved
configuration, metadata, simulator output, stdout log, exit code, and `metrics.json`
when the simulator produces `summary.json`.

List completed or attempted runs:

```bash
python evaluation/list_runs.py --test hybrid_test1_baseline
```

The repository-level `datasets/registry.yaml` maps these test inputs to their existing
`TaskData/` sources without copying or moving prepared files.

CacheWise integration is intentionally out of scope. When it is implemented later,
use the same test config and fixed workload, changing only `--implementation` and/or
the evaluated policy.
