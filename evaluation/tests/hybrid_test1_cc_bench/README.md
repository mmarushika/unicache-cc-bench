# `hybrid_test1_cc_bench` Evaluation Test

Controlled replacement of `AgentBank_alfred` with **CC-Bench** agentic
sessions in [`hybrid_test1_baseline`](../hybrid_test1_baseline/README.md).
All other five workloads (`AgentBank_apps`, `Codeparrot`, `mashqa`,
`ToolBench`, `ShareGPT`), model/tokenizer (`Llama-3.1-8B-Instruct`), simulator
settings (`block_size: 16`, `num_gpu_blocks: 50000`, `num_cpu_blocks: 100000`,
`max_model_len: 131072`), and `SimpleHYBRID` eviction policy remain identical.

## Closed-Loop Replay vs. Global Replay

- **Closed-loop replay**: Each CC-Bench session's first turn arrives via the
  same seeded Poisson process (`lambda_rate: 1`, `seed: 42`) as the other
  workloads, and each follow-up turn is scheduled at
  `next_turn_arrival = previous_turn_finish + reconstructed_gap` using the
  SHA-256-verified timing sidecar (`timing_sidecar`). No `rng.lognormal`
  sampling is used for CC-Bench.
- **Not an absolute global replay**: Independent sessions overlap normally on
  the shared virtual clock, but within-session gaps are relative to the
  previous turn's simulated completion rather than fixed wall-clock timestamps.
- **Timestamp semantics**: `reconstructed_gap = next_turn_first_user_ts - prev_turn_last_assistant_ts`
  is derived from client-side Claude Code JSONL event timestamps (not verified
  server-side request arrival times). Sessions with negative or missing gaps
  are excluded and counted in `CC_Bench_hybrid.json.meta.json`.

## Commands

```bash
# Prepare and validate
/opt/conda-envs/simulator/bin/python evaluation/tests/hybrid_test1_cc_bench/init.py --prepare-missing --json

# Run with SimpleHYBRID
/opt/conda-envs/simulator/bin/python evaluation/tests/hybrid_test1_cc_bench/run.py --prepare-missing

# Optional controlled LRU comparison (identical workload & closed-loop gaps)
/opt/conda-envs/simulator/bin/python evaluation/tests/hybrid_test1_cc_bench/run.py --policy LRU

# List runs
python3 evaluation/list_runs.py --test hybrid_test1_cc_bench
```

Note: Virtual prefill time in `vllm/simulator/simulator.py` uses total prompt
length without subtracting cached prefix tokens; report hit-rate metrics only.
