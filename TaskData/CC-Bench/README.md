# CC-Bench Inter-Turn Interval Log-Normal Estimation

This folder contains a reproducible script to estimate the log-normal
maximum-likelihood parameters (`mu`, `sigma`) of inter-turn intervals from
[`zai-org/CC-Bench-trajectories`](https://huggingface.co/datasets/zai-org/CC-Bench-trajectories),
following the procedure described in [`UniCache.md`](../../UniCache.md)
(Sections 4.1 and 6.1).

## Dependencies

- Python `>= 3.9` (repo target: `>=3.9,<3.13`)
- `datasets` (loads from Hugging Face Hub)
- `numpy` (array and percentile computations)

Install if missing:

```bash
pip install datasets numpy
```

## Inspected Dataset Schema

Inspected against `zai-org/CC-Bench-trajectories`:

- **Revisions**: `main` and `v1.1` (`792c6d3221db4d9ed475702ed61a176dd8948152`)
  contain **370** rows (74 tasks × 5 models); `v1.0`
  (`a435706701803d70345f79fbb688f8907df662fc`) contains **260** rows. The
  dataset card YAML `num_examples` still lists `260` on `main`/`v1.1`.
- **Config / Split**: Single config `default`, single split `train`
  (`train.parquet`).
- **Row granularity**: Each row is one trajectory/session (not one turn) with
  columns: `id`, `task_id`, `trajectory`, `model_name`, `task_category`,
  `user_messages`, `assistant_messages`, `total_input_tokens`,
  `total_output_tokens`, `total_tokens`, `tool_calls`, `tool_failures`,
  `failure_rate`.
- **Trajectory representation**: `trajectory` is a JSON-encoded list of Claude
  Code event objects. On `main` (50,966 events total):
  - `type`: `assistant` (31,411), `user` (19,409), `summary` (74),
    `system` (72).
  - `timestamp`: ISO-8601 UTC strings (`YYYY-MM-DDTHH:MM:SS.sssZ`) on 50,892
    events; all 74 `summary` events have no `timestamp` and no `sessionId`.
  - `sessionId`: 359/370 rows contain 1 unique `sessionId`; 11 rows contain
    2–4 distinct `sessionId` values (384 unique inner `sessionId`s total).
  - `isSidechain`: `true` on 1,887 `assistant` and 1,286 `user` events.
  - `user` event `message.content`: 18,249 `tool_result` entries, 967 plain
    strings, 193 `text` list entries.

## Usage

Default run (uses `main`, `default` config, `train` split, row-level `id`
grouping, `user` turn events, timestamp ordering, 80/20 whole-session split
with seed `42`):

```bash
python3 TaskData/CC-Bench/estimate_inter_turn_lognormal.py
```

Pin a revision and save the full JSON report:

```bash
python3 TaskData/CC-Bench/estimate_inter_turn_lognormal.py \
  --revision v1.1 \
  --split train \
  --train-fraction 0.8 \
  --seed 42 \
  --output-json TaskData/CC-Bench/cc_bench_lognormal_report.json
```

Useful alternative configurations:

```bash
# Group by inner Claude Code sessionId and exclude sidechain events
python3 TaskData/CC-Bench/estimate_inter_turn_lognormal.py \
  --revision v1.0 \
  --session-scope event \
  --event-session-id-field sessionId \
  --event-types user \
  --exclude-sidechain

# Preserve raw trajectory list order so out-of-order negative gaps are excluded and counted
python3 TaskData/CC-Bench/estimate_inter_turn_lognormal.py \
  --ordering trajectory \
  --event-types user assistant
```

Run `--help` for all configurable field names (`--trajectory-field`,
`--session-id-field`, `--event-session-id-field`, `--timestamp-field`,
`--timestamp-unit`, `--event-type-field`, `--event-types`,
`--sidechain-field`, `--user-content-kind`, `--model-name`). Numeric
timestamps with `--timestamp-unit auto` fail loudly rather than guessing units.

## Converting CC-Bench for UniCache Evaluation

[`prepare_cc_bench_data.py`](prepare_cc_bench_data.py) converts
`zai-org/CC-Bench-trajectories` into the standard raw conversation JSON array
consumed by the unmodified `prepare_session_data.py` ->
`run_simulation.py` pipeline:

```bash
# 1. Convert CC-Bench trajectories (task-level held-out test split, synthetic timing)
python3 TaskData/CC-Bench/prepare_cc_bench_data.py \
  --revision v1.1 \
  --split train \
  --task-split test \
  --train-fraction 0.8 \
  --split-seed 42 \
  --output TaskData/CC-Bench/CC_Bench_test.json

# 2. Tokenize with the unmodified UniCache session-data builder
/opt/conda-envs/simulator/bin/python prepare_session_data.py \
  --raw_data_path TaskData/CC-Bench/CC_Bench_test.json \
  --save_data_path TaskData/CC-Bench/Llama-3.1-8B-Instruct/CC_Bench_test_session_data.jsonl \
  --tokenizer_path models/Llama-3.1-8B-Instruct
```

Session IDs use the `alfred_ccbench_` prefix by default so unmodified
`SimpleHYBRID` routes blocks to `TaskType.MULTI_TURN_AGENTIC` (`agentic`
queue). A sibling `<output>.meta.json` sidecar records dataset revision/SHA,
task-ID split, event filtering counts, and `timing_mode: "synthetic"`.

See [`evaluation/tests/cc_bench_agentic/README.md`](../../evaluation/tests/cc_bench_agentic/README.md)
for the opt-in evaluation test configuration.

## Estimation Procedure & Reproducibility Caveat

- Positive consecutive inter-turn gaps are computed **in seconds** within each
  session after ordering turns.
- Data is split deterministically by **whole session/trajectory** (sorted IDs
  shuffled with `random.Random(seed)`). Never splits individual gaps.
- On the training partition only, the script computes the log-normal MLE:
  - `mu = mean(log(gap))`
  - `sigma = population_std(log(gap))` (`ddof=0`)
- Invalid, missing, zero, and negative gaps are excluded and counted explicitly.
- Published reference values in `UniCache.md` Section 6.1 are `mu=1.81` and
  `sigma=1.092` (natural log of intervals in seconds). These values are **not**
  hard-coded or tuned for here. Exact reproduction depends on using the same
  dataset revision, session grouping, turn/event filtering, timestamp field,
  ordering, and gap definition.
