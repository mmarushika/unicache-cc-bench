# `cc_bench_agentic` Evaluation Documentation

Reproducible **UniCache + CC-Bench agentic-only** evaluation setup built on the
unmodified `prepare_session_data.py` and `run_simulation.py` pipeline, following
the conventions of [`evaluation/tests/hybrid_test1_baseline/`](../hybrid_test1_baseline/README.md).

> **Scope notice**: CacheWise implementation and comparative UniCache–CacheWise
> evaluation are **out of scope / future work**. Recorded-timestamp replay is
> **not implemented** here; both tests use **synthetic timing only**.

---

## 1. Dataset Provenance & Task-Level Split

- **Source dataset**: [`zai-org/CC-Bench-trajectories`](https://huggingface.co/datasets/zai-org/CC-Bench-trajectories)
- **Revision / commit SHA**: `v1.1` (`792c6d3221db4d9ed475702ed61a176dd8948152`),
  config `default`, split `train` (`370` rows: `74` tasks × `5` models).
  *(The dataset card YAML `num_examples` still lists `260`, which corresponds
  to `v1.0`.)*
- **Task-level train/test split** (`--task-split test --train-fraction 0.8 --split-seed 42`):
  Splits unique `task_id` values so all 5 model variants of a task stay in the
  same partition:
  - Train: `59` tasks (`295` rows)
  - Held-out test: `15` tasks (`75` rows): `[2, 8, 9, 12, 13, 14, 21, 22, 25, 35, 38, 39, 41, 59, 70]`
- **Deterministic fixed subsets** (`--task-subset-seed 42`, numeric `task_id`
  sort before shuffle, independent of evaluation results):
  - **Primary (`cc_bench_agentic`, size 6)**: `['25', '59', '22', '21', '70', '41']` (`30` source rows → `33` emitted session segments, `991` turns)
  - **Small (`cc_bench_agentic_small`, size 2)**: `['25', '59']` (`10` source rows → `11` emitted session segments, `349` turns; strictly nested inside primary)

---

## 2. Conversion Rules, Filtering & Information Loss

Implemented in [`TaskData/CC-Bench/prepare_cc_bench_data.py`](../../../TaskData/CC-Bench/prepare_cc_bench_data.py):

- **Event filtering**:
  - Kept: `user` and `assistant` events (unless excluded below).
  - Dropped by default (counted in `<output>.meta.json`): `summary` (no `timestamp`/`sessionId`), `system` (`compact_boundary` triggers segment split), `isSidechain: true` (opt-in `--include-sidechain`), `isMeta: true` (local-command caveats), `isApiErrorMessage: true` (`<synthetic>` errors), and `thinking` content blocks (opt-in `--include-thinking`).
- **Tool serialization**:
  - `tool_use` blocks → `[tool_use name=<name> id=<id>]\n<canonical sorted JSON input>`
  - `tool_result` blocks → `[tool_result tool_use_id=<id> is_error=<bool>]\n<flattened content>`
- **Role mapping & strict alternation**:
  - Unmodified `prepare_session_data.py` requires strictly alternating `user`/`assistant` string turns.
  - Consecutive same-role events are merged with `\n\n`, leading `assistant` events before the first `user` are dropped, and a trailing unpaired `user` event is dropped.
- **Known information loss / uncertainties verified on the 75-row held-out test split**:
  - **Claude Code hidden system prompt & tool schemas** are not stored inside `trajectory`.
  - **`message.id` is not a clean 1:1 request-boundary key**: `3,552` duplicate main-chain `message.id` entries, including `279` non-contiguous repeats (e.g., row `68` `d18dbcb0` re-emits a branch sharing `parentUuid=4843ec4a` ~64 min later split into `[text]` + `[tool_use]`). Zero duplicate `message.id` pairs cross compaction boundaries.
  - **Branching & multi-`sessionId` rows**: `13` `parentUuid` branching points across the 75 test rows; `1` multi-`sessionId` row (`id=233`, task `39`, `Claude-Sonnet-4`, 2 `sessionId`s joined with `parentUuid=None` at event 19). Both chosen subsets (`['25', '59', '22', '21', '70', '41']`) have `rows_with_multiple_event_session_ids = 0`.
  - **Tool-call linkage (verified)**: `4,059` `tool_use` IDs and `4,059` `tool_result` IDs in the 75-row test split match **100%** (`0` unmatched). `10` assistant messages issue parallel `tool_use` calls; tool results arrive as separate `user` events (`0` events contain multiple `tool_result` blocks).
  - **Prefix-history invariant (verified on prepared primary JSONL)**: Across all `33` sessions and `958` consecutive turn pairs, `text_violations = 0` and `token_id_violations = 0`.
  - **Primary subset filtering counts**: `skipped_event_type=17`, `skipped_sidechain=260`, `skipped_meta=3`, `skipped_thinking_blocks=26`, `empty_serialized_events=26`, `dropped_trailing_user=5`, `merged_same_role_events=726`, `skipped_unknown_content_blocks=0`, `invalid_trajectory_json=0`.

---

## 3. Genuine Context Compaction & Long-Session Handling

Inspection of the 75-row held-out test split confirmed **genuine context
replacement**, not additive summaries:

- `10` test rows contain compaction (`11` `system`/`compact_boundary` events with `compactMetadata: {'trigger': 'auto', 'preTokens': ...}` and `parentUuid: null`, `logicalParentUuid: <prev>`; plus `1` legacy row, `id=123`, with `isCompactSummary: true` and `parentUuid: null` directly).
- The `isCompactSummary: true` `user` event replaces prior context (`"This session is being continued from a previous conversation that ran out of context. The conversation is summarized below:..."`).
- Because unmodified `prepare_session_data.py` always accumulates `conversations[:2*i-1]` within a single session, `--compaction-mode split` emits each compacted segment as a separate session (`<base_id>_seg0`, `<base_id>_seg1`, ...) with the summary prompt as turn 1 of the post-compaction segment, recording lineage in `<output>.meta.json`.

Impact across all **75 held-out test rows** (15 task IDs):

| Mode | Turns | Stored Input Tokens | Stored Output Tokens | Total Tokens | Rows > `max_model_len` (131072) |
|---|---:|---:|---:|---:|---:|
| Without compaction (`skip`) | 4,673 | 174,918,870 | 972,533 | 175,891,403 | **3** (`id=68`: 170,481; `id=69`: 137,981; `id=224`: 131,280) |
| With compaction (`split`) | 4,674 | 141,581,655 | 972,539 | 142,554,194 | **0** (max `123,817`, task `8`) |

Compaction splitting eliminates all 3 oversized sessions without raising
`max_model_len` or truncating individual prompts. In the primary 6-task subset,
3 rows are split into 6 segments (`id=123`: 38+10 turns, `id=126`: 65+1 turns,
`id=350`: 56+44 turns); in the small 2-task subset, `id=350` is split into
2 segments (56+44 turns).

---

## 4. Dataset Size & Memory Feasibility

Host resources inspected: `7.7 GiB` RAM (`4.5 GiB` available), `1.0 GiB` swap
(`1.0 GiB` used / `12 KiB` free), `5.5 GiB` free disk (`99%` used), `8` CPUs.

Measured on the 5-row uncompacted scratch sample (`48,962,921` tokens):
`460.5 MB` JSONL (**`9.41 bytes/token`** on disk). In CPython, `list[int]` token
IDs require ~**`36 bytes/token`** (28 B `int` + 8 B list pointer) before text
strings, dict overhead, and vLLM allocations.

| Workload | Task IDs | Source Rows | Sessions (Compacted) | Turns | Total Tokens | Disk JSONL | Est. `list[int]` RAM | Feasible? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Full held-out test split | 15 | 75 | ~85 | 4,674 | 142.55M | ~1.34 GB | ~5.13 GB | **No** (exceeds 4.5 GiB free RAM; swap full) |
| Primary (`cc_bench_agentic`) | 6 | 30 | 33 | 991 | 17.86M (actual) | **168.2 MB** (actual) | ~0.64 GB | **Yes** |
| Small (`cc_bench_agentic_small`) | 2 | 10 | 11 | 349 | 6.82M (actual) | **64.0 MB** (actual) | ~0.25 GB | **Yes** |

---

## 5. Agentic Classification & `alfred_` Prefix Workaround

Verified in [`vllm/core/block/prefix_caching_block.py`](../../../vllm/core/block/prefix_caching_block.py#L1019-L1035)
and [`vllm/simulator/output_simulator.py`](../../../vllm/simulator/output_simulator.py#L130-L143):

- Unmodified `SimpleHYBRID` classifies blocks as `TaskType.MULTI_TURN_AGENTIC`
  (`agentic` queue) **only** when `key_id.startswith("alfred_")`.
- `prepare_cc_bench_data.py` prefixes emitted IDs with `alfred_ccbench_` (and
  rejects `_turn_`, which is the delimiter in `OutputSimulator.parser_conv_key`).
- **Verified eviction behavior**: In an agentic-only workload where all blocks
  use the `agentic` queue, non-OPT `SimpleHYBRID` uses heap key
  `(last_accessed, -num_hashed_tokens, block_id, content_hash)` and takes the
  single-queue fast path in `_naive_evict` without invoking `calculate_priority`
  or `alpha_balance`—so it reduces to `LRU` (no eviction-policy changes made).

---

## 6. Synthetic Timing Assumptions

- **Current tests use synthetic timing only**:
  - Session start times: Poisson process (`lambda_rate: 1`, `seed: 42`, `task_id: 0`).
  - Within-session inter-turn gaps: `rng.lognormal(mean=1.81, sigma=1.092)`
    anchored to the *previous request's completion time*
    (`Simulator._maybe_schedule_next_turn` in [`vllm/simulator/simulator.py`](../../../vllm/simulator/simulator.py#L370-L410)).
- **Source & limitation**: `mu=1.81, sigma=1.092` are the fixed paper-reference
  values from `UniCache.md` Section 6.1 (derived from CC-Bench). Evaluating on
  held-out CC-Bench task IDs with those fixed parameters is **in-distribution**
  for timing, not independent held-out timing validation.

---

## 7. Future Recorded-Timing Design Note (Not Implemented)

1. **What CC-Bench timestamps actually represent (verified vs. unresolved)**:
   - *Verified*: ISO-8601 UTC strings on Claude Code JSONL persistence events
     (`user`, `assistant`, `system`), absent on `summary` events. `requestId`
     exists on only `462 / 50,966` events (`9 / 370` rows, all `Claude-Sonnet-4`).
     `72 / 370` rows contain ≥4 consecutive cross-type event pairs within `2 ms`
     (e.g., row `158` logs 16 alternating events within `1 ms`), and `2,423`
     consecutive `user`→`assistant` pairs have `delta = 0 ms`.
   - *Unresolved*: Neither the HF repo nor `UniCache.md` specifies whether each
     timestamp is HTTP send time, first-token time, completion/flush time, or
     tool-completion time.
2. **Candidate within-session reconstruction (assumption-dependent)**:
   - `<output>.meta.json` stores a **non-authoritative diagnostic**
     `relative_timeline` (`replay_enabled: false`) per emitted segment with
     `offset_s` from segment start, `kind` (`user_prompt`, `tool_result`,
     `assistant_text`, `assistant_tool_use`, `compact_summary`), `msg_id`,
     `tool_ids`, and `parallel_tu`.
   - Reconstructing model request arrivals requires an explicit, agreed boundary
     rule (e.g., grouping contiguous same-`message.id` assistant chunks, handling
     parallel `tool_use` / sequential `tool_result` pairs, filtering replayed
     branches and `≤2 ms` bursts) and validating against proxy/API logs.
3. **Mismatch between paper definition and current simulator**:
   - `UniCache.md` Section 4.1 defines inter-turn intervals as **arrival-to-arrival**
     gaps between consecutive turns.
   - `vllm/simulator/simulator.py` currently schedules `turn_{k+1}` at
     `finished_ts + wait_time` (completion-anchored), and `init_heap` only pushes
     turn 1 of each session.
4. **Required simulator changes for future recorded/reconstructed replay**:
   - Extend `data_parser.py` (or a sidecar loader) to attach per-turn
     `arrival_offset_s` (and optional compaction/tool metadata) to each turn.
   - Update `Simulator.init_heap` (or `_maybe_schedule_next_turn`) in
     `vllm/simulator/simulator.py` to support an opt-in arrival-schedule mode:
     for each session, generate `session_start_t` via Poisson arrivals, shift
     every turn by `session_start_t + arrival_offset_s`, and enqueue turns onto
     `simulation_future_requests` independently of prior turn completion (allowing
     overlapping/queued requests within a session).
   - Add FCFS admission/processing-order, preemption, ignored-request, and
     eviction-count logging so UniCache and future CacheWise runs share the exact
     same frozen schedule and can detect any policy-induced execution divergence.
5. **Global timeline, inter-session spacing & concurrency**:
   - Generate a single frozen `{session_id: start_time}` table via Poisson
     arrivals (`lambda_rate`, fixed `seed`) and shift each session's relative
     offsets rigidly so within-session gaps remain intact.
   - Concurrency and cache contention are controlled by `lambda_rate`,
     `max_num_seqs`, and any trace-duration cutoff (`max_trace_duration` is
     currently commented out in `simulator.py`). Both UniCache and future
     CacheWise must consume this exact frozen schedule unchanged.

---

## 8. Test Configurations & Comparison

| Setting | Primary (`cc_bench_agentic`) | Small (`cc_bench_agentic_small`) |
|---|---|---|
| Config file | `evaluation/tests/cc_bench_agentic/config.yaml` | `evaluation/tests/cc_bench_agentic_small/config.yaml` |
| Task subset (`seed=42`) | 6 task IDs: `['25', '59', '22', '21', '70', '41']` | 2 task IDs: `['25', '59']` |
| Model / tokenizer | `models/Llama-3.1-8B-Instruct` | Identical |
| Eviction policy | `SimpleHYBRID` (unmodified) | Identical |
| Block size / `max_model_len` | `16` / `131072` | Identical |
| GPU / CPU blocks / `max_num_seqs` | `50000` / `100000` / `32` | Identical |
| `ttft` / `tpot` | `3.9e-05 * (batch_size ** 0.997) * (max_len ** 1.014)` / `0.01` | Identical |
| Synthetic timing | `lambda_rate=1`, `mu=1.81`, `sigma=1.092`, `seed=42` | Identical |
| Compaction mode | `split` | Identical |
| Env vars | `VLLM_USE_V1=0`, `PYTHONHASHSEED=0` | Identical |

---

## 9. Environment, Dependencies & Exact Commands

Environment verified: `/opt/conda-envs/simulator/bin/python` (`transformers 4.53.2`,
`datasets 3.0.2`, `numpy 2.2.6`, `ijson 3.6.0`, `PyYAML 6.0.3`, `tqdm 4.70.1`).
Offline unit tests also run under system `python3`.

```bash
# Unit tests (offline, no HF download or weights required)
python3 -m unittest -v tests.evaluation.test_cc_bench_converter tests.evaluation.test_cc_bench_lognormal tests.evaluation.test_eval_setup

# Smaller test: prepare + validate + run end-to-end
/opt/conda-envs/simulator/bin/python evaluation/tests/cc_bench_agentic_small/init.py --prepare-missing --json
/opt/conda-envs/simulator/bin/python evaluation/tests/cc_bench_agentic_small/run.py --prepare-missing

# Primary test: prepare + validate + run end-to-end
/opt/conda-envs/simulator/bin/python evaluation/tests/cc_bench_agentic/init.py --prepare-missing --json
/opt/conda-envs/simulator/bin/python evaluation/tests/cc_bench_agentic/run.py --prepare-missing

# Discover all completed runs via the existing framework
python3 evaluation/list_runs.py
python3 evaluation/list_runs.py --test cc_bench_agentic_small
python3 evaluation/list_runs.py --test cc_bench_agentic
```

---

## 10. Verified Execution Results

### Unit tests
- Command: `python3 -m unittest -v tests.evaluation.test_cc_bench_converter tests.evaluation.test_cc_bench_lognormal tests.evaluation.test_eval_setup`
- Result: **`Ran 23 tests in 0.198s — OK`**

### End-to-end evaluation runs

| Test | Run ID | Sessions | Turns (Requests) | Max Input Tokens | JSONL Bytes | Global Tokens | Hit Tokens | Recomputed Tokens | Global Hit Rate | Avg Hit Rate | Sim Time | Total Time | Exit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cc_bench_agentic_small` | `20261226T110323Z-unicache-baseline-SimpleHYBRID-bd93e202` | 11 | 349 | 64,694 | 64,001,168 | 6,816,932 | 6,537,280 | 279,652 | **0.9590** | 0.9133 | 97.15 s | 3m53s | `0` |
| `cc_bench_agentic` (primary) | `20261226T110842Z-unicache-baseline-SimpleHYBRID-3db27773` | 33 | 991 | 73,885 | 168,155,672 | 17,857,036 | 17,238,160 | 618,876 | **0.9653** | 0.9181 | 247.63 s | 7m14s | `0` |

Provenance SHA-256 digests:
- Small JSONL: `f3ed7b437873fc0f94d6645aab2bd9dda7c49e7525bbdfff2d219f842b445b81`
- Primary JSONL: `63a0f64042e6d0cf81e780382bb100123cdc27f2e8af4728a6239c4f6e98c0a1`

---

## 11. Available Metrics & Simulator Limitations

- **Usable metric**: `global_hit_rate` (`global_hit_tokens_num / global_tokens`),
  computed in `vllm/core/scheduler.py` (`len(common_computed_block_nums) * block_size`
  on each request's first schedule call; partial trailing blocks excluded).
- **Not valid for policy comparisons**: Virtual prefill time in
  `vllm/simulator/simulator.py` evaluates `ttft_expr` using total `max_len`
  without subtracting cached prefix tokens. Do **not** make latency, QTTFT,
  throughput, or session-completion-time claims. `metrics.json` sets
  `latency_metrics_valid: false`.
- **Unobserved in `summary.json`**: Per-request preemption/re-prefill hits,
  eviction counts, admission order, and ignored requests are not emitted by the
  unmodified simulator.
- **Unmodified baselines**: `prepare_session_data.py`, `run_simulation.py`,
  eviction policies, hardcoded `mu`/`sigma`, `hybrid_test1_baseline`, and
  `datasets/registry.yaml` are unchanged.
- **Future work**: CacheWise implementation, comparative UniCache–CacheWise
  evaluation, and arrival-to-arrival recorded-timestamp replay remain future work.
