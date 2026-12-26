# UniCache Team Work and Experiment Plan

**Last updated:** 2026-12-26

This document summarizes the work completed in this repository and the reproducible
experiment plan for the next project phase. It separates verified implementation and
results from paper-reproduction claims that are not currently supported.

## 1. Executive Summary

The repository now has:

- a reproducible six-workload hybrid baseline;
- a CC-Bench dataset conversion and validation pipeline;
- agentic-only primary and small CC-Bench evaluation tests;
- a controlled Hybrid test replacing ALFRED with CC-Bench;
- SHA-256-verified closed-loop inter-turn replay for CC-Bench;
- machine-readable run metadata and hit-rate results;
- offline unit tests covering conversion, timing, configuration, and replay safeguards.

Most work has focused on building a defensible local evaluation harness. It does not
yet contain an exact reproduction of the UniCache paper figures or tables. The paper
and private trace values cannot be mapped to scripts from repository evidence alone.

## 2. Motivation and Relationship to CacheWise

### 2.1 Motivation

The central motivation for this work is to establish a reliable experimental foundation
for evaluating KV-cache management under multi-turn coding-agent workloads.

Coding agents differ from conventional single-turn conversational workloads. They
interact with tools, accumulate context across multiple turns, and repeatedly reuse
portions of their conversation history. Their request sequences and timing
characteristics can therefore influence cache reuse and eviction behaviour.

The existing UniCache hybrid baseline includes AgentBank ALFRED as its agentic
workload. However, the agentic timing configuration uses parameters derived from
CC-Bench rather than timing observations from the ALFRED workload itself. This
introduces a cross-domain assumption: coding-agent timing characteristics are applied
to a different agentic task distribution.

Using CC-Bench directly addresses part of this limitation. It provides coding-agent
trajectories that can be converted into UniCache's session format, allowing the
evaluation to use coding-agent content and reconstructed inter-turn timing from the
same source.

The resulting experiments provide a basis for investigating:

- Prefix reuse across consecutive agent turns.
- Cache hit behaviour under coding-agent workloads.
- The effect of inter-turn timing on cache retention and reuse.
- The behaviour of UniCache's existing agentic eviction logic under a different
  agentic workload.

### 2.2 How This Work Relates to CacheWise

UniCache and CacheWise address complementary aspects of agentic KV-cache management.

UniCache provides the underlying caching and eviction framework. Its existing
evaluation uses workload-level timing assumptions, such as fixed log-normal
inter-turn distributions, to model the arrival of subsequent agent turns.

CacheWise explores a more execution-aware approach: using tool-conditioned and
execution-specific information to predict future tool-call behaviour and inform
cache-management decisions.

This distinction matters because a fixed inter-turn distribution describes workload
behaviour statistically, whereas execution-specific prediction attempts to capture
information about the particular agent execution.

The work in this repository contributes to that broader direction in three ways:

1. **Agentic workload integration:** CC-Bench provides a coding-agent workload that
   can be used consistently across caching experiments.
2. **Recorded timing exploration:** The reconstructed inter-turn gaps allow
   experiments with observed client-side event intervals instead of relying
   exclusively on synthetic log-normal timing.
3. **Evaluation infrastructure:** The baseline, workload preparation pipeline,
   reproducible run artifacts, and policy-comparison framework provide a foundation
   for evaluating different cache-management approaches under common workloads.

### 2.3 Scope Boundary

The current implementation is an evaluation and workload-integration effort, not an
implementation or reproduction of CacheWise.

In particular:

- The existing `SimpleHYBRID` policy remains unchanged.
- No CacheWise predictor or execution-aware eviction policy has been integrated.
- Reconstructed CC-Bench gaps are used for closed-loop scheduling; they are not
  treated as verified server-side execution durations or predictor ground-truth
  labels.
- The current experiments primarily establish hit-rate behaviour and workload
  characteristics. They do not yet validate execution-aware prediction or its
  potential benefit to eviction decisions.

A subsequent CacheWise evaluation can build on this infrastructure by comparing the
existing UniCache policies and CacheWise-informed decisions using identical workloads,
cache capacities, and request schedules.

The intended progression is therefore:

1. Establish a reproducible UniCache evaluation baseline.
2. Introduce coding-agent workloads and investigate their cache-reuse behaviour.
3. Establish comparable policy evaluations under common workloads and schedules.
4. Integrate and evaluate execution-aware prediction as a separate contribution.

This separation allows improvements from workload selection, timing assumptions, and
predictive cache management to be evaluated independently rather than conflated.

## 3. What Has Been Implemented

### 3.1 Hybrid baseline

[hybrid_test1_baseline](/workspace/UniCache/evaluation/tests/hybrid_test1_baseline)
provides a repeatable baseline based on the existing six-category Hybrid test1 mix:

1. `AgentBank_apps`
2. `Codeparrot`
3. `mashqa`
4. `ToolBench`
5. `AgentBank_alfred`
6. `ShareGPT`

Fixed configuration:

- model/tokenizer: `Llama-3.1-8B-Instruct`
- policy: `SimpleHYBRID`
- block size: `16`
- GPU blocks: `50,000`
- CPU blocks: `100,000`
- maximum model length: `131,072`
- maximum sequences: `32`
- virtual time enabled
- task and session seed: `42`

The baseline runner:

- validates model/config/session artifacts;
- prepares missing session data through existing pipelines;
- writes resolved config and task files;
- invokes `run_simulation.py`;
- records stdout, exit status, metadata, and normalized metrics;
- appends a machine-readable entry to `evaluation/results/index.jsonl`.

This is a project baseline, not an exact reproduction of private paper traces or the
paper's three trace mixes.

### 3.2 CC-Bench ingestion and conversion

[prepare_cc_bench_data.py](/workspace/UniCache/TaskData/CC-Bench/prepare_cc_bench_data.py)
converts `zai-org/CC-Bench-trajectories`, revision `v1.1`, to the repository's standard
raw conversation format.

Implemented safeguards and behaviors include:

- task-level train/test splitting;
- deterministic task/subset selection;
- user/assistant and tool-block serialization;
- strict alternation checks;
- DAG reconstruction for the longest/primary event branch;
- handling of duplicate message IDs and branching;
- sidechain, meta, thinking, and API-error filtering;
- splitting sessions at genuine context compaction boundaries;
- maximum-model-length validation;
- provenance and filtering metadata in JSON sidecars.

Session IDs use the `alfred_ccbench_` prefix so the existing
`SimpleHYBRID` agentic classification recognizes them.

### 3.3 Recorded-gap closed-loop replay

The hybrid CC-Bench replacement uses reconstructed inter-turn gaps instead of
random log-normal scheduling:

```text
next_turn_arrival = previous_turn_finish + reconstructed_gap
reconstructed_gap = next_turn_first_user_timestamp
                    - previous_turn_last_assistant_timestamp
```

The timing implementation:

- writes a per-session timing sidecar;
- records the SHA-256 digest of the tokenized session JSONL;
- validates session count and turn/gap keys before simulation;
- rejects missing, negative, non-numeric, non-finite, and mismatched gaps;
- uses reconstructed gaps when present and falls back only to existing task behavior
  for workloads without a timing sidecar.

This is closed-loop replay, not global wall-clock replay. Independent sessions are
overlaid on the simulator clock, while follow-up turns are anchored to the completion
of the previous simulated turn.

The timing change is in
[simulator.py](/workspace/UniCache/vllm/simulator/simulator.py).

### 3.4 Evaluation framework

The repository now contains an evaluation run layout under
[evaluation/](/workspace/UniCache/evaluation):

- baseline test;
- CC-Bench agentic-only test;
- small CC-Bench smoke test;
- controlled hybrid replacement test;
- repeated run directories with provenance;
- a run-listing utility.

Each end-to-end run stores:

- resolved configuration;
- resolved task configuration;
- run command and platform metadata;
- simulator stdout;
- exit code;
- raw and normalized metrics;
- a run index entry.

### 3.5 Validation coverage

The offline unit suite passed **27 tests** with **1 dependency-related skip**:

```bash
python -m unittest discover -s tests/evaluation -p 'test_*.py' -v
```

Coverage includes:

- CC-Bench DAG reconstruction;
- negative-gap and incomplete-gap exclusion;
- compaction splitting;
- SHA-256 and sidecar consistency;
- oversized-turn trimming;
- log-normal estimation behavior;
- fixed baseline configuration;
- session-data inspection;
- run ID validation;
- preparation dependencies and dry runs.

## 4. Verified Results

### 4.1 Hybrid baseline

Run:

- `20261224T210017Z-unicache-baseline-SimpleHYBRID-2fada05d`

Measured:

- global hit rate: **70.3896%**
- average per-request hit rate: **58.9619%**
- hit tokens: **39,358,592**
- total prompt tokens: **55,915,378**
- requests: **28,682**
- exit code: `0`

Full artifacts:
[20261224T210017Z-unicache-baseline-SimpleHYBRID-2fada05d](/workspace/UniCache/evaluation/results/hybrid_test1_baseline/20261224T210017Z-unicache-baseline-SimpleHYBRID-2fada05d)

### 4.2 Controlled Hybrid replacement with CC-Bench

Run:

- `20261226T155811Z-unicache-baseline-SimpleHYBRID-ff2b6c36`

Measured:

- global hit rate: **61.3675%**
- average per-request hit rate: **47.7051%**
- hit tokens: **36,047,920**
- total prompt tokens: **58,741,046**
- requests: **10,978**
- exit code: `0`

This run keeps the same five other workloads and SimpleHYBRID settings while replacing
ALFRED with a closed-loop CC-Bench trace. It is a controlled configuration and
workload substitution, but it is **not a request-count-matched comparison**: the
baseline contains 28,682 requests, whereas the CC-Bench replacement contains 10,978.
Consequently, differences in aggregate hit-rate results should not be attributed
solely to the identity of the agentic workload. The request-volume difference is an
important qualification when interpreting the results.

This is not an exact paper experiment.

Full artifacts:
[20261226T155811Z-unicache-baseline-SimpleHYBRID-ff2b6c36](/workspace/UniCache/evaluation/results/hybrid_test1_cc_bench/20261226T155811Z-unicache-baseline-SimpleHYBRID-ff2b6c36)

### 4.3 CC-Bench agentic-only runs

| Test | Sessions | Requests | Global hit rate | Average hit rate | Exit |
|---|---:|---:|---:|---:|---:|
| Small | 11 | 349 | 95.8977% | 91.3274% | 0 |
| Primary | 33 | 991 | 96.5343% | 91.8078% | 0 |

Small run:
[20261226T124840Z-unicache-baseline-SimpleHYBRID-f3fcb6df](/workspace/UniCache/evaluation/results/cc_bench_agentic_small/20261226T124840Z-unicache-baseline-SimpleHYBRID-f3fcb6df)

Primary run:
[20261226T110842Z-unicache-baseline-SimpleHYBRID-3db27773](/workspace/UniCache/evaluation/results/cc_bench_agentic/20261226T110842Z-unicache-baseline-SimpleHYBRID-3db27773)

The primary subset contains task IDs `[25, 59, 22, 21, 70, 41]`.
The small subset contains `[25, 59]` and is intentionally nested inside the primary.
Both use synthetic log-normal timing with `mu=1.81`, `sigma=1.092`.

## 5. Metrics and Known Limitations

### Usable metrics

- `global_hit_rate`
- `average_hit_rate`
- hit and total token counts
- request counts
- simulation wall time and raw summary values

### Not usable for policy comparison

The simulator's virtual prefill calculation currently uses total prompt length and does
not subtract already-cached prefix tokens. Therefore:

- TTFT claims;
- throughput claims;
- latency claims;
- session-completion-time claims;
- any comparison based on `global_time` or `simulation_time`

must not be reported as policy-valid until this calculation is corrected.

### Replay limitations

- Synthetic agentic tests use fixed paper-reference timing rather than a held-out
  independent timing sample.
- Reconstructed timestamp replay uses client-side Claude Code event timestamps.
- Server receive, first-token, and completion semantics are not established.
- The hybrid closed-loop replacement is completion-anchored, not an absolute global
  request-time replay.
- Compaction splitting can change the lineage of sessions and is intentionally
  documented as an implementation choice.

### Paper reproducibility

The repository does not contain:

- a paper PDF or experimental appendix;
- figure/table-to-script mappings;
- private traces;
- exact paper capacity conversion;
- complete baseline scripts for LeCaR or ARC;
- a checked-in offline OPT profile.

The existing `EVAL_MAP.md` is the authoritative reproducibility assessment.

## 6. Experiment Plan

### Phase A: correctness and reproducibility

1. Freeze the baseline and CC-Bench run configurations.
2. Preserve exact session JSONLs and timing sidecars via SHA-256 manifests.
3. Add repeated runs for at least three seeds.
4. Report confidence intervals across repeated runs.
5. Separate hit-rate and synthetic timing from latency claims.

Owner focus:

- trace/input provenance
- deterministic run identity
- artifact verification

### Phase B: policy comparison

Run the same frozen workload and schedule for every policy:

| Policy | Priority |
|---|---|
| LRU | required baseline |
| LFU | required baseline |
| FIFO | required baseline |
| WA | required baseline |
| LeCaR | required if implementation is locally supported |
| ARC | required if implementation is locally supported |
| OPT-Offline | required if a valid future-use profile can be generated |
| SimpleHYBRID | UniCache implementation |

For this phase:

- use identical `num_gpu_blocks`, `num_cpu_blocks`, block size, and task mix;
- reject policy/output mismatches instead of silently substituting a policy;
- preserve one common trace schedule;
- compare hit rate first;
- collect eviction, admission, re-prefill, and preemption metrics before latency.

### Phase C: hybrid replacement study

The primary controlled replacement experiment should compare:

1. Hybrid baseline with ALFRED;
2. same hybrid mix with CC-Bench;
3. optional LRU on the same CC-Bench replacement workload.

Do not compare against a run with a different schedule or cache capacity. When
interpreting the ALFRED-to-CC-Bench comparison, report the difference in total request
volume and token volume; the current runs are not request-count matched.

### Phase D: timing realism

Before treating CC-Bench timings as externally validated:

1. agree on request-arrival boundaries;
2. distinguish tool-result arrival from assistant completion;
3. handle duplicate message IDs and branches explicitly;
4. create an absolute or rigid frozen global schedule;
5. freeze session start times separately from follow-up turn offsets;
6. support queued turns independently of prior simulated completion;
7. add policy-invariant admission and execution logs;
8. validate synthetic timing against recorded timing distributions.

### Phase E: CacheWise integration and evaluation

Once the workload and policy-comparison foundations are sufficiently stable:

1. Define the execution-specific observations available to a CacheWise predictor.
2. Establish prediction targets and their timestamp semantics. Client-side event
   timestamps must not be treated as server-side execution labels without validation.
3. Integrate the predictor as a separate component without conflating it with the
   existing `SimpleHYBRID` implementation.
4. Compare the existing policies against CacheWise-informed cache-management
   decisions using the same frozen workloads, cache capacities, and request schedules.
5. Evaluate prediction quality separately from its effect on cache hit rate and
   other cache-management outcomes.
6. Collect the eviction, admission, re-prefill, and preemption diagnostics needed to
   explain any observed differences.

This phase is a proposed next step. The current repository work does not yet implement
or validate CacheWise prediction.

### Phase F: paper and external reporting

Only after the relevant evaluation phases:

- map local experiments to paper figures or tables with direct evidence;
- report exact workload, seed, capacity, model, policy, and metric definitions;
- include negative or inconclusive comparisons;
- mark synthetic and recorded replay separately;
- do not claim exact paper reproduction without matching traces and budgets.

## 7. Prioritized Next Actions

1. Fix virtual prefill-time accounting so cached prefix tokens are subtracted.
2. Add required per-request and per-eviction diagnostics.
3. Run LRU on the closed-loop hybrid workload as the first controlled comparison.
4. Define a frozen global replay schedule for the CC-Bench replacement.
5. Extend the run framework to multiple seeds and capacity sweeps.
6. Add policy matrices for the 50k-cache baseline and additional block counts.
7. Define CacheWise prediction targets and the execution data required to support them.
8. Resolve exact paper figure/table provenance before publishing numeric claims.

## 8. Key Commands

```bash
# Validate and run the hybrid baseline
python evaluation/tests/hybrid_test1_baseline/init.py --json
python evaluation/tests/hybrid_test1_baseline/run.py --prepare-missing

# Validate and run the closed-loop hybrid CC-Bench replacement
/opt/conda-envs/simulator/bin/python \
  evaluation/tests/hybrid_test1_cc_bench/init.py --prepare-missing --json
/opt/conda-envs/simulator/bin/python \
  evaluation/tests/hybrid_test1_cc_bench/run.py --prepare-missing

# Optional policy comparison
/opt/conda-envs/simulator/bin/python \
  evaluation/tests/hybrid_test1_cc_bench/run.py --policy LRU

# Run CC-Bench offline tests
python -m unittest discover -s tests/evaluation -p 'test_*.py' -v

# List completed runs
python evaluation/list_runs.py
python evaluation/list_runs.py --test hybrid_test1_cc_bench
python evaluation/list_runs.py --test cc_bench_agentic
python evaluation/list_runs.py --test cc_bench_agentic_small
```

## 9. Reference Documentation

- [Hybrid baseline](/workspace/UniCache/evaluation/tests/hybrid_test1_baseline/README.md)
- [Hybrid CC-Bench replacement](/workspace/UniCache/evaluation/tests/hybrid_test1_cc_bench/README.md)
- [Agentic CC-Bench test](/workspace/UniCache/evaluation/tests/cc_bench_agentic/README.md)
- [CC-Bench dataset utilities](/workspace/UniCache/TaskData/CC-Bench/README.md)
