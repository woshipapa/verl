# ClockStrider on eight GPUs for RL

This package contains offline scheduler checks, candidate selection and measurement validators. It does not start workers, download weights, authorize a clock write or certify a run. The active scope covers veRL, RollPacker and RLinf. Historical pilot evidence stays separate from this code.

## Entry points and evidence boundaries

- `pins.py`, `native.py` and `rollpacker.py` pin the dispatch and GRPO implementations. `framework.select` admits 16 visible requests and implements the five arms for the fixed allocation study. Its RLinf path uses the earlier fixed four-rollout and four-trainer allocation. Do not substitute this path for the dynamic scheduler.
- `upstream.dynamic` verifies and loads the independent upstream transition paths. The CPU tests run RollPacker's scale-down, migration, stop and early-batch methods, and RLinf's manager and scheduling loop. The fixtures stand in for RPC, channels and tensors. They measure neither throughput nor migration cost.
- `continuation.py` validates the full prefix, remaining budget, sampler, causal log probabilities and cache transfer. The default contract rejects a truncated prefix. The diagnostic `v1-suffix` conversion requires an explicit choice. Any corrected hardware comparison needs a new symmetric registration for all arms and separate disclosure from unmodified Native.
- `projection.py` fixes one conditional forecast per visible sequence before comparing thresholds. It models one token per live sequence per tick and checks exact KV position conservation. It requires all requests admitted with at least one token per slot. Only complete groups may begin early training. Runtime revalidation discards stale actions.
- `transition.py` prices a conditional remaining-length forecast, TP-aligned allocation, migration of displaced groups, and the full rollout, overlapping decode and training, and final update. Reserve the entire padded context. Charge occupied pages including verification traffic. Keep the observed upstream route for Native and L2-only. Recheck live assignments at the transition before moving any cache. A projected route is an offline candidate.
- `physics.py` separates sparse training and holdout observations. `policy.py` charges both clock edges, device idle energy and the overlapping paths at their shared join. `feedback.py` consumes completed phase summaries in L2. Clear warmup state at the measurement boundary. `queue.py` serializes changed targets through a caller-provided authenticated writer and reconciles the physical journal.
- `metering.py` and `audit.py` check full-window energy, gross time, rank coverage, work equivalence and physical actions. A plan, a submitted request and a verified write are different events. A five-arm cell needs ten warmup rounds followed by fifty measured rounds per arm. Keep missing intervals empty and exclude held or partial runs. Static fixture tests cannot establish hardware equivalence or qualify a dynamic run.

## Offline reproduction

Use a dedicated Python environment with the selected upstream project's dependencies. Put the parent directory of this package and the matching upstream source tree on `PYTHONPATH`. Keep separate environments when framework versions conflict. The checked source revisions are in `pins.PINS`. Each test also checks the file digests of the entry points it uses. The vLLM checkout only needs to contain the Git objects for revision `dc1b4a6f1300003ae27f033afbdff5e2683721ce`.

```sh
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 RAY_USAGE_STATS_ENABLED=0
python -B -m unittest side_b_rl214.test_policy side_b_rl214.test_queue \
  side_b_rl214.test_audit side_b_rl214.test_continuation side_b_rl214.test_transition \
  side_b_rl214.test_projection
python -B -m side_b_rl214.test_rp_transition "$ROLLPACKER"
python -B -m side_b_rl214.test_rp_continuation "$ROLLPACKER" "$VLLM"
python -B -m side_b_rl214.test_ri_transition "$RLINF"
```

Keep assertions enabled. The continuation test deliberately reproduces a mismatch on the suffix-only accessor with synthetic tokens. It is a source-level regression test for that revision. It makes no claim about an untested engine or any pilot that did not trigger migration.

## Controller review and transfer evidence

The fixed allocation audit requires explicit `allocation="fixed"` and an empty
`migration_log` on every visit. It rejects overlap of the gross energy intervals,
including endpoint overhangs between arms or across the warmup boundary.
Preserve a contaminated block in full. Do not trim gross counter deltas by
fitting idle power. `mean_T_s` is seconds per visit and `mean_E_kJ` is whole-device
kJ per visit. `mean_E_saved_kJ` is Native minus the selected arm on the same 50
indices. `pairs_vs_native` holds the individual comparisons. Cell percentages
use ratios of means.

The feedback price sums the guarded offers for the actual requested vector and
charges the whole-board residual once even if the width is unchanged. An
expired or losing proposal is vetoed. A previously vetoed rank stays at Boost.
Actions and outcomes are separate. The disjoint action accounting is
`evals = step_downs + rollbacks + veto_only + holds`. A step down or rollback can
also trigger another veto. `vetoes` counts every veto, `rollbacks_or_vetoes`
counts the union, and `step_down_vetoes` and `rollback_vetoes` identify overlap.
A requested action needs independent hardware confirmation.

For dynamic candidates, use `migration.callbacks` for stop-before-resume
ordering and `migration.verify_moves` for the requested, observed and received
state. Retain independent engine observations. The verifier checks complete
prefix, remaining budget, token-by-token behavior log probabilities, owner
history, KV/RNG snapshots, and query and causal-pair coverage of all 36 layers.
Never fill missing traces with a planner estimate. Without these observations,
a dynamic row stays on hold. A successful CPU test grants no live admission.
Keep any explicitly corrected contract separate and symmetric across arms.

Run the additional CPU probes with assertions enabled.

```sh
python -B -m unittest side_b_rl214.test_boundary side_b_rl214.test_migration
python -B -m side_b_rl214.test_ri_continuation "$RLINF"
python -B -m side_b_rl214.test_ri_resize "$RLINF"
```

The RollPacker transition fixture exercises immediate, delayed and missing
callbacks, an explicit empty reply control and a queued data object. It stops
at the next prompt boundary. The RLinf fixture uses the real scheduler and
both managers with synthetic channel traffic. It tests the default wait before
the final iteration as well as the disabled control. The continuation probe
uses the pinned schema and isolated worker methods with engine replies supplied
by the fixture. Expected source failures are regression evidence. They do not
authorize changing the unmodified reference.
