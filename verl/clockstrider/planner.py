# Copyright 2026 Individual Contributor: ClockStrider frequency-aware co-design
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""ClockStrider planner arms, layered so each one adds exactly one mechanism.

================  ==========================================================  ===========
Arm               What it does                                                MHz locks
================  ==========================================================  ===========
``Native``        Upstream verl, unenhanced. Sparse frequency-oblivious        ``0``
                  linear token-cost anchors, ``get_seqlen_balanced_partitions``
                  across **all** active ranks, firmware boost everywhere.
``L1``            Placement only. Sparse frequency-aware consolidation picks   ``0``
                  ``K_active``; a frequency-weighted call to the same upstream
                  ``get_seqlen_balanced_partitions`` does the LPT assignment;
                  the vacated GPUs run a 1-step pipelined update overlap.
``L2``            Clocks only. Native placement plus the cost model's optimal   ``>0``
                  SM clock per phase, actuated through
                  ``DeltaLatestAsyncClock``.
``L1+L2``         Both: L1 placement, L2 clocks on active ranks, park clock     ``>0``
                  on vacated ranks.
``ClosedLoop``    ``L1+L2`` plus the online residual-slack controller.          ``>0``
================  ==========================================================  ===========

``Native`` and ``L1`` emit **zero** non-zero MHz targets by construction: every rank's
``locked_sm_mhz`` stays ``0``, which means "unlocked, firmware boost" — exactly what
stock verl leaves the hardware at. ``L1`` is therefore a pure placement ablation and
isolates the gain from consolidation from any clock effect.

The partition call really is upstream verl's. :func:`resolve_upstream_partitioner`
imports ``verl.utils.tensor.seqlen_balancing`` (or, on older checkouts,
``verl.utils.seqlen_balancing``) and, on hosts where importing the ``verl`` root is not
possible because ray/vLLM are absent, executes the Karmarkar-Karp functions straight out
of that same upstream source file. Either way the resolution path and the file's SHA-256
land in the plan's provenance, so a result can be audited back to the exact upstream
code that produced the partition.
"""

from __future__ import annotations

import ast
import hashlib
import heapq
import importlib
import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .async_dvfs import DeltaLatestAsyncClock
from .closed_loop import ClosedLoopConfig, ClosedLoopController
from .cost_model import (
    SparseFreqAwareCostModel,
    get_device,
    linear_token_anchor,
    synthesize_calibration,
)

__all__ = [
    "ARMS",
    "BARRIER_UTIL_FRAC",
    "PHASES",
    "PlannerConfig",
    "Plan",
    "RankAssignment",
    "active_indices",
    "build_plan",
    "estimate_iteration",
    "optimal_shard_mhz",
    "phase_shards",
    "phase_tokens",
    "resolve_upstream_partitioner",
    "shards_energy_j",
    "shards_latency_s",
]

ARMS: tuple[str, ...] = ("Native", "L1", "L2", "L1+L2", "ClosedLoop")

#: RL iteration phases that get their own clock target. ``slack_frac`` is how much of
#: the boost-clock latency the phase may give up: rollout is latency-critical, the
#: weight sync is bandwidth-bound and barely responds to clock, so it can give up a lot.
PHASES: dict[str, float] = {"rollout": 0.03, "train": 0.05, "weight_sync": 0.25}

#: A rank that finished its shard early still draws power while it waits on the phase
#: barrier (NCCL spin, polling kernels). Modelled as this fraction of saturating
#: occupancy at whatever clock the rank is locked to.
BARRIER_UTIL_FRAC: float = 0.05


#: The actor-to-rollout weight sync moves the *model*, not the batch, so its cost per
#: rank does not scale with how many rollout items that rank happened to own. Modelled
#: as one fixed-size, bandwidth-bound shard per rank that has any work at all.
WEIGHT_SYNC_SHARD: tuple[int, int] = (1024, 8192)


def phase_tokens(rollout_tokens: int, phase: str) -> int:
    """Resident tokens one micro-batch contributes in ``phase``.

    Rollout carries the full micro-batch; the update pass re-materialises roughly half of
    it at a time. ``weight_sync`` does not scale with batch content at all -- see
    :data:`WEIGHT_SYNC_SHARD` and :func:`phase_shards`.
    """
    if phase == "rollout":
        return max(1, int(rollout_tokens))
    if phase == "train":
        return max(1, int(rollout_tokens) // 2)
    return WEIGHT_SYNC_SHARD[1]


_UPSTREAM_MODULES = ("verl.utils.tensor.seqlen_balancing", "verl.utils.seqlen_balancing")
_UPSTREAM_RELPATHS = ("utils/tensor/seqlen_balancing.py", "utils/seqlen_balancing.py")
_EXTRACTED_FUNCS = ("karmarkar_karp", "get_seqlen_balanced_partitions")

_PARTITIONER_CACHE: tuple[Any, dict] | None = None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_from_source(path: Path):
    """Execute upstream's Karmarkar-Karp partitioner straight out of its source file.

    Used only when importing the ``verl`` package root fails (CPU-only hosts without
    ray/vLLM). The function bodies are upstream's, byte for byte -- they are selected
    from the parsed module and compiled unmodified, with ``heapq`` as their only
    dependency. Nothing else from the module is executed, so the module's own
    ``verl.protocol`` import never runs.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _EXTRACTED_FUNCS]
    found = {n.name for n in wanted}
    missing = set(_EXTRACTED_FUNCS) - found
    if missing:
        raise RuntimeError(f"{path} does not define {sorted(missing)}")
    module = ast.fix_missing_locations(ast.Module(body=wanted, type_ignores=[]))
    namespace: dict[str, Any] = {"heapq": heapq, "__name__": "verl_upstream_seqlen_balancing"}
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102  (upstream source, selected by AST)
    return namespace["get_seqlen_balanced_partitions"]


def resolve_upstream_partitioner(force_source: bool = False) -> tuple[Any, dict]:
    """Return ``(get_seqlen_balanced_partitions, provenance)`` from upstream verl."""
    global _PARTITIONER_CACHE
    if _PARTITIONER_CACHE is not None and not force_source:
        return _PARTITIONER_CACHE

    attempts: list[dict] = []
    if not force_source:
        for name in _UPSTREAM_MODULES:
            try:
                mod = importlib.import_module(name)
                fn = mod.get_seqlen_balanced_partitions
            except Exception as exc:  # noqa: BLE001  (fall through to source extraction)
                attempts.append({"module": name, "error": f"{type(exc).__name__}: {exc}"})
                continue
            source = inspect.getsourcefile(fn) or getattr(mod, "__file__", None)
            prov = {
                "resolution": "import",
                "module": name,
                "function": "get_seqlen_balanced_partitions",
                "source_path": str(source) if source else None,
                "sha256": _sha256(Path(source)) if source and Path(source).is_file() else None,
                "attempts": attempts,
            }
            _PARTITIONER_CACHE = (fn, prov)
            return _PARTITIONER_CACHE

    verl_root = Path(__file__).resolve().parents[1]
    for rel in _UPSTREAM_RELPATHS:
        path = verl_root / rel
        if not path.is_file():
            attempts.append({"source_path": str(path), "error": "not found"})
            continue
        try:
            fn = _extract_from_source(path)
        except Exception as exc:  # noqa: BLE001
            attempts.append({"source_path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        prov = {
            "resolution": "source-extract",
            "module": None,
            "function": "get_seqlen_balanced_partitions",
            "source_path": str(path),
            "sha256": _sha256(path),
            "extracted": list(_EXTRACTED_FUNCS),
            "attempts": attempts,
        }
        _PARTITIONER_CACHE = (fn, prov)
        return _PARTITIONER_CACHE

    raise RuntimeError(f"could not resolve upstream get_seqlen_balanced_partitions; attempts={attempts}")


# --------------------------------------------------------------------------- types


@dataclass
class RankAssignment:
    """One rank's share of an iteration."""

    rank: int
    item_indices: list[int] = field(default_factory=list)
    anchor_total: int = 0
    tokens: int = 0
    mean_seq_len: int = 0
    #: ``0`` means "unlocked, firmware boost" -- stock verl behaviour.
    locked_sm_mhz: int = 0
    role: str = "rollout"
    est_latency_s: float = 0.0

    def as_dict(self) -> dict:
        return {
            "rank": self.rank,
            "n_items": len(self.item_indices),
            "item_indices": list(self.item_indices),
            "anchor_total": self.anchor_total,
            "tokens": self.tokens,
            "mean_seq_len": self.mean_seq_len,
            "locked_sm_mhz": self.locked_sm_mhz,
            "role": self.role,
            "est_latency_s": round(self.est_latency_s, 6),
        }


@dataclass
class Plan:
    """A complete per-iteration placement + clock plan for one arm."""

    arm: str
    device_family: str
    world_size: int
    k_active: int
    assignments: list[RankAssignment]
    phase_targets: dict[str, dict[int, int]]
    overlap: dict
    partitioner: dict
    anchor_kind: str
    est_iteration_s: float
    est_iteration_j: float = 0.0
    controller: ClosedLoopController | None = None

    # ------------------------------------------------------------- queries
    def locked_targets(self) -> dict[int, int]:
        """Union of all non-zero MHz targets this plan asks for, newest phase wins."""
        out: dict[int, int] = {}
        for targets in self.phase_targets.values():
            for rank, mhz in targets.items():
                if int(mhz):
                    out[int(rank)] = int(mhz)
        return out

    def nonzero_lock_count(self) -> int:
        """Number of distinct ranks this plan locks to an explicit non-zero clock."""
        return len(self.locked_targets())

    def vacated_ranks(self) -> list[int]:
        return [a.rank for a in self.assignments if a.role != "rollout"]

    # ------------------------------------------------------------- actuate
    def apply_phase(self, clock: DeltaLatestAsyncClock, phase: str) -> dict[int, int]:
        """Submit this phase's targets through the async actuator (never blocks)."""
        targets = self.phase_targets.get(phase)
        if not targets:
            return {}
        return clock.submit(targets)

    def as_dict(self) -> dict:
        doc = {
            "arm": self.arm,
            "device_family": self.device_family,
            "world_size": self.world_size,
            "k_active": self.k_active,
            "anchor_kind": self.anchor_kind,
            "assignments": [a.as_dict() for a in self.assignments],
            "phase_targets": {p: {str(r): int(m) for r, m in t.items()} for p, t in self.phase_targets.items()},
            "locked_targets": {str(r): int(m) for r, m in self.locked_targets().items()},
            "nonzero_lock_count": self.nonzero_lock_count(),
            "vacated_ranks": self.vacated_ranks(),
            "overlap": self.overlap,
            "partitioner": self.partitioner,
            "est_iteration_s": round(self.est_iteration_s, 6),
            "est_iteration_j": round(self.est_iteration_j, 4),
        }
        if self.controller is not None:
            doc["controller"] = self.controller.report()
        return doc


@dataclass(frozen=True)
class PlannerConfig:
    """Knobs shared by every arm."""

    #: Consolidation is accepted only while predicted makespan stays inside this
    #: fraction of the all-ranks makespan. 0.02 == "zero measurable slowdown".
    consolidation_slack: float = 0.02
    #: Smallest K_active the consolidation search may pick.
    min_k_active: int = 1
    #: Pass ``equal_size=True`` to the upstream partitioner when item count allows.
    equal_size: bool = False
    #: Pipeline depth of the vacated-GPU update overlap, in iterations.
    overlap_depth: int = 1
    #: Fraction of the next step's update shards pulled onto vacated GPUs.
    overlap_frac: float = 0.75
    closed_loop: ClosedLoopConfig = field(default_factory=ClosedLoopConfig)


# ----------------------------------------------------------------------- internals


def _item_tokens(item: Mapping[str, Any]) -> tuple[int, int]:
    seq_len = int(item.get("seq_len", item.get("prompt_len", 0)))
    gen_len = int(item.get("gen_len", item.get("max_tokens", item.get("response_len", 0))))
    return seq_len, gen_len


def phase_shards(items: Sequence[Mapping[str, Any]], indices: Sequence[int], phase: str) -> list[tuple[int, int]]:
    """``(seq_len, resident tokens)`` of each micro-batch a rank runs in ``phase``.

    A rank streams its shard as micro-batches, so its phase cost is the *sum* over them
    -- the same additive view ``rearrange_micro_batches`` takes upstream. Keeping the
    planner, the clock search and the simulator all on this one definition is what makes
    the frequency-weighted LPT assignment actually minimise the predicted makespan.

    ``weight_sync`` is the exception: one fixed shard per working rank, because the
    weights being broadcast are the same size however the batch was placed. Letting it
    scale with item count would make consolidation look artificially expensive.
    """
    if phase == "weight_sync":
        return [WEIGHT_SYNC_SHARD] if len(indices) else []
    out = []
    for idx in indices:
        seq_len, gen_len = _item_tokens(items[idx])
        out.append((max(1, seq_len), phase_tokens(seq_len + gen_len, phase)))
    return out


def shards_latency_s(model: SparseFreqAwareCostModel, shards: Sequence[tuple[int, int]], sm_mhz: int) -> float:
    return sum(model.predict_latency_s(s, t, sm_mhz) for s, t in shards)


def shards_energy_j(model: SparseFreqAwareCostModel, shards: Sequence[tuple[int, int]], sm_mhz: int) -> float:
    return sum(model.predict_energy_j(s, t, sm_mhz) for s, t in shards)


def active_indices(item_indices: Sequence[int], phase: str, overlap: Mapping[str, Any] | None = None) -> list[int]:
    """Items a rank still has to run in ``phase`` after the 1-step overlap credit.

    The overlapped share of the update pass already ran one iteration early on the
    vacated GPUs, so the ``train`` phase has that much less left to do.
    """
    idx = list(item_indices)
    ov = dict(overlap or {})
    frac = float(ov.get("overlap_frac", 0.0)) if ov.get("enabled") else 0.0
    if phase == "train" and frac > 0.0 and idx:
        keep = max(1, int(round(len(idx) * (1.0 - frac))))
        return idx[:keep]
    return idx


def estimate_iteration(
    items: Sequence[Mapping[str, Any]],
    assignments: Sequence[RankAssignment],
    overlap: Mapping[str, Any] | None,
    model: SparseFreqAwareCostModel,
    phase_targets: Mapping[str, Mapping[int, int]] | None = None,
) -> dict:
    """Predict one full RL iteration: per-phase makespan and board energy.

    This is the single cost definition the whole package shares -- the consolidation
    search, the plan's reported makespan and the benchmark's per-step simulation all
    call it, so none of them can silently optimise a different objective.

    Each phase is bulk-synchronous: it ends when its slowest rank ends, and every other
    rank burns barrier-wait power until then. That wait is charged explicitly; it is the
    term a frequency-oblivious planner never sees. Vacated GPUs are charged as *busy*
    while they run their overlap shard and as idle/parked afterwards.

    ``phase_targets`` of ``None`` means firmware boost everywhere, i.e. the zero-lock
    arms.
    """
    device = get_device(model.device_family)
    barrier_tokens = max(1, int(device.cap_tokens * BARRIER_UTIL_FRAC))
    ov = dict(overlap or {})
    ov_on = bool(ov.get("enabled"))
    ov_items = {int(k): list(v) for k, v in dict(ov.get("overlap_items", {})).items()}

    phases: dict[str, dict] = {}
    total_s = 0.0
    total_j = 0.0
    overlap_hidden_s = 0.0
    for phase in PHASES:
        targets = dict((phase_targets or {}).get(phase, {}) or {})
        work: dict[int, tuple[float, float, int]] = {}
        span_s = 0.0
        for a in assignments:
            if a.tokens <= 0:
                continue
            mhz = int(targets.get(a.rank, 0))
            shards = phase_shards(items, active_indices(a.item_indices, phase, ov), phase)
            lat = shards_latency_s(model, shards, mhz)
            work[a.rank] = (lat, shards_energy_j(model, shards, mhz), mhz)
            span_s = max(span_s, lat)

        busy_j = barrier_j = idle_j = overlap_j = 0.0
        for lat, eng, mhz in work.values():
            busy_j += eng
            barrier_j += max(0.0, span_s - lat) * device.sustained_power_w(mhz, barrier_tokens)
        for a in assignments:
            if a.tokens > 0:
                continue
            mhz = int(targets.get(a.rank, 0)) or device.sm_mhz_max
            ov_shard = phase_shards(items, ov_items.get(a.rank, []), "train") if (ov_on and phase == "rollout") else []
            if ov_shard:
                lat = min(span_s, shards_latency_s(model, ov_shard, mhz))
                overlap_j += shards_energy_j(model, ov_shard, mhz)
                idle_j += max(0.0, span_s - lat) * device.sustained_power_w(mhz, barrier_tokens)
                overlap_hidden_s += lat
            else:
                idle_j += span_s * device.sustained_power_w(mhz, barrier_tokens)

        energy_j = busy_j + barrier_j + idle_j + overlap_j
        phases[phase] = {
            "span_s": round(span_s, 6),
            "energy_j": round(energy_j, 4),
            "busy_j": round(busy_j, 4),
            "barrier_wait_j": round(barrier_j, 4),
            "idle_rank_j": round(idle_j, 4),
            "overlap_j": round(overlap_j, 4),
        }
        total_s += span_s
        total_j += energy_j
    return {
        "phases": phases,
        "step_s": total_s,
        "step_j": total_j,
        "overlap_hidden_s": round(overlap_hidden_s, 6),
    }


def optimal_shard_mhz(
    model: SparseFreqAwareCostModel,
    shards: Sequence[tuple[int, int]],
    deadline_s: float,
    objective: str = "energy",
) -> int:
    """Lowest-energy lockable clock that still finishes ``shards`` by ``deadline_s``."""
    device = get_device(model.device_family)
    if not shards:
        return device.sm_mhz_max
    best_mhz, best_cost = device.sm_mhz_max, None
    for f in device.clock_grid():
        t = shards_latency_s(model, shards, f)
        if t > deadline_s * (1.0 + 1e-9):
            continue
        e = shards_energy_j(model, shards, f)
        cost = e * t if objective == "edp" else e
        if best_cost is None or cost < best_cost - 1e-12:
            best_cost, best_mhz = cost, f
    return int(best_mhz)


def _partition(partitioner, weights: Sequence[int], k: int, equal_size: bool) -> list[list[int]]:
    """Call upstream's partitioner and validate what it returns."""
    if k <= 0:
        raise ValueError("k_partitions must be positive")
    if len(weights) < k:
        raise ValueError(f"cannot split {len(weights)} items across {k} partitions")
    eq = bool(equal_size) and len(weights) % k == 0
    groups = partitioner(seqlen_list=[int(w) for w in weights], k_partitions=k, equal_size=eq)
    groups = [[int(i) for i in g] for g in groups]
    flat = sorted(i for g in groups for i in g)
    if len(groups) != k or flat != list(range(len(weights))):
        raise RuntimeError("upstream get_seqlen_balanced_partitions returned an invalid partition")
    return groups


def _fill_assignments(
    groups: Sequence[Sequence[int]],
    items: Sequence[Mapping[str, Any]],
    world_size: int,
    model: SparseFreqAwareCostModel,
) -> list[RankAssignment]:
    assignments: list[RankAssignment] = []
    for rank in range(world_size):
        group = list(groups[rank]) if rank < len(groups) else []
        tokens = 0
        anchor = 0
        seq_lens = []
        for idx in group:
            seq_len, gen_len = _item_tokens(items[idx])
            tokens += seq_len + gen_len
            anchor += linear_token_anchor(seq_len, gen_len)
            seq_lens.append(seq_len)
        mean_seq = int(sum(seq_lens) / len(seq_lens)) if seq_lens else 0
        est = shards_latency_s(model, phase_shards(items, group, "rollout"), 0) if group else 0.0
        assignments.append(
            RankAssignment(
                rank=rank,
                item_indices=group,
                anchor_total=anchor,
                tokens=tokens,
                mean_seq_len=mean_seq,
                locked_sm_mhz=0,
                role="rollout" if group else "idle",
                est_latency_s=est,
            )
        )
    return assignments


def _freq_weights(items: Sequence[Mapping[str, Any]], model: SparseFreqAwareCostModel) -> list[int]:
    """Frequency-aware per-item weights, in microseconds of predicted boost-clock time.

    Unlike the linear token anchor these are not proportional to token count: a long
    context costs more per token (KV re-reads), and the power-cap droop ceiling folded
    into the cost model means the marginal token is not free at high occupancy. Integers
    because upstream's Karmarkar-Karp expects integral weights.
    """
    weights = []
    for item in items:
        seq_len, gen_len = _item_tokens(item)
        tokens = max(1, seq_len + gen_len)
        latency = model.predict_latency_s(seq_len, tokens, 0)
        weights.append(max(1, int(round(latency * 1e6))))
    return weights


def _consolidate(
    partitioner,
    items: Sequence[Mapping[str, Any]],
    weights: Sequence[int],
    world_size: int,
    model: SparseFreqAwareCostModel,
    config: PlannerConfig,
) -> tuple[int, list[list[int]], list[RankAssignment], dict, dict]:
    """Pick the smallest ``K_active`` that does not lengthen the predicted iteration.

    Scored on the **full** iteration (rollout + update + weight sync, with the overlap
    credit the candidate's own vacated GPUs would earn), not on the rollout phase alone.
    Scoring only rollout is the trap here: a straggler-bound rollout is insensitive to
    ``K``, so a rollout-only score happily consolidates while the per-item update and
    weight-sync phases quietly double.
    """
    baseline_groups = _partition(partitioner, weights, world_size, config.equal_size)
    baseline = _fill_assignments(baseline_groups, items, world_size, model)
    base_est = estimate_iteration(items, baseline, None, model)
    budget = base_est["step_s"] * (1.0 + max(0.0, config.consolidation_slack))

    search: list[dict] = []
    best = (world_size, baseline_groups, baseline, {"enabled": False}, base_est)
    lo = max(1, int(config.min_k_active))
    for k in range(lo, world_size + 1):
        if len(weights) < k:
            continue
        groups = _partition(partitioner, weights, k, config.equal_size)
        assignments = _fill_assignments(groups, items, world_size, model)
        overlap = _overlap_plan(items, assignments, k, config)
        est = estimate_iteration(items, assignments, overlap, model)
        fits = est["step_s"] <= budget * (1.0 + 1e-12)
        search.append(
            {
                "k_active": k,
                "est_iteration_s": round(est["step_s"], 6),
                "est_iteration_j": round(est["step_j"], 4),
                "overlap_enabled": bool(overlap.get("enabled")),
                "within_budget": bool(fits),
            }
        )
        if fits:
            best = (k, groups, assignments, overlap, est)
            break
    k_active, groups, assignments, overlap, est = best
    meta = {
        "baseline_k": world_size,
        "baseline_iteration_s": round(base_est["step_s"], 6),
        "budget_s": round(budget, 6),
        "consolidation_slack": config.consolidation_slack,
        "scored_on": "full iteration (all phases, incl. 1-step overlap credit)",
        "search": search,
        "chosen_k_active": k_active,
        "chosen_iteration_s": round(est["step_s"], 6),
    }
    return k_active, groups, assignments, overlap, meta


def _overlap_plan(
    items: Sequence[Mapping[str, Any]],
    assignments: Sequence[RankAssignment],
    k_active: int,
    config: PlannerConfig,
) -> dict:
    """1-step pipelined update overlap on the GPUs that consolidation vacated.

    Consolidation leaves ``world_size - k_active`` GPUs with no rollout work. Rather
    than idling them through the generation phase, they execute a slice of the *next*
    iteration's update shards concurrently (pipeline depth 1). The slice is sized by
    ``overlap_frac`` and assigned round-robin, so the overlap never extends the rollout
    critical path it hides behind.
    """
    vacated = [a.rank for a in assignments if a.rank >= k_active and a.tokens == 0]
    if not vacated or config.overlap_depth <= 0 or config.overlap_frac <= 0.0:
        return {
            "enabled": False,
            "depth": 0,
            "vacated_ranks": [],
            "overlap_items": {},
            "overlap_tokens": {},
            "n_overlapped": 0,
            "overlap_frac": 0.0,
        }
    frac = max(0.0, min(1.0, config.overlap_frac))
    n_overlap = int(len(items) * frac)
    # Longest items first: they are the ones worth starting a step early.
    order = sorted(range(len(items)), key=lambda i: (-sum(_item_tokens(items[i])), i))[:n_overlap]
    shards: dict[int, list[int]] = {r: [] for r in vacated}
    tokens: dict[int, int] = dict.fromkeys(vacated, 0)
    seq_sum: dict[int, int] = dict.fromkeys(vacated, 0)
    for j, idx in enumerate(order):
        rank = vacated[j % len(vacated)]
        shards[rank].append(idx)
        seq_len, gen_len = _item_tokens(items[idx])
        tokens[rank] += seq_len + gen_len
        seq_sum[rank] += seq_len
    for rank in vacated:
        shards[rank].sort()
    return {
        "enabled": True,
        "depth": int(config.overlap_depth),
        "vacated_ranks": vacated,
        "overlap_items": {str(r): v for r, v in shards.items()},
        "overlap_tokens": {str(r): int(tokens[r]) for r in vacated},
        "overlap_mean_seq_len": {str(r): int(seq_sum[r] / len(shards[r])) if shards[r] else 0 for r in vacated},
        "n_overlapped": n_overlap,
        "overlap_frac": frac,
        "note": "next-iteration update shards executed on vacated GPUs during this iteration's rollout",
    }


def _phase_clocks(
    items: Sequence[Mapping[str, Any]],
    assignments: Sequence[RankAssignment],
    k_active: int,
    model: SparseFreqAwareCostModel,
    park_vacated: bool,
    overlap: Mapping[str, Any] | None = None,
) -> dict[str, dict[int, int]]:
    """Per-phase optimal SM clock targets, paced against the phase's own makespan.

    A bulk-synchronous phase ends when its *slowest* rank ends. Every faster rank
    therefore owns residual slack equal to the gap between its own finish time and that
    makespan, and spending that slack on a lower clock costs the phase nothing. So each
    rank's clock budget is ``makespan * (1 + phase slack) / own boost latency``, not a
    uniform fraction of its own latency -- which is what turns a straggler-bound phase
    into an energy win instead of a wash.

    Vacated GPUs are treated the same way: during rollout they are *not* idle, they are
    running the 1-step overlap shard, so they get the lowest clock that still finishes
    that shard inside the rollout span. They park only once the overlap has nothing left
    to hide behind.
    """
    device = get_device(model.device_family)
    active = [a for a in assignments if a.tokens > 0]
    ov = dict(overlap or {})
    ov_on = bool(ov.get("enabled"))
    ov_items = {int(k): list(v) for k, v in dict(ov.get("overlap_items", {})).items()}

    phase_targets: dict[str, dict[int, int]] = {}
    for phase, slack in PHASES.items():
        shards = {a.rank: phase_shards(items, a.item_indices, phase) for a in active}
        boost_s = {rank: shards_latency_s(model, sh, 0) for rank, sh in shards.items()}
        span_s = max(boost_s.values(), default=0.0)
        deadline_s = span_s * (1.0 + slack)
        targets: dict[int, int] = {}
        for a in assignments:
            if a.tokens <= 0:
                vacated = a.rank >= k_active
                ov_shard = phase_shards(items, ov_items.get(a.rank, []), "train") if ov_on else []
                if phase == "rollout" and ov_shard:
                    # Busy with the overlap shard: pace it against the rollout span, so
                    # the overlap hides completely behind the generation it rides along.
                    targets[a.rank] = optimal_shard_mhz(model, ov_shard, span_s)
                elif park_vacated and vacated:
                    # Nothing left to overlap: park for rollout/train, rejoin the sync.
                    targets[a.rank] = device.sm_mhz_max if phase == "weight_sync" else device.park_mhz
                else:
                    targets[a.rank] = device.sm_mhz_max
                continue
            targets[a.rank] = optimal_shard_mhz(model, shards[a.rank], deadline_s)
        phase_targets[phase] = targets
    return phase_targets


def _default_model(device_family: str, cost_model: SparseFreqAwareCostModel | None) -> SparseFreqAwareCostModel:
    if cost_model is not None:
        if cost_model.device_family != device_family:
            raise ValueError(
                f"cost model was fitted for {cost_model.device_family!r} but the plan targets {device_family!r}"
            )
        return cost_model
    return SparseFreqAwareCostModel(device_family).fit(synthesize_calibration(device_family))


# ------------------------------------------------------------------------- the API


def build_plan(
    arm: str,
    items: Sequence[Mapping[str, Any]],
    world_size: int,
    device_family: str = "h100",
    cost_model: SparseFreqAwareCostModel | None = None,
    config: PlannerConfig | None = None,
) -> Plan:
    """Build the placement + clock plan for ``arm``.

    ``items`` is a sequence of mappings carrying at least ``seq_len`` (prompt tokens)
    and ``gen_len`` (response tokens).
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; known: {ARMS}")
    if world_size <= 0:
        raise ValueError("world_size must be positive")
    if len(items) < 1:
        raise ValueError("no items to plan")

    cfg = config or PlannerConfig()
    model = _default_model(device_family, cost_model)
    device = get_device(device_family)
    partitioner, prov = resolve_upstream_partitioner()

    # --------------------------------------------------------- Native: unenhanced
    if arm == "Native":
        anchors = [linear_token_anchor(*_item_tokens(item)) for item in items]
        groups = _partition(partitioner, anchors, min(world_size, len(items)), cfg.equal_size)
        assignments = _fill_assignments(groups, items, world_size, model)
        native_est = estimate_iteration(items, assignments, None, model)
        # Zero locks: every rank stays on firmware boost, exactly like stock verl.
        return Plan(
            arm=arm,
            device_family=device_family,
            world_size=world_size,
            k_active=sum(1 for a in assignments if a.tokens > 0),
            assignments=assignments,
            phase_targets={phase: {} for phase in PHASES},
            overlap={"enabled": False, "depth": 0, "vacated_ranks": [], "overlap_items": {}, "n_overlapped": 0},
            partitioner=prov,
            anchor_kind="sparse frequency-oblivious linear token-cost anchors",
            est_iteration_s=native_est["step_s"],
            est_iteration_j=native_est["step_j"],
        )

    # -------------------------------------- arms that consolidate (L1, L1+L2, CL)
    consolidating = arm in {"L1", "L1+L2", "ClosedLoop"}
    if consolidating:
        weights = _freq_weights(items, model)
        k_active, groups, assignments, overlap, meta = _consolidate(partitioner, items, weights, world_size, model, cfg)
        for a in assignments:
            if a.rank >= k_active and a.tokens == 0:
                a.role = "vacated-update" if overlap.get("enabled") else "parked"
        anchor_kind = "sparse frequency-aware latency weights (K_active consolidation)"
        prov_doc = {**prov, "consolidation": meta}
    else:  # L2 keeps Native placement and changes clocks only.
        anchors = [linear_token_anchor(*_item_tokens(item)) for item in items]
        groups = _partition(partitioner, anchors, min(world_size, len(items)), cfg.equal_size)
        assignments = _fill_assignments(groups, items, world_size, model)
        k_active = sum(1 for a in assignments if a.tokens > 0)
        overlap = {"enabled": False, "depth": 0, "vacated_ranks": [], "overlap_items": {}, "n_overlapped": 0}
        anchor_kind = "sparse frequency-oblivious linear token-cost anchors (Native placement)"
        prov_doc = dict(prov)

    # ------------------------------------------------------------- L1: no clocks
    if arm == "L1":
        l1_est = estimate_iteration(items, assignments, overlap, model)
        return Plan(
            arm=arm,
            device_family=device_family,
            world_size=world_size,
            k_active=k_active,
            assignments=assignments,
            # Placement-only ablation: zero MHz targets, firmware boost everywhere.
            phase_targets={phase: {} for phase in PHASES},
            overlap=overlap,
            partitioner=prov_doc,
            anchor_kind=anchor_kind,
            est_iteration_s=l1_est["step_s"],
            est_iteration_j=l1_est["step_j"],
        )

    # ----------------------------------------------- L2 / L1+L2 / ClosedLoop: clocks
    phase_targets = _phase_clocks(items, assignments, k_active, model, park_vacated=consolidating, overlap=overlap)
    rollout_targets = phase_targets["rollout"]
    for a in assignments:
        a.locked_sm_mhz = int(rollout_targets.get(a.rank, 0))

    controller = None
    if arm == "ClosedLoop":
        active = [a for a in assignments if a.tokens > 0]
        opening = {
            phase: int(min((phase_targets[phase][a.rank] for a in active), default=device.sm_mhz_max))
            for phase in PHASES
        }
        controller = ClosedLoopController(device_family=device_family, opening_targets=opening, config=cfg.closed_loop)

    clocked_est = estimate_iteration(items, assignments, overlap, model, phase_targets)
    return Plan(
        arm=arm,
        device_family=device_family,
        world_size=world_size,
        k_active=k_active,
        assignments=assignments,
        phase_targets=phase_targets,
        overlap=overlap,
        partitioner=prov_doc,
        anchor_kind=anchor_kind,
        est_iteration_s=clocked_est["step_s"],
        est_iteration_j=clocked_est["step_j"],
        controller=controller,
    )
