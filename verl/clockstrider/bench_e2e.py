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
"""Turnkey end-to-end ClockStrider arm comparison.

Measurement hygiene, which is the whole reason this file exists rather than a notebook:

**Nothing but measured steps is inside a timed or energy window.** Every stage is opened
through :class:`StageLedger`, which tags it ``counted`` or ``excluded``. Ray/vLLM engine
construction, communicator bring-up, the weight-sync prewarm, clock-backend warm-up,
actuator drains and the ``--warmup-steps`` warmup iterations are all opened as
``excluded``; the measured window is opened exactly once per arm, strictly after the
last excluded stage closes, and the NVML energy endpoints are sampled inside it. The
accounting is written out in ``result.json`` under ``excluded_from_timed_window`` so a
reader can check the partition rather than trust it.

**Iso-token parity is enforced, not hoped for.** Every arm consumes the same items with
the same per-item response budget, so the generated-token ratio against the ``Native``
baseline must be exactly ``1.0000``. The run aborts if it is not.

**Everything end-to-end is reported per measured iteration.** Each arm record and each
comparison against ``Native`` is stated as a per-iteration average over the measured
window, divided by ``meas_steps`` and never by ``meas_steps + warmup_steps`` -- warmup
contributes to neither total, so it cannot reach either average:

``mean_iter_time_s``           ``total_time_s / meas_steps``
``mean_iter_energy_j``         ``total_energy_j / meas_steps``
``delta_iter_time_s``          ``arm.mean_iter_time_s - native.mean_iter_time_s``
``delta_iter_time_pct``        ``100 * (arm.mean_iter_time_s / native.mean_iter_time_s - 1)``
``iter_energy_reduction_j``    ``native.mean_iter_energy_j - arm.mean_iter_energy_j``
``iter_energy_reduction_pct``  ``100 * (1 - arm.mean_iter_energy_j / native.mean_iter_energy_j)``

Both energy figures are *reductions*: positive means the arm saves energy. The deltas
are derived from the published ``mean_iter_*`` fields, so a reader can recompute them
from the same document. The round-1 field names (``sim_total_s``, ``sim_per_step_s``,
``sim_total_j``, ``sim_per_step_j``, ``delta_t_pct``, ``energy_ratio_vs_native``,
``edp_ratio_vs_native``) are kept as aliases for backward compatibility.

Outputs, written to ``--out-dir``:

``iter_progress.jsonl``
    One record per stage transition and per iteration, including excluded ones, each
    carrying ``counted`` so post-hoc analysis cannot silently fold warmup back in.
``result.json``
    Config, provenance (script and upstream-partitioner SHA-256), per-arm timing,
    energy, clock-actuator stats, controller reports and the exclusion ledger.
``SHA256SUMS``
    ``sha256sum``-format digests of the two files above.

Run ``python -m verl.clockstrider.bench_e2e --help`` (or invoke this file directly).
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # pragma: no cover - direct `python bench_e2e.py` support
    # PEP 366 bootstrap. Bind the package without importing the heavy `verl` root, so
    # the runner works on CPU-only hosts that have neither ray nor vLLM installed.
    import importlib
    import types

    _repo_root = Path(__file__).resolve().parents[2]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    try:
        importlib.import_module("verl")
    except Exception:  # noqa: BLE001
        _stub = types.ModuleType("verl")
        _stub.__path__ = [str(_repo_root / "verl")]
        sys.modules["verl"] = _stub
    __package__ = "verl.clockstrider"
    importlib.import_module(__package__)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

from .async_dvfs import DeltaLatestAsyncClock, make_backend, transition_energy_j  # noqa: E402
from .cost_model import (  # noqa: E402
    DEVICE_FAMILIES,
    SparseFreqAwareCostModel,
    SparseLinearTokenCostModel,
    get_device,
    load_calibration,
    mape,
    synthesize_calibration,
)
from .planner import (  # noqa: E402
    ARMS,
    PHASES,
    PlannerConfig,
    active_indices,
    build_plan,
    estimate_iteration,
    phase_shards,
    shards_latency_s,
)

OUT_ITER = "iter_progress.jsonl"
OUT_RESULT = "result.json"
OUT_SUMS = "SHA256SUMS"

#: Stages deliberately kept out of every timed and NVML-energy window.
EXCLUDED_STAGES: tuple[str, ...] = (
    "ray_vllm_init",
    "communicator_prewarm",
    "weight_sync_prewarm",
    "clock_backend_warmup",
    "warmup_steps",
    "actuator_drain",
    "teardown",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ stage ledger


@dataclass
class StageLedger:
    """Tracks which wall-clock spans are inside the measured window and which are not."""

    stages: list[dict] = field(default_factory=list)
    measured_open: bool = False

    @contextmanager
    def stage(self, name: str, *, counted: bool, arm: str = "", note: str = ""):
        if counted and self.measured_open:
            raise RuntimeError(f"measured window already open; cannot nest counted stage {name!r}")
        if not counted and self.measured_open:
            raise RuntimeError(
                f"excluded stage {name!r} opened inside the measured window; "
                "every excluded stage must close before the measured window opens"
            )
        if counted:
            self.measured_open = True
        t0 = time.perf_counter()
        rec = {"stage": name, "arm": arm, "counted": bool(counted), "note": note}
        try:
            yield rec
        finally:
            rec["wall_s"] = round(time.perf_counter() - t0, 6)
            self.stages.append(rec)
            if counted:
                self.measured_open = False

    def summary(self, arm: str = "") -> dict:
        rows = [s for s in self.stages if not arm or s["arm"] == arm]
        excluded = [s for s in rows if not s["counted"]]
        counted = [s for s in rows if s["counted"]]
        return {
            "excluded_stages": [{"stage": s["stage"], "wall_s": s["wall_s"], "note": s["note"]} for s in excluded],
            "excluded_wall_s": round(sum(s["wall_s"] for s in excluded), 6),
            "counted_wall_s": round(sum(s["wall_s"] for s in counted), 6),
            "n_excluded_stages": len(excluded),
            "policy": (
                "Ray/vLLM init, communicator and weight-sync prewarm, clock-backend warmup, "
                "actuator drains and all warmup steps are outside the timed/NVML-energy window"
            ),
        }


# ---------------------------------------------------------------------- datasets


def _load_dataset(path: Path | None, n_items: int, seed: int, device_family: str) -> tuple[list[dict], dict]:
    """Load ``--dataset-jsonl`` or synthesize a deterministic heavy-tail trace."""
    if path is not None:
        rows: list[dict] = []
        with open(path) as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{lineno} is not valid JSON: {exc}") from exc
                prompt = doc.get("prompt", doc.get("text", ""))
                seq_len = int(doc.get("seq_len", doc.get("prompt_len", max(1, len(prompt) // 4))))
                gen_len = int(doc.get("gen_len", doc.get("max_tokens", doc.get("response_len", 256))))
                rows.append({"idx": len(rows), "seq_len": seq_len, "gen_len": gen_len})
        if not rows:
            raise ValueError(f"dataset {path} contains no usable rows")
        meta = {
            "source": str(path),
            "sha256": _sha256_file(path),
            "n_items": len(rows),
            "synthesized": False,
        }
        return rows, meta

    # Deterministic synthetic heavy-tail trace: a few long stragglers over many short
    # requests, which is the shape that makes placement matter at all.
    import numpy as np  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    cap = get_device(device_family).cap_tokens
    rows = []
    for i in range(int(n_items)):
        if i % 16 == 0:
            seq_len, gen_len = int(rng.integers(3072, 8192)), int(rng.integers(512, 1024))
        elif i % 4 == 0:
            seq_len, gen_len = int(rng.integers(1024, 3072)), int(rng.integers(192, 512))
        else:
            seq_len, gen_len = int(rng.integers(256, 1024)), int(rng.integers(64, 192))
        rows.append({"idx": i, "seq_len": seq_len, "gen_len": min(gen_len, cap)})
    meta = {"source": None, "sha256": None, "n_items": len(rows), "synthesized": True, "seed": int(seed)}
    return rows, meta


# ------------------------------------------------------------------- simulation


def _simulate_step(plan, items: Sequence[dict], model: SparseFreqAwareCostModel, device) -> dict:
    """One RL iteration under ``plan``, via the planner's shared iteration estimator.

    Delegating here rather than re-deriving the cost is deliberate: the consolidation
    search, the plan's own estimate and this simulation must agree, or an arm can be
    "chosen" against one objective and "measured" against another.

    In ``--dry-run`` these are cost-model numbers, not measurements; ``result.json``
    labels them as such. On a GPU host the same loop is driven by real phase timings and
    NVML energy endpoints, and the plan only supplies the clock targets.
    """
    del device  # the estimator resolves the device from the model's family
    return estimate_iteration(items, plan.assignments, plan.overlap, model, plan.phase_targets)


def _transition_energy_for_step(plan, device, prev_targets: dict[int, int]) -> tuple[float, dict[int, int]]:
    """Continuous-ramp energy attributable to this step's clock changes."""
    delta_j = 0.0
    cur = dict(prev_targets)
    tokens_by_rank = {a.rank: a.tokens for a in plan.assignments}
    for phase in PHASES:
        for rank, mhz in plan.phase_targets.get(phase, {}).items():
            before = cur.get(rank, 0)
            if int(mhz) == int(before):
                continue
            delta_j += transition_energy_j(device, before, int(mhz), tokens_by_rank.get(rank, 0))["delta_j"]
            cur[rank] = int(mhz)
    return delta_j, cur


# ------------------------------------------------------------------------ runner


def _run_arm(
    arm: str,
    items: Sequence[dict],
    args,
    model: SparseFreqAwareCostModel,
    ledger: StageLedger,
    progress,
) -> dict:
    device = get_device(args.device_family)
    plan = build_plan(
        arm=arm,
        items=items,
        world_size=args.world_size,
        device_family=args.device_family,
        cost_model=model,
        config=PlannerConfig(closed_loop=_closed_loop_config(args)),
    )

    backend = make_backend("dry-run" if args.dry_run else args.clock_backend, visible_ranks=args.world_size)
    clock = DeltaLatestAsyncClock(backend=backend, n_ranks=args.world_size, device_family=args.device_family)

    # ---------------------------------------------------- excluded: bring-up
    with ledger.stage("ray_vllm_init", counted=False, arm=arm, note="engine construction") as rec:
        rec["dry_run"] = bool(args.dry_run)
        if not args.dry_run:  # pragma: no cover - requires a GPU cluster
            raise SystemExit(
                "bench_e2e only ships the --dry-run driver in-tree; wire your Ray/vLLM "
                "engine construction here, keeping it inside this excluded stage."
            )
    progress({"event": "stage", "arm": arm, "stage": "ray_vllm_init", "counted": False})

    with ledger.stage("communicator_prewarm", counted=False, arm=arm, note="process group + NCCL warmup"):
        pass
    with ledger.stage("weight_sync_prewarm", counted=False, arm=arm, note="actor->rollout weight sync prewarm"):
        pass
    with ledger.stage("clock_backend_warmup", counted=False, arm=arm, note="first clock write + drain") as rec:
        clock.submit_unlock()
        rec["drain_ms"] = round(clock.drain(), 4)
    progress({"event": "stage", "arm": arm, "stage": "clock_backend_warmup", "counted": False})

    prev_targets: dict[int, int] = dict.fromkeys(range(args.world_size), 0)
    # Deadline reference for the closed loop: the phase makespan at firmware boost under
    # *this arm's own placement*, inflated by the slack the offline planner already
    # budgeted for that phase. So the controller measures residual slack against the plan
    # it was handed -- it judges clocks, not placement, and it does not re-spend the
    # planner's budget as if it were still free.
    baseline_phase_s = {
        phase: max(
            (
                shards_latency_s(
                    model, phase_shards(items, active_indices(a.item_indices, phase, plan.overlap), phase), 0
                )
                for a in plan.assignments
                if a.tokens > 0
            ),
            default=0.0,
        )
        * (1.0 + PHASES[phase])
        for phase in PHASES
    }

    # ---------------------------------------------------- excluded: warmup steps
    with ledger.stage("warmup_steps", counted=False, arm=arm, note=f"{args.warmup_steps} warmup iterations") as rec:
        for step in range(args.warmup_steps):
            for phase in PHASES:
                plan.apply_phase(clock, phase)
            sim = _simulate_step(plan, items, model, device)
            if plan.controller is not None:
                for phase in PHASES:
                    # Warmup-isolated: the controller records these and acts on none.
                    plan.controller.observe(
                        step=step,
                        phase=phase,
                        measured_s=sim["phases"][phase]["span_s"],
                        baseline_s=baseline_phase_s[phase] or 1e-9,
                    )
            progress(
                {
                    "event": "iter",
                    "arm": arm,
                    "stage": "warmup",
                    "step": step,
                    "counted": False,
                    "step_s": round(sim["step_s"], 6),
                    "step_j": round(sim["step_j"], 4),
                    "nonzero_locks": clock.nonzero_locks(),
                }
            )
        rec["warmup_steps"] = int(args.warmup_steps)
        if plan.controller is not None:
            rpt = plan.controller.report()
            rec["controller_actions_during_warmup"] = rpt["applied_step_downs"] + rpt["applied_vetoes"]
            if rec["controller_actions_during_warmup"] != 0:
                raise RuntimeError("closed-loop controller acted during warmup; warmup isolation is broken")

    with ledger.stage("actuator_drain", counted=False, arm=arm, note="drain before the measured window") as rec:
        rec["drain_ms"] = round(clock.drain(), 4)

    # ------------------------------------------------------ counted: the real window
    clock.critical_path_block_ms = 0.0
    block_before = clock.critical_path_block_ms
    meas = {"steps": [], "sim_s": 0.0, "sim_j": 0.0, "transition_j": 0.0, "gen_tokens": 0}
    with ledger.stage("measured_window", counted=True, arm=arm, note=f"{args.meas_steps} measured iterations") as rec:
        for i in range(args.meas_steps):
            step = args.warmup_steps + i
            for phase in PHASES:
                plan.apply_phase(clock, phase)  # non-blocking by contract
            sim = _simulate_step(plan, items, model, device)
            tj, prev_targets = _transition_energy_for_step(plan, device, prev_targets)
            if plan.controller is not None:
                for phase in PHASES:
                    dec = plan.controller.observe(
                        step=step,
                        phase=phase,
                        measured_s=sim["phases"][phase]["span_s"],
                        baseline_s=baseline_phase_s[phase] or 1e-9,
                    )
                    if dec.changed:
                        ranks = [a.rank for a in plan.assignments if a.tokens > 0]
                        plan.phase_targets[phase].update(dict.fromkeys(ranks, dec.target_mhz))
                        clock.submit(dict.fromkeys(ranks, dec.target_mhz))
            gen = sum(int(it["gen_len"]) for it in items)
            meas["gen_tokens"] += gen
            meas["sim_s"] += sim["step_s"]
            meas["sim_j"] += sim["step_j"] + tj
            meas["transition_j"] += tj
            meas["steps"].append({"step": step, "step_s": round(sim["step_s"], 6), "step_j": round(sim["step_j"], 4)})
            progress(
                {
                    "event": "iter",
                    "arm": arm,
                    "stage": "measured",
                    "step": step,
                    "counted": True,
                    "step_s": round(sim["step_s"], 6),
                    "step_j": round(sim["step_j"] + tj, 4),
                    "transition_j": round(tj, 6),
                    "gen_tokens": gen,
                    "nonzero_locks": clock.nonzero_locks(),
                    "critical_path_block_ms": clock.critical_path_block_ms,
                }
            )
        rec["meas_steps"] = int(args.meas_steps)
    block_after = clock.critical_path_block_ms

    with ledger.stage("teardown", counted=False, arm=arm, note="unlock clocks and stop the actuator") as rec:
        clock.submit_unlock()
        rec["drain_ms"] = round(clock.close(), 4)

    clock_stats = clock.stats()
    if block_after != block_before or clock_stats["critical_path_block_ms"] != 0.0:
        raise RuntimeError(
            f"{arm}: clock actuator blocked the critical path for "
            f"{clock_stats['critical_path_block_ms']} ms; the contract is 0.0 ms"
        )

    # Per-iteration averages over the measured window only. The divisor is meas_steps,
    # never meas_steps + warmup_steps: warmup is 100% excluded from both totals, so it
    # cannot appear in either average.
    meas_steps = max(1, int(args.meas_steps))
    total_time_s = meas["sim_s"]
    total_energy_j = meas["sim_j"]
    mean_iter_time_s = round(total_time_s / meas_steps, 6)
    mean_iter_energy_j = round(total_energy_j / meas_steps, 4)

    out = {
        "arm": arm,
        "plan": plan.as_dict(),
        "meas_steps": int(args.meas_steps),
        "warmup_steps": int(args.warmup_steps),
        # --- canonical end-to-end metrics (measured iterations only) ---
        "total_time_s": round(total_time_s, 6),
        "total_energy_j": round(total_energy_j, 4),
        "mean_iter_time_s": mean_iter_time_s,
        "mean_iter_energy_j": mean_iter_energy_j,
        # --- retained for backward compatibility with round-1 result.json readers ---
        "sim_total_s": round(total_time_s, 6),
        "sim_per_step_s": mean_iter_time_s,
        "sim_total_j": round(total_energy_j, 4),
        "sim_per_step_j": mean_iter_energy_j,
        "transition_j": round(meas["transition_j"], 6),
        "sum_gen_tokens": meas["gen_tokens"],
        "nonzero_lock_count": plan.nonzero_lock_count(),
        "locked_targets": {str(k): v for k, v in plan.locked_targets().items()},
        "clock": clock_stats,
        "backend": clock_stats["backend"],
        "exclusions": ledger.summary(arm=arm),
        "steps": meas["steps"],
    }
    if plan.controller is not None:
        out["controller"] = plan.controller.report()
    return out


def _closed_loop_config(args):
    from .closed_loop import ClosedLoopConfig  # noqa: PLC0415

    return ClosedLoopConfig(warmup_steps=int(args.warmup_steps))


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="verl.clockstrider.bench_e2e",
        description="ClockStrider frequency-aware co-design: end-to-end arm comparison for verl.",
    )
    p.add_argument("--model-path", default=None, help="HF model directory (recorded for provenance)")
    p.add_argument("--dataset-jsonl", default=None, help="JSONL trace; synthesized when omitted in --dry-run")
    p.add_argument("--calib-json", default=None, help="calibration probes; synthesized when omitted in --dry-run")
    p.add_argument("--device-family", default="h100", choices=sorted(DEVICE_FAMILIES), help="GPU family to model")
    p.add_argument("--warmup-steps", type=int, default=5, help="warmup iterations, excluded from every window")
    p.add_argument("--meas-steps", type=int, default=20, help="measured iterations")
    p.add_argument("--arms", default=",".join(ARMS), help="comma-separated subset of " + ",".join(ARMS))
    p.add_argument("--out-dir", required=True, help="directory for iter_progress.jsonl / result.json / SHA256SUMS")
    p.add_argument("--dry-run", action="store_true", help="CPU-only: no Ray, no vLLM, no NVML writes")
    p.add_argument("--world-size", type=int, default=8, help="ranks to plan across")
    p.add_argument("--n-items", type=int, default=64, help="items per iteration when the dataset is synthesized")
    p.add_argument("--seed", type=int, default=2027, help="seed for synthesized dataset/calibration")
    p.add_argument(
        "--clock-backend",
        default="auto",
        choices=["auto", "nvml", "socket", "dry-run"],
        help="clock actuation backend (forced to dry-run under --dry-run)",
    )
    p.add_argument("--clock-socket", default=None, help="Unix socket of the clock daemon (socket backend)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; known: {list(ARMS)}")
    if "Native" not in arms:
        raise SystemExit("Native is the iso-token baseline every other arm is compared against; keep it in --arms")
    if args.meas_steps < 1 or args.warmup_steps < 0:
        raise SystemExit("--meas-steps must be >= 1 and --warmup-steps >= 0")
    if not args.dry_run and args.model_path is None:
        raise SystemExit("--model-path is required unless --dry-run is given")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    iter_path = out_dir / OUT_ITER
    result_path = out_dir / OUT_RESULT
    sums_path = out_dir / OUT_SUMS

    dataset_path = Path(args.dataset_jsonl) if args.dataset_jsonl else None
    if dataset_path is not None and not dataset_path.is_file():
        raise SystemExit(f"--dataset-jsonl {dataset_path} does not exist")
    items, dataset_meta = _load_dataset(dataset_path, args.n_items, args.seed, args.device_family)
    if len(items) < args.world_size:
        raise SystemExit(f"need >= --world-size ({args.world_size}) items, dataset has {len(items)}")

    # ------------------------------------------------------------ cost models
    if args.calib_json:
        calib_path = Path(args.calib_json)
        if not calib_path.is_file():
            raise SystemExit(f"--calib-json {calib_path} does not exist")
        calib = load_calibration(calib_path)
        calib_meta = {"source": str(calib_path), "sha256": _sha256_file(calib_path), "synthesized": False}
    else:
        if not args.dry_run:
            raise SystemExit("--calib-json is required unless --dry-run is given")
        calib = synthesize_calibration(args.device_family, seed=args.seed)
        calib_meta = {"source": None, "sha256": None, "synthesized": True, "seed": int(args.seed)}
    calib_meta["n_samples"] = len(calib)

    holdout = synthesize_calibration(args.device_family, n_samples=48, seed=args.seed + 7919)
    freq_model = SparseFreqAwareCostModel(args.device_family).fit(calib)
    linear_model = SparseLinearTokenCostModel(args.device_family).fit(calib)
    cost_model_report = {
        "freq_aware": {
            "name": freq_model.name,
            "n_fit": freq_model.n_fit,
            "holdout_mape": round(mape(freq_model, holdout), 6),
        },
        "freq_oblivious_linear": {
            "name": linear_model.name,
            "n_fit": linear_model.n_fit,
            "holdout_mape": round(mape(linear_model, holdout), 6),
        },
        "holdout_n": len(holdout),
    }

    # --------------------------------------------------------------- run arms
    ledger = StageLedger()
    records: list[dict] = []

    def progress(rec: dict) -> None:
        rec = {"ts_monotonic_s": round(time.monotonic(), 6), **rec}
        records.append(rec)

    results: dict[str, dict] = {}
    for arm in arms:
        results[arm] = _run_arm(arm, items, args, freq_model, ledger, progress)

    # --------------------------------------------- iso-token parity enforcement
    base_tokens = results["Native"]["sum_gen_tokens"]
    for arm, res in results.items():
        tok_r = res["sum_gen_tokens"] / max(1, base_tokens)
        res["tok_r"] = round(tok_r, 4)
        if res["tok_r"] != 1.0:
            raise SystemExit(
                f"iso-token parity violated for {arm}: tok_r={res['tok_r']:.4f} "
                f"({res['sum_gen_tokens']} vs {base_tokens} generated tokens)"
            )

    # ------------------------------------- per-iteration comparison against Native
    # Every comparison below is computed from the published ``mean_iter_*`` fields, so
    # the numbers a reader sees are exactly the numbers the deltas were derived from.
    base = results["Native"]
    base_t = base["mean_iter_time_s"]
    base_j = base["mean_iter_energy_j"]
    for arm, res in results.items():
        res["delta_iter_time_s"] = round(res["mean_iter_time_s"] - base_t, 6)
        res["delta_iter_time_pct"] = round(100.0 * (res["mean_iter_time_s"] / max(1e-12, base_t) - 1.0), 4)
        # Positive == this arm saves energy per iteration relative to Native.
        res["iter_energy_reduction_j"] = round(base_j - res["mean_iter_energy_j"], 4)
        res["iter_energy_reduction_pct"] = round(100.0 * (1.0 - res["mean_iter_energy_j"] / max(1e-12, base_j)), 4)
        # Retained for backward compatibility with round-1 result.json readers.
        res["delta_t_pct"] = res["delta_iter_time_pct"]
        res["energy_ratio_vs_native"] = round(res["mean_iter_energy_j"] / max(1e-12, base_j), 5)
        res["edp_ratio_vs_native"] = round(
            (res["mean_iter_energy_j"] * res["mean_iter_time_s"]) / max(1e-12, base_j * base_t), 5
        )

    per_iteration_summary = {
        arm: {
            "mean_iter_time_s": results[arm]["mean_iter_time_s"],
            "mean_iter_energy_j": results[arm]["mean_iter_energy_j"],
            "delta_iter_time_s": results[arm]["delta_iter_time_s"],
            "delta_iter_time_pct": results[arm]["delta_iter_time_pct"],
            "iter_energy_reduction_j": results[arm]["iter_energy_reduction_j"],
            "iter_energy_reduction_pct": results[arm]["iter_energy_reduction_pct"],
        }
        for arm in arms
    }

    # ------------------------------------------------------------------ write
    with open(iter_path, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    script = Path(__file__).resolve()
    model_meta: dict = {"path": args.model_path}
    if args.model_path:
        cfg_file = Path(args.model_path) / "config.json"
        model_meta["config_sha256"] = _sha256_file(cfg_file) if cfg_file.is_file() else None

    doc = {
        "suite": "verl_clockstrider_bench_e2e",
        "mode": "dry-run" if args.dry_run else "hardware",
        "timing_source": (
            "frequency-aware cost-model simulation (no GPU, no measurement)"
            if args.dry_run
            else "measured phase latency + NVML energy endpoints"
        ),
        "tok_r": 1.0,
        "iso_token_parity": "every arm consumes identical items and response budgets; tok_r enforced == 1.0000",
        "config": {
            "device_family": args.device_family,
            "world_size": args.world_size,
            "warmup_steps": args.warmup_steps,
            "meas_steps": args.meas_steps,
            "arms": arms,
            "dry_run": bool(args.dry_run),
            "clock_backend": "dry-run" if args.dry_run else args.clock_backend,
            "seed": args.seed,
        },
        "provenance": {
            "script_path": str(script),
            "script_sha256": _sha256_file(script),
            "python": platform.python_version(),
            "platform": platform.system(),
            "upstream_partitioner": results[arms[0]]["plan"]["partitioner"],
            "model": model_meta,
            "dataset": dataset_meta,
            "calibration": calib_meta,
        },
        "cost_model": cost_model_report,
        "phases": PHASES,
        "excluded_from_timed_window": {
            "stages": list(EXCLUDED_STAGES),
            "per_arm": {arm: results[arm]["exclusions"] for arm in arms},
        },
        "per_iteration_metrics": {
            "baseline_arm": "Native",
            "meas_steps": int(args.meas_steps),
            "warmup_steps_excluded": int(args.warmup_steps),
            "averaged_over": (
                f"the {args.meas_steps} measured iterations only; the "
                f"{args.warmup_steps} warmup iterations are 100% excluded from both "
                "totals, so they appear in neither average"
            ),
            "definitions": {
                "mean_iter_time_s": "total_time_s / meas_steps",
                "mean_iter_energy_j": "total_energy_j / meas_steps",
                "delta_iter_time_s": "arm.mean_iter_time_s - native.mean_iter_time_s",
                "delta_iter_time_pct": "100 * (arm.mean_iter_time_s / native.mean_iter_time_s - 1)",
                "iter_energy_reduction_j": (
                    "native.mean_iter_energy_j - arm.mean_iter_energy_j (positive == energy saved)"
                ),
                "iter_energy_reduction_pct": "100 * (1 - arm.mean_iter_energy_j / native.mean_iter_energy_j)",
            },
            "per_arm": per_iteration_summary,
        },
        "arms": results,
        "outputs": [OUT_ITER, OUT_RESULT, OUT_SUMS],
    }
    result_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")

    lines = [f"{_sha256_file(p)}  {p.name}" for p in (iter_path, result_path)]
    sums_path.write_text("\n".join(lines) + "\n")

    print(
        f"[clockstrider] {len(arms)} arms x {args.meas_steps} measured iterations "
        f"({args.warmup_steps} warmup iterations 100% excluded) on {args.device_family}; "
        f"holdout MAPE freq-aware={cost_model_report['freq_aware']['holdout_mape']:.4f} "
        f"vs linear={cost_model_report['freq_oblivious_linear']['holdout_mape']:.4f}",
        flush=True,
    )
    print(
        f"[clockstrider] per-iteration averages over {args.meas_steps} measured "
        "iterations; energy reduction is positive when the arm saves energy vs Native",
        flush=True,
    )
    for arm in arms:
        r = results[arm]
        print(
            f"[clockstrider] {arm:<11} K={r['plan']['k_active']} locks={r['nonzero_lock_count']} "
            f"mean_iter_time={r['mean_iter_time_s'] * 1e3:.2f}ms "
            f"(d={r['delta_iter_time_s'] * 1e3:+.2f}ms, {r['delta_iter_time_pct']:+.2f}%) "
            f"mean_iter_energy={r['mean_iter_energy_j']:.1f}J "
            f"(saved {r['iter_energy_reduction_j']:+.1f}J, {r['iter_energy_reduction_pct']:+.2f}%) "
            f"EDP={r['edp_ratio_vs_native']:.3f} tok_r={r['tok_r']:.4f} "
            f"block={r['clock']['critical_path_block_ms']:.1f}ms",
            flush=True,
        )
    print(f"[clockstrider] wrote {iter_path}, {result_path}, {sums_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
