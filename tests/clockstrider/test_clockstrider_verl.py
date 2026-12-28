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
"""CPU-only tests for ``verl.clockstrider``.

Covers, in order:

a. the sparse frequency-aware cost model beats the sparse frequency-oblivious linear
   token-cost baseline on held-out power-cap and bandwidth-regime probes;
b. ``Native`` and ``L1`` emit zero non-zero MHz locks while ``L2``, ``L1+L2`` and
   ``ClosedLoop`` emit more than zero;
c. ``DeltaLatestAsyncClock`` coalesces bursts and never blocks the critical path;
d. closed-loop step-downs and safety vetoes are deterministic and warmup-isolated;
e. ``bench_e2e.py --dry-run`` succeeds on CPU and writes valid artifacts, whose
   end-to-end numbers are per-iteration averages over the measured window (warmup 100%
   excluded) with exact ``delta_iter_time_*`` / ``iter_energy_reduction_*`` comparisons
   against ``Native``;
f. nothing under ``verl/clockstrider/`` or ``tests/clockstrider/`` leaks a private
   hostname, IP, filesystem path or credential.

Nothing here needs a GPU, Ray, vLLM or NVML.
"""

import hashlib
import importlib
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = REPO_ROOT / "verl" / "clockstrider"
TEST_DIR = Path(__file__).resolve().parent


def _clockstrider():
    """Import ``verl.clockstrider`` without requiring the heavy ``verl`` root.

    ``verl/__init__.py`` imports ray, which is absent on a CPU-only host. When that
    import fails we bind a path-only stand-in for the package root; the real
    ``verl.clockstrider`` modules are then loaded normally from disk.
    """
    try:
        return importlib.import_module("verl.clockstrider")
    except Exception:  # noqa: BLE001
        pass
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    if "verl" not in sys.modules:
        stub = types.ModuleType("verl")
        stub.__path__ = [str(REPO_ROOT / "verl")]
        sys.modules["verl"] = stub
    return importlib.import_module("verl.clockstrider")


cs = _clockstrider()

DEVICE_FAMILIES = ("h100", "5090", "h200", "b300")


def _items(n: int = 48, seed: int = 4242) -> list[dict]:
    """Deterministic heavy-tail item trace (a few long stragglers, many short items)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if i % 12 == 0:
            seq_len, gen_len = int(rng.integers(3072, 8192)), int(rng.integers(512, 1024))
        elif i % 4 == 0:
            seq_len, gen_len = int(rng.integers(1024, 3072)), int(rng.integers(192, 512))
        else:
            seq_len, gen_len = int(rng.integers(256, 1024)), int(rng.integers(64, 192))
        out.append({"idx": i, "seq_len": seq_len, "gen_len": gen_len})
    return out


# --------------------------------------------------------------------------------- (a)


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_freq_aware_cost_model_beats_frequency_oblivious_linear_baseline(family):
    """(a) Holdout MAPE: frequency-aware < frequency-oblivious linear, strictly."""
    train = cs.synthesize_calibration(family, n_samples=24, seed=2027)

    freq_aware = cs.SparseFreqAwareCostModel(family).fit(train)
    linear = cs.SparseLinearTokenCostModel(family).fit(train)

    # The baseline really is frequency-oblivious: clock is not an input at all.
    tokens, seq_len = 8192, 2048
    dev = cs.get_device(family)
    assert linear.predict_latency_s(seq_len, tokens, dev.sm_mhz_min) == linear.predict_latency_s(
        seq_len, tokens, dev.sm_mhz_max
    )
    assert freq_aware.predict_latency_s(seq_len, tokens, dev.sm_mhz_min) > freq_aware.predict_latency_s(
        seq_len, tokens, dev.sm_mhz_max
    )

    # Held-out probes drawn only from the power-cap and bandwidth regimes, on a seed
    # disjoint from the calibration set.
    holdout = cs.synthesize_calibration(family, n_samples=48, seed=90210, regimes=("power_cap", "bandwidth"))
    assert {s.regime for s in holdout} == {"power_cap", "bandwidth"}

    mape_aware = cs.mape(freq_aware, holdout)
    mape_linear = cs.mape(linear, holdout)
    assert mape_aware < mape_linear, f"{family}: {mape_aware:.4f} !< {mape_linear:.4f}"
    # Not a coin flip: the frequency-aware model more than halves the error.
    assert mape_aware < 0.5 * mape_linear, f"{family}: aware={mape_aware:.4f} linear={mape_linear:.4f}"


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_power_cap_droop_ceiling_claws_back_unsustainable_clocks(family):
    """The droop ceiling is what makes requested and achieved clocks differ."""
    dev = cs.get_device(family)
    saturating = dev.cap_tokens
    achieved = dev.effective_mhz(dev.sm_mhz_max, saturating)
    assert achieved <= dev.sm_mhz_max
    assert dev.sustained_power_w(dev.sm_mhz_max, saturating) <= dev.power_cap_w + 1e-9
    # Idle board: nothing to claw back.
    assert dev.effective_mhz(dev.sm_mhz_max, 0) == pytest.approx(float(dev.sm_mhz_max))
    # 0 MHz is verl's default, meaning "unlocked / firmware boost".
    assert dev.resolve_mhz(0) == dev.sm_mhz_max


# --------------------------------------------------------------------------------- (b)


def _apply_all_phases(plan, clock):
    for phase in cs.PHASES:
        plan.apply_phase(clock, phase)


@pytest.mark.parametrize("arm", ["Native", "L1"])
def test_unenhanced_arms_emit_zero_nonzero_mhz_locks(arm):
    """(b) Native and L1 leave every rank on firmware boost: zero locks, zero writes."""
    items = _items()
    plan = cs.build_plan(arm, items, world_size=8, device_family="h100")

    assert plan.nonzero_lock_count() == 0
    assert plan.locked_targets() == {}
    assert all(a.locked_sm_mhz == 0 for a in plan.assignments)
    assert all(targets == {} for targets in plan.phase_targets.values())

    backend = cs.DryRunClockBackend()
    with cs.DeltaLatestAsyncClock(backend=backend, n_ranks=8, device_family="h100") as clock:
        _apply_all_phases(plan, clock)
        clock.drain()
        assert clock.nonzero_locks() == 0
        assert clock.writes == 0
        assert backend.writes == []

    # The partition came from upstream verl, and we can say which copy of it.
    prov = plan.partitioner
    assert prov["function"] == "get_seqlen_balanced_partitions"
    assert prov["resolution"] in {"import", "source-extract"}
    assert prov["sha256"] and len(prov["sha256"]) == 64
    assert Path(prov["source_path"]).name == "seqlen_balancing.py"


@pytest.mark.parametrize("arm", ["L2", "L1+L2", "ClosedLoop"])
def test_frequency_aware_arms_emit_nonzero_mhz_locks(arm):
    """(b) L2 / L1+L2 / ClosedLoop lock explicit clocks and actually write them."""
    items = _items()
    plan = cs.build_plan(arm, items, world_size=8, device_family="h100")
    dev = cs.get_device("h100")

    assert plan.nonzero_lock_count() > 0
    assert plan.locked_targets()
    assert all(dev.sm_mhz_min <= mhz <= dev.sm_mhz_max for mhz in plan.locked_targets().values())

    backend = cs.DryRunClockBackend()
    with cs.DeltaLatestAsyncClock(backend=backend, n_ranks=8, device_family="h100") as clock:
        _apply_all_phases(plan, clock)
        clock.drain()
        assert clock.nonzero_locks() > 0
        assert clock.writes > 0
        assert clock.critical_path_block_ms == 0.0

    assert (plan.controller is not None) == (arm == "ClosedLoop")
    if plan.controller is not None:
        report = plan.controller.report()
        assert set(report) >= {"feedback_evals", "applied_step_downs", "applied_vetoes", "targets_changed"}
        assert report["feedback_evals"] == 0  # nothing observed yet


def test_native_uses_frequency_oblivious_anchors_and_l1_consolidates_without_locking():
    """L1 is a pure placement ablation: it may change K, never a clock."""
    items = _items()
    native = cs.build_plan("Native", items, world_size=8, device_family="h100")
    l1 = cs.build_plan("L1", items, world_size=8, device_family="h100")

    assert "frequency-oblivious linear token-cost" in native.anchor_kind
    assert "frequency-aware" in l1.anchor_kind
    assert native.nonzero_lock_count() == l1.nonzero_lock_count() == 0

    consolidation = l1.partitioner["consolidation"]
    assert consolidation["chosen_k_active"] == l1.k_active
    assert consolidation["search"], "consolidation search must be recorded"
    # Consolidation is only accepted inside its no-slowdown budget.
    assert l1.est_iteration_s <= consolidation["budget_s"] * (1 + 1e-9)
    if l1.k_active < native.world_size:
        assert l1.overlap["enabled"] is True
        assert l1.overlap["depth"] == 1
        assert l1.overlap["vacated_ranks"]
        assert set(l1.overlap["vacated_ranks"]) == {a.rank for a in l1.assignments if a.tokens == 0}


def test_every_arm_partitions_every_item_exactly_once():
    items = _items(32)
    for arm in cs.ARMS:
        plan = cs.build_plan(arm, items, world_size=8, device_family="h200")
        seen = sorted(i for a in plan.assignments for i in a.item_indices)
        assert seen == list(range(len(items))), arm


# --------------------------------------------------------------------------------- (c)


def test_delta_latest_async_clock_coalesces_bursts_with_zero_blocking_wait():
    """(c) A burst collapses into far fewer writes, and submit() never blocks."""
    import time

    n_ranks, n_submits = 8, 64
    backend = cs.DryRunClockBackend(latency_s=0.01)  # a slow actuator, so bursts pile up
    clock = cs.DeltaLatestAsyncClock(backend=backend, n_ranks=n_ranks, device_family="h100")
    try:
        t0 = time.perf_counter()
        for i in range(n_submits):
            clock.submit({r: 900 + 15 * ((i + r) % 20) for r in range(n_ranks)})
        burst_s = time.perf_counter() - t0

        # The critical path never waited on the backend.
        assert clock.critical_path_block_ms == 0.0
        # ... and it provably could not have: a serial burst would have cost this much.
        assert burst_s < n_submits * backend.latency_s / 4

        drained_ms = clock.drain(timeout_s=10.0)
        assert drained_ms >= 0.0
        assert clock.submitted == n_submits
        assert clock.coalesced > 0, "Latest-Wins slot never absorbed an unconsumed target"
        assert clock.writes < n_submits, f"{clock.writes} writes for {n_submits} submits is not coalescing"
        # Blocking stays charged to drain(), which only runs off the critical path.
        assert clock.critical_path_block_ms == 0.0
    finally:
        clock.close()


def test_delta_only_dedup_drops_repeated_targets():
    backend = cs.DryRunClockBackend()
    with cs.DeltaLatestAsyncClock(backend=backend, n_ranks=4, device_family="h100") as clock:
        first = clock.submit({0: 1500, 1: 1500})
        assert first == {0: 1500, 1: 1500}
        clock.drain()
        # Identical target -> nothing survives the delta filter.
        assert clock.submit({0: 1500, 1: 1500}) == {}
        # Partial change -> only the changed rank survives.
        assert clock.submit({0: 1500, 1: 1200}) == {1: 1200}
        clock.drain()
        assert clock.dedup_dropped == 3
        assert clock.requested == {0: 1500, 1: 1200, 2: 0, 3: 0}
        assert clock.nonzero_locks() == 2


def test_latest_wins_slot_applies_the_newest_target():
    """A coalesced burst must leave the hardware at the *last* requested clock."""
    backend = cs.DryRunClockBackend(latency_s=0.01)
    with cs.DeltaLatestAsyncClock(backend=backend, n_ranks=2, device_family="h100") as clock:
        for mhz in (1200, 1350, 1500, 1650, 1800):
            clock.submit({0: mhz})
        clock.drain(timeout_s=10.0)
        assert clock.requested[0] == 1800
        applied = {}
        for batch in backend.writes:
            applied.update(batch)
        assert applied[0] == 1800


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_transition_energy_is_continuous_and_carries_no_dead_spin_penalty(family):
    """Ramp energy is an integral of a continuous traversal, not a stall penalty."""
    dev = cs.get_device(family)
    tokens = dev.cap_tokens // 2

    assert cs.transition_energy_j(dev, 1500, 1500, tokens)["ramp_j"] == 0.0

    up = cs.transition_energy_j(dev, dev.park_mhz, dev.sm_mhz_max, tokens)
    down = cs.transition_energy_j(dev, dev.sm_mhz_max, dev.park_mhz, tokens)

    # Stepping up costs a little; stepping down is a credit. A dead-spin model could
    # never produce a negative delta.
    assert up["delta_j"] > 0.0
    assert down["delta_j"] < 0.0
    assert up["delta_j"] == pytest.approx(-down["delta_j"], rel=1e-9)

    # The fictitious 2 * switch_ms * TDP dead-spin penalty, for comparison.
    fictitious_j = 2.0 * (dev.switch_ms / 1000.0) * dev.power_cap_w
    assert up["ramp_j"] < fictitious_j
    assert up["delta_j"] < 0.25 * fictitious_j

    # Ramp energy is bounded by the two endpoint powers it interpolates between.
    lo = dev.sustained_power_w(dev.park_mhz, tokens)
    hi = dev.sustained_power_w(dev.sm_mhz_max, tokens)
    assert lo * up["switch_s"] <= up["ramp_j"] <= hi * up["switch_s"]


def test_backend_selection_never_hardcodes_a_daemon_path(monkeypatch):
    monkeypatch.delenv(cs.CLOCK_SOCKET_ENV, raising=False)
    with pytest.raises(ValueError, match=cs.CLOCK_SOCKET_ENV):
        cs.UnixSocketClockBackend()
    assert cs.make_backend("dry-run").kind == "dry-run"
    # No GPU here, so "auto" must degrade to dry-run rather than explode.
    assert cs.make_backend("auto", visible_ranks=1).kind in {"dry-run", "nvml", "socket"}
    with pytest.raises(ValueError, match="unknown clock backend"):
        cs.make_backend("telepathy")


# --------------------------------------------------------------------------------- (d)

# One deterministic observation script, replayed below. Latency is expressed as a
# multiple of the phase deadline reference handed to the controller.
_WARMUP_STEPS = 5
_OBSERVATIONS: tuple[tuple[int, float], ...] = (
    (0, 0.50),  # warmup: enormous slack, must not move a target
    (1, 0.50),
    (2, 0.50),
    (3, 0.50),
    (4, 0.50),
    (5, 0.80),  # eval 1: slack 0.238 > margin -> 1st confirmation
    (6, 0.80),  # eval 2: patience reached -> step down
    (7, 0.80),  # eval 3: 1st confirmation again
    (8, 0.80),  # eval 4: patience reached -> step down
    (9, 1.04),  # eval 5: slack eroded to 0.0095 -> safety veto, restore opening
    (10, 0.80),  # eval 6: vetoed latch holds, no further step-downs
    (11, 0.80),  # eval 7: still latched
)
_OPENING_MHZ = 1800


def _replay(controller, baseline_s: float = 1.0):
    return [
        controller.observe(step=step, phase="rollout", measured_s=factor * baseline_s, baseline_s=baseline_s)
        for step, factor in _OBSERVATIONS
    ]


def _fresh_controller():
    return cs.ClosedLoopController(
        device_family="h100",
        opening_targets={"rollout": _OPENING_MHZ},
        config=cs.ClosedLoopConfig(warmup_steps=_WARMUP_STEPS),
    )


def test_closed_loop_step_down_and_veto_are_warmup_isolated():
    """(d) Warmup steps are observed but never act; feedback starts exactly after."""
    controller = _fresh_controller()
    decisions = _replay(controller)

    warmup = decisions[:_WARMUP_STEPS]
    assert all(d.action == "warmup" for d in warmup)
    assert all(not d.evaluated for d in warmup)
    assert all(d.target_mhz == _OPENING_MHZ for d in warmup)
    assert all(not d.changed for d in warmup)

    report = controller.report()
    assert report["warmup_observations"] == _WARMUP_STEPS
    assert report["warmup_steps"] == _WARMUP_STEPS
    # Every eval, and only the evals, came from post-warmup steps.
    assert report["feedback_evals"] == len(_OBSERVATIONS) - _WARMUP_STEPS
    assert all(d.evaluated for d in decisions[_WARMUP_STEPS:])


def test_closed_loop_transitions_are_exactly_as_scripted():
    """(d) The step-down / veto sequence is fully determined by the observations."""
    controller = _fresh_controller()
    decisions = _replay(controller)
    actions = [d.action for d in decisions]

    assert actions == [
        "warmup", "warmup", "warmup", "warmup", "warmup",
        "hold",       # 1st confirmation
        "step_down",  # patience reached
        "hold",       # 1st confirmation again
        "step_down",
        "veto",       # slack eroded
        "hold",       # latched off
        "hold",
    ]  # fmt: skip

    grid = cs.get_device("h100").clock_grid()
    step = grid[grid.index(_OPENING_MHZ) - 1]
    assert decisions[6].target_mhz == step
    assert decisions[8].target_mhz == grid[grid.index(_OPENING_MHZ) - 2]
    assert decisions[9].target_mhz == _OPENING_MHZ  # veto restored the opening clock

    report = controller.report()
    assert report["feedback_evals"] == 7
    assert report["applied_step_downs"] == 2
    assert report["applied_vetoes"] == 1
    assert report["targets_changed"] == 3  # two step-downs plus the restore
    assert report["vetoed_phases"] == ["rollout"]
    assert report["final_targets"] == {"rollout": _OPENING_MHZ}


def test_closed_loop_is_deterministic_across_replays():
    """(d) Same observations in, byte-identical decisions out."""

    def fingerprint(controller, decisions):
        return (
            [(d.step, d.phase, d.action, round(d.residual_slack, 12), d.target_mhz, d.evaluated) for d in decisions],
            controller.report(),
        )

    a = _fresh_controller()
    b = _fresh_controller()
    assert fingerprint(a, _replay(a)) == fingerprint(b, _replay(b))

    # Scale-invariance: residual slack is a ratio, so the deadline unit cannot matter.
    c = _fresh_controller()
    scaled = _replay(c, baseline_s=7.5)
    assert [d.action for d in scaled] == [d.action for d in _replay(_fresh_controller())]
    assert c.report()["applied_step_downs"] == 2


def test_closed_loop_never_steps_below_its_floor():
    controller = cs.ClosedLoopController(
        device_family="h100",
        opening_targets={"train": 1000},
        config=cs.ClosedLoopConfig(warmup_steps=0, patience=1),
    )
    for step in range(200):
        controller.observe(step=step, phase="train", measured_s=0.05, baseline_s=1.0)
    floor = controller.report()["floor_mhz"]
    assert controller.targets()["train"] >= floor
    assert controller.report()["applied_vetoes"] == 0


# --------------------------------------------------------------------------------- (e)


def _write_inputs(tmp_path: Path, family: str = "h100") -> tuple[Path, Path]:
    items = _items(40)
    dataset = tmp_path / "trace.jsonl"
    with open(dataset, "w") as fh:
        for it in items:
            fh.write(json.dumps({"prompt": "x" * (4 * it["seq_len"]), "gen_len": it["gen_len"]}) + "\n")
    calib = tmp_path / "calib.json"
    cs.dump_calibration(calib, cs.synthesize_calibration(family, n_samples=28, seed=31337), family)
    return dataset, calib


BENCH_WARMUP_STEPS = 5
BENCH_MEAS_STEPS = 20
BENCH_ARMS = ("Native", "L1", "L2", "L1+L2", "ClosedLoop")


@pytest.fixture(scope="module")
def bench_run(tmp_path_factory):
    """Run ``bench_e2e.py --dry-run`` once; several tests read its artifacts."""
    tmp_path = tmp_path_factory.mktemp("bench_e2e")
    dataset, calib = _write_inputs(tmp_path)
    out_dir = tmp_path / "out"

    proc = subprocess.run(
        [
            sys.executable,
            str(PKG_DIR / "bench_e2e.py"),
            "--dataset-jsonl",
            str(dataset),
            "--calib-json",
            str(calib),
            "--device-family",
            "h100",
            "--warmup-steps",
            str(BENCH_WARMUP_STEPS),
            "--meas-steps",
            str(BENCH_MEAS_STEPS),
            "--arms",
            ",".join(BENCH_ARMS),
            "--out-dir",
            str(out_dir),
            "--world-size",
            "8",
            "--dry-run",
        ],  # fmt: skip
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=900,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert proc.stderr.strip() == "", proc.stderr
    return types.SimpleNamespace(proc=proc, out_dir=out_dir, dataset=dataset, calib=calib, arms=list(BENCH_ARMS))


def test_bench_e2e_dry_run_writes_valid_artifacts(bench_run):
    """(e) The CLI runs clean on CPU and its three artifacts are internally consistent."""
    out_dir, arms = bench_run.out_dir, bench_run.arms
    dataset, calib = bench_run.dataset, bench_run.calib

    iter_path = out_dir / "iter_progress.jsonl"
    result_path = out_dir / "result.json"
    sums_path = out_dir / "SHA256SUMS"
    for path in (iter_path, result_path, sums_path):
        assert path.is_file(), f"{path.name} was not written"
        assert path.stat().st_size > 0

    # --- SHA256SUMS covers the other two artifacts and the digests match.
    digests = {}
    for line in sums_path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        digests[name] = digest
    assert set(digests) == {"iter_progress.jsonl", "result.json"}
    for name, digest in digests.items():
        assert hashlib.sha256((out_dir / name).read_bytes()).hexdigest() == digest, name

    # --- iter_progress.jsonl is valid JSONL and tags every record.
    records = [json.loads(line) for line in iter_path.read_text().splitlines() if line.strip()]
    assert records
    assert all({"event", "arm", "counted"} <= set(r) for r in records)
    measured = [r for r in records if r.get("stage") == "measured"]
    warmup = [r for r in records if r.get("stage") == "warmup"]
    assert len(measured) == 20 * len(arms)
    assert len(warmup) == 5 * len(arms)
    assert all(r["counted"] for r in measured)
    assert not any(r["counted"] for r in warmup)
    # Warmup step indices come strictly before measured ones, per arm.
    for arm in arms:
        w = [r["step"] for r in warmup if r["arm"] == arm]
        m = [r["step"] for r in measured if r["arm"] == arm]
        assert w == list(range(5))
        assert m == list(range(5, 25))

    # --- result.json: iso-token parity, exclusion ledger, provenance, lock counts.
    doc = json.loads(result_path.read_text())
    assert doc["mode"] == "dry-run"
    assert doc["tok_r"] == 1.0
    assert doc["config"]["warmup_steps"] == 5
    assert doc["config"]["meas_steps"] == 20
    assert sorted(doc["arms"]) == sorted(arms)

    for arm in arms:
        res = doc["arms"][arm]
        assert f"{res['tok_r']:.4f}" == "1.0000", arm
        assert res["meas_steps"] == 20
        assert res["clock"]["critical_path_block_ms"] == 0.0, arm
        expected_locks = 0 if arm in {"Native", "L1"} else None
        if expected_locks == 0:
            assert res["nonzero_lock_count"] == 0, arm
            assert res["locked_targets"] == {}, arm
        else:
            assert res["nonzero_lock_count"] > 0, arm
            assert res["locked_targets"], arm

        # Everything that is not a measured step is accounted for as excluded.
        excluded = {s["stage"] for s in res["exclusions"]["excluded_stages"]}
        assert {"ray_vllm_init", "communicator_prewarm", "weight_sync_prewarm", "warmup_steps"} <= excluded
        assert res["exclusions"]["excluded_wall_s"] >= 0.0

    assert doc["arms"]["ClosedLoop"]["controller"]["warmup_steps"] == 5
    assert doc["arms"]["ClosedLoop"]["controller"]["warmup_observations"] == 5 * len(cs.PHASES)
    assert doc["arms"]["ClosedLoop"]["controller"]["feedback_evals"] == 20 * len(cs.PHASES)

    cm = doc["cost_model"]
    assert cm["freq_aware"]["holdout_mape"] < cm["freq_oblivious_linear"]["holdout_mape"]

    prov = doc["provenance"]
    assert prov["script_sha256"] == hashlib.sha256((PKG_DIR / "bench_e2e.py").read_bytes()).hexdigest()
    assert prov["dataset"]["sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert prov["calibration"]["sha256"] == hashlib.sha256(calib.read_bytes()).hexdigest()
    assert prov["upstream_partitioner"]["function"] == "get_seqlen_balanced_partitions"


# ------------------------------------------------- per-iteration metric reporting

_PER_ITER_FIELDS = (
    "mean_iter_time_s",
    "mean_iter_energy_j",
    "delta_iter_time_s",
    "delta_iter_time_pct",
    "iter_energy_reduction_j",
    "iter_energy_reduction_pct",
)


def test_per_iteration_averages_divide_measured_totals_by_meas_steps(bench_run):
    """``mean_iter_*`` is the measured total over ``meas_steps``, warmup excluded."""
    doc = json.loads((bench_run.out_dir / "result.json").read_text())

    for arm in bench_run.arms:
        res = doc["arms"][arm]
        assert set(_PER_ITER_FIELDS) <= set(res), arm
        assert res["meas_steps"] == BENCH_MEAS_STEPS
        assert res["warmup_steps"] == BENCH_WARMUP_STEPS

        # mean_iter_time_s == total_time_s / meas_steps
        assert res["mean_iter_time_s"] == pytest.approx(res["total_time_s"] / BENCH_MEAS_STEPS, rel=0, abs=5e-7), arm
        # mean_iter_energy_j == total_energy_j / meas_steps
        assert res["mean_iter_energy_j"] == pytest.approx(res["total_energy_j"] / BENCH_MEAS_STEPS, rel=0, abs=5e-5), (
            arm
        )

        # The divisor is meas_steps, not meas_steps + warmup_steps. With warmup folded
        # in, the average would be strictly smaller, so these must differ.
        wrong_divisor = res["total_time_s"] / (BENCH_MEAS_STEPS + BENCH_WARMUP_STEPS)
        assert res["mean_iter_time_s"] > wrong_divisor, arm

        # The measured per-step records sum back to the reported totals. Transition
        # energy is counted in total_energy_j on top of the per-step phase energy.
        steps = res["steps"]
        assert len(steps) == BENCH_MEAS_STEPS, arm
        assert sum(s["step_s"] for s in steps) == pytest.approx(res["total_time_s"], rel=1e-6), arm
        assert sum(s["step_j"] for s in steps) + res["transition_j"] == pytest.approx(
            res["total_energy_j"], rel=1e-6
        ), arm

        assert res["mean_iter_time_s"] > 0.0, arm
        assert res["mean_iter_energy_j"] > 0.0, arm


def test_per_iteration_comparison_against_native_is_exact(bench_run):
    """Each arm's deltas are exactly the published formulas over the published means."""
    doc = json.loads((bench_run.out_dir / "result.json").read_text())
    native = doc["arms"]["Native"]
    base_t = native["mean_iter_time_s"]
    base_j = native["mean_iter_energy_j"]

    # The baseline compares to itself as zero on every axis.
    assert native["delta_iter_time_s"] == 0.0
    assert native["delta_iter_time_pct"] == 0.0
    assert native["iter_energy_reduction_j"] == 0.0
    assert native["iter_energy_reduction_pct"] == 0.0

    for arm in bench_run.arms:
        res = doc["arms"][arm]
        assert res["delta_iter_time_s"] == round(res["mean_iter_time_s"] - base_t, 6), arm
        assert res["delta_iter_time_pct"] == round(100.0 * (res["mean_iter_time_s"] / base_t - 1.0), 4), arm
        # Positive reduction == energy saved relative to Native.
        assert res["iter_energy_reduction_j"] == round(base_j - res["mean_iter_energy_j"], 4), arm
        assert res["iter_energy_reduction_pct"] == round(100.0 * (1.0 - res["mean_iter_energy_j"] / base_j), 4), arm
        # Sign agreement: a joule saving and a percentage saving cannot disagree.
        assert (res["iter_energy_reduction_j"] > 0) == (res["iter_energy_reduction_pct"] > 0), arm
        assert (res["delta_iter_time_s"] > 0) == (res["delta_iter_time_pct"] > 0), arm

    # At least one frequency-aware arm must actually reduce per-iteration energy,
    # otherwise the metric is being reported but the mechanism is doing nothing.
    assert any(doc["arms"][a]["iter_energy_reduction_j"] > 0.0 for a in ("L2", "L1+L2", "ClosedLoop"))


def test_per_iteration_metrics_block_mirrors_the_arm_records(bench_run):
    """The top-level summary block restates the arm records, not a second computation."""
    doc = json.loads((bench_run.out_dir / "result.json").read_text())
    block = doc["per_iteration_metrics"]

    assert block["baseline_arm"] == "Native"
    assert block["meas_steps"] == BENCH_MEAS_STEPS
    assert block["warmup_steps_excluded"] == BENCH_WARMUP_STEPS
    assert set(block["definitions"]) == set(_PER_ITER_FIELDS)
    assert sorted(block["per_arm"]) == sorted(bench_run.arms)

    for arm in bench_run.arms:
        summary = block["per_arm"][arm]
        assert set(summary) == set(_PER_ITER_FIELDS), arm
        for field in _PER_ITER_FIELDS:
            assert summary[field] == doc["arms"][arm][field], f"{arm}.{field}"


def test_round_one_metric_field_names_still_resolve(bench_run):
    """Backward compatibility: the old names remain and agree with the new ones."""
    doc = json.loads((bench_run.out_dir / "result.json").read_text())
    for arm in bench_run.arms:
        res = doc["arms"][arm]
        assert res["sim_per_step_s"] == res["mean_iter_time_s"], arm
        assert res["sim_per_step_j"] == res["mean_iter_energy_j"], arm
        assert res["sim_total_s"] == res["total_time_s"], arm
        assert res["sim_total_j"] == res["total_energy_j"], arm
        assert res["delta_t_pct"] == res["delta_iter_time_pct"], arm
        assert {"energy_ratio_vs_native", "edp_ratio_vs_native"} <= set(res), arm


def test_cli_output_states_per_iteration_averages(bench_run):
    """The CLI must name what it averages, so a reader cannot mistake it for a total."""
    stdout = bench_run.proc.stdout
    assert f"{BENCH_MEAS_STEPS} measured iterations" in stdout
    assert f"{BENCH_WARMUP_STEPS} warmup iterations 100% excluded" in stdout
    assert "per-iteration averages" in stdout
    assert "energy reduction is positive when the arm saves energy vs Native" in stdout

    doc = json.loads((bench_run.out_dir / "result.json").read_text())
    for arm in bench_run.arms:
        res = doc["arms"][arm]
        line = next(line for line in stdout.splitlines() if f" {arm:<11} " in line)
        assert f"mean_iter_time={res['mean_iter_time_s'] * 1e3:.2f}ms" in line, arm
        assert f"mean_iter_energy={res['mean_iter_energy_j']:.1f}J" in line, arm
        assert f"{res['delta_iter_time_pct']:+.2f}%" in line, arm
        assert f"saved {res['iter_energy_reduction_j']:+.1f}J" in line, arm
        assert f"{res['iter_energy_reduction_pct']:+.2f}%" in line, arm


def test_bench_e2e_rejects_unknown_arms_and_missing_inputs(tmp_path):
    def run(*extra):
        return subprocess.run(
            [sys.executable, str(PKG_DIR / "bench_e2e.py"), "--out-dir", str(tmp_path / "o"), *extra],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=300,
        )

    assert run("--dry-run", "--arms", "Native,Teleport").returncode != 0
    # Native is the iso-token reference; dropping it is refused rather than guessed at.
    assert run("--dry-run", "--arms", "L2").returncode != 0
    # Hardware mode needs a model path.
    assert run("--meas-steps", "1").returncode != 0
    assert run("--dry-run", "--dataset-jsonl", str(tmp_path / "nope.jsonl")).returncode != 0


# --------------------------------------------------------------------------------- (f)


def _forbidden_patterns() -> dict[str, re.Pattern]:
    """Build the sanitization patterns from parts, so no literal secret lives here."""
    user_dirs = "|".join(["Users", "home", "mnt", "Volumes", "export", "scratch"])
    private_tlds = "|".join(["local", "internal", "intranet", "corp", "lan", "home", "localdomain"])
    key_words = "|".join(["api[_-]?key", "secret[_-]?key", "access[_-]?token", "password", "passwd"])
    return {
        # Any dotted quad: the sources address GPUs by rank, never by address.
        "ipv4_literal": re.compile(r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?![\w.])"),
        "ipv6_literal": re.compile(r"(?<![\w:])(?:[0-9a-fA-F]{1,4}:){5,7}[0-9a-fA-F]{1,4}(?![\w:])"),
        # Absolute home/scratch paths carrying an account or machine name.
        "user_path": re.compile(r"/(?:" + user_dirs + r")/[A-Za-z0-9._-]+"),
        # Hostnames on a private suffix.
        "private_hostname": re.compile(r"\b[a-z0-9][a-z0-9-]{2,}\.(?:" + private_tlds + r")\b", re.IGNORECASE),
        # Credential material.
        "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "private_key_block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        "bearer_token": re.compile(r"\b(?:sk|ghp|gho|xox[baprs])[-_][A-Za-z0-9]{16,}\b"),
        "assigned_credential": re.compile(r"(?i)\b(?:" + key_words + r")\b\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']"),
        "ssh_userhost": re.compile(r"\bssh\s+[A-Za-z0-9._-]+@[A-Za-z0-9.-]+"),
    }


def _scanned_files() -> list[Path]:
    files = sorted(PKG_DIR.rglob("*.py")) + sorted(TEST_DIR.rglob("*.py"))
    assert len(files) >= 6, f"expected the clockstrider sources, found {[f.name for f in files]}"
    return files


def test_no_private_hostnames_paths_or_credentials_in_sources():
    """(f) Nothing host-specific or secret is checked in under either directory."""
    patterns = _forbidden_patterns()
    hits: list[str] = []
    for path in _scanned_files():
        rel = path.relative_to(REPO_ROOT)
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            for name, pattern in patterns.items():
                match = pattern.search(line)
                if match:
                    hits.append(f"{rel}:{lineno}: {name} matched {match.group(0)[:24]!r}")
    assert hits == [], "sanitization failures:\n" + "\n".join(hits)


def test_sanitization_patterns_actually_detect_their_targets():
    """A scanner that matches nothing would pass the check above vacuously."""
    patterns = _forbidden_patterns()
    # Samples assembled from parts at runtime, so no literal lands in this file.
    samples = {
        "ipv4_literal": ".".join(["10", "0", "0", "1"]),
        "ipv6_literal": ":".join(["fe80", "0", "0", "0", "1", "2", "3", "4"]),
        "user_path": "/" + "Users" + "/" + "someone" + "/data",
        "private_hostname": "node07" + "." + "internal",
        "aws_access_key": "AKIA" + "B" * 16,
        "private_key_block": "-----BEGIN " + "RSA " + "PRIVATE KEY-----",
        "bearer_token": "sk" + "-" + "A" * 24,
        "assigned_credential": "api_key" + ' = "' + "z" * 12 + '"',
        "ssh_userhost": "ssh " + "someone" + "@" + "box" + ".example",
    }
    assert set(samples) == set(patterns)
    for name, sample in samples.items():
        assert patterns[name].search(sample), f"{name} failed to match its own sample"


def test_clockstrider_imports_without_torch_ray_or_vllm(tmp_path):
    """The package must stay usable on a CPU-only host.

    Checked in a fresh interpreter: this process has already imported plenty (pytest,
    torch, pynvml via the backend-selection test), so ``sys.modules`` here says nothing.
    """
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys, types, importlib\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "try:\n"
        "    importlib.import_module('verl')\n"
        "except Exception:\n"
        "    stub = types.ModuleType('verl')\n"
        f"    stub.__path__ = [{str(REPO_ROOT / 'verl')!r}]\n"
        "    sys.modules['verl'] = stub\n"
        "importlib.import_module('verl.clockstrider')\n"
        "heavy = [m for m in ('torch', 'ray', 'vllm', 'pynvml') if m in sys.modules]\n"
        "print(','.join(heavy))\n"
    )
    proc = subprocess.run([sys.executable, str(probe)], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "", f"importing verl.clockstrider pulled in {proc.stdout.strip()}"

    assert sorted(cs.DEVICE_FAMILIES) == sorted(DEVICE_FAMILIES)
    assert cs.ARMS == ("Native", "L1", "L2", "L1+L2", "ClosedLoop")
