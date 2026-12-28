"""Matched five-arm evidence, strict workload equality and append-only progress."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from threading import Thread

from .clocks import ARMS
from .meter import Trace, summarize

METRICS = ("T_ns", "E_mj", "B_gpu_ns")
ACTIONS = ("step_downs", "rollbacks", "vetoes", "holds")


def order() -> tuple[tuple[str, ...], ...]:
    """Return ten warmups and fifty measured inputs with paired reversal."""
    rng = random.Random(2027)
    out = []
    for k in range(6):
        labels = [ARMS[i] for i in (0, 1, 3, 4, 2)]
        shifts = list(range(5))
        if k > 1:
            rng.shuffle(labels)
            rng.shuffle(shifts)
        for shift in shifts:
            arms = tuple(labels[(i + shift) % 5] for i in (0, 1, 4, 2, 3))
            out.extend((arms, arms[::-1]))
    return tuple(out)


def digest(data: object) -> str:
    """Bind ordered data by value. Never serialize individual token IDs into logs."""
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class Work:
    """Observed invariants from the actual training path, before timing reduction.

    Trajectory binds identities and ordered token IDs in source order. Policy
    binds precision, checkpointing, optimizer, memory and offload settings.
    """

    trajectory: str
    policy: str
    generated_tokens: int
    updated_tokens: int
    training_flops: int
    old_policy_tokens: int
    weight_refreshes: int

    def validate(self) -> None:
        """Reject unavailable evidence, including placeholder old log probabilities."""
        for value in (self.trajectory, self.policy):
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("invalid workload digest")
        for value in (
            self.generated_tokens,
            self.updated_tokens,
            self.training_flops,
            self.old_policy_tokens,
            self.weight_refreshes,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError("missing training evidence")


@dataclass(frozen=True)
class Evidence:
    """Bind dispatch and feedback actions to a completed execution."""

    work: Work
    placement: str
    frequency_corrections: int = 0
    actions: tuple[str, ...] = ()
    rewrites: int = 0
    migration_bytes: int = 0
    accepted_moves: int = 0

    def validate(self, index: int, arm: str) -> None:
        """Check planner isolation and reject invalid action evidence."""
        self.work.validate()
        if len(self.placement) != 64 or any(c not in "0123456789abcdef" for c in self.placement):
            raise ValueError("missing placement identity")
        if any(
            type(v) is not int or v < 0
            for v in (
                self.frequency_corrections,
                self.rewrites,
                self.migration_bytes,
                self.accepted_moves,
            )
        ):
            raise ValueError("invalid counter")
        if bool(self.accepted_moves) != bool(self.migration_bytes):
            raise ValueError("missing migration confirmation")
        if arm == "Native" and self.frequency_corrections:
            raise ValueError("Native may only use the original Boost model")
        if self.actions or self.rewrites:
            if arm != "L2-full" or index < 10:
                raise ValueError("feedback outside measured full arm")
            if not set(self.actions) <= set(ACTIONS):
                raise ValueError("unrecognized feedback action")


def delta(x: float, ref: float) -> float | None:
    """Relative percent change. Leave undefined ratios absent."""
    return 100 * (x / ref - 1) if ref else None


def compare(rows: Sequence[dict], native: Sequence[dict]) -> dict:
    """Compare paired input totals and derive average power from gross energy."""
    if not rows or [x["index"] for x in rows] != [x["index"] for x in native]:
        raise ValueError("unpaired inputs")
    a, b = ({k: sum(r[k] for r in series) for k in METRICS} for series in (rows, native))
    return dict(
        T=delta(a["T_ns"], b["T_ns"]),
        E=delta(a["E_mj"], b["E_mj"]),
        B=delta(a["B_gpu_ns"], b["B_gpu_ns"]),
        P_avg=delta(a["E_mj"] / a["T_ns"], b["E_mj"] / b["T_ns"]),
    )


class Journal:
    """Write progress and raw evidence off the control path in a new directory."""

    def __init__(self, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=False)
        self._path = dest
        self._pending: SimpleQueue[tuple[str, object] | None] = SimpleQueue()
        self._error: Exception | None = None
        self._closed = False
        self._worker = Thread(target=self._write, daemon=True)
        self._worker.start()

    def _write(self) -> None:
        try:
            with (
                (self._path / "iter_progress.jsonl").open("x") as progress,
                (self._path / "rank_evidence.jsonl").open("x") as raw,
            ):
                while True:
                    entry = self._pending.get()
                    if entry is None:
                        return
                    kind, data = entry
                    stream = raw if kind == "raw" else progress
                    stream.write(json.dumps(data, default=asdict, allow_nan=False, separators=(",", ":")) + "\n")
                    stream.flush()
        except Exception as exc:
            self._error = exc

    def send(self, kind: str, value: object) -> None:
        """Accept an owned immutable snapshot for CPU serialization."""
        if kind not in ("raw", "progress") or self._closed or self._error:
            raise RuntimeError("unavailable progress journal") from self._error
        self._pending.put((kind, value))

    def close(self) -> None:
        """Drain both streams after timing and propagate any write failure."""
        if not self._closed:
            self._closed = True
            self._pending.put(None)
            self._worker.join()
        if self._error:
            raise RuntimeError("incomplete evidence journal") from self._error

    def __enter__(self) -> Journal:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class Block:
    """Validate observed work against the frozen tape and compute paired totals."""

    def __init__(self, width: int, tape: Sequence[Work], journal: Journal) -> None:
        if width not in (8, 16) or len(tape) != 60:
            raise ValueError("expected 60 registered inputs at width 8 or 16")
        for w in tape:
            w.validate()
        self._expected = tuple((i, a) for i, row in enumerate(order()) for a in row)
        self._tape = tuple(tape)
        self._width = width
        self._journal = journal
        self._rows: dict[tuple[int, str], dict] = {}
        self._failed = False

    def record(self, rows: Sequence[Trace], evidence: Evidence) -> dict:
        """Preserve raw evidence first. Never fill a missing or anomalous cut."""
        if self._failed or len(self._rows) >= len(self._expected):
            raise RuntimeError("block is already sealed or failed")
        self._failed = True
        self._journal.send("raw", (tuple(rows), evidence))
        i, arm = self._expected[len(self._rows)]
        result = summarize(rows, self._width)
        if (result["index"], result["arm"]) != (i, arm):
            raise ValueError("unexpected input or execution order")
        evidence.validate(i, arm)
        if evidence.work != self._tape[i]:
            raise ValueError("token, work or policy mismatch")
        counts = Counter(evidence.actions)
        result.update(
            FLOP_r=1.0,
            placement=evidence.placement,
            frequency_corrections=evidence.frequency_corrections,
            feedback_evals=len(evidence.actions),
            rewrites=evidence.rewrites,
            rollbacks_or_vetoes=counts["rollbacks"] + counts["vetoes"],
            accepted_moves=evidence.accepted_moves,
            migration_bytes=evidence.migration_bytes,
            **{k: counts[k] for k in ACTIONS},
        )
        self._rows[i, arm] = result
        hits = [j for j in range(10, i + 1) if (j, arm) in self._rows and (j, "Native") in self._rows]
        result["matched_inputs"] = len(hits)
        result["cumulative_delta_pct"] = (
            compare(
                [self._rows[j, arm] for j in hits],
                [self._rows[j, "Native"] for j in hits],
            )
            if hits
            else None
        )
        if all((i, a) in self._rows for a in ARMS):
            for group in (("Native", "L2-only"), ("L1", "L2-open", "L2-full")):
                if len({self._rows[i, a]["placement"] for a in group}) != 1:
                    result["anomaly_flag"] = True
                    result["anomalies"].append("unmatched_placement")
        self._journal.send("progress", result)
        self._failed = bool(result["anomaly_flag"])
        if self._failed:
            raise RuntimeError(f"HOLD input {i} arm {arm}: {result['anomalies']}")
        return dict(result)

    def finish(self) -> dict:
        """Return complete measured rows only, including signed savings per input."""
        self._journal.close()
        if self._failed or tuple(self._rows) != self._expected:
            raise RuntimeError("HOLD incomplete block")

        def measured(a: str) -> list[dict]:
            return [self._rows[i, a] for i in range(10, 60)]

        native = measured("Native")
        reports = {}
        holds = []
        for arm in ARMS:
            data = measured(arm)
            totals = {
                k: sum(r[k] for r in data)
                for k in (
                    *METRICS,
                    *ACTIONS,
                    "frequency_corrections",
                    "feedback_evals",
                    "rollbacks_or_vetoes",
                    "rewrites",
                    "samples",
                    "throttle_0x4",
                    "clock_writes",
                    "clock_resets",
                    "accepted_moves",
                    "migration_bytes",
                )
            }
            if arm in ARMS[:2] and (totals["clock_writes"] or totals["clock_resets"]):
                raise RuntimeError("HOLD unexpected hardware write")
            if arm != "Native" and not totals["frequency_corrections"]:
                holds.append(arm + " missing cost correction")
            if arm in ARMS[2:] and not totals["clock_writes"]:
                holds.append(arm + " no hardware lock")
            if arm == "L2-full" and not totals["feedback_evals"]:
                holds.append("missing feedback evaluation")
            reports[arm] = dict(
                **totals,
                mean_T_s=totals["T_ns"] / 50e9,
                mean_E_kj=totals["E_mj"] / 50e6,
                iter_energy_saved_kj=(sum(r["E_mj"] for r in native) - totals["E_mj"]) / 50e6,
                delta_pct=compare(data, native),
                FLOP_r=1.0,
                changed=sum(r["placement"] != b["placement"] for r, b in zip(data, native, strict=True)),
                cw_wait_ms=max(r["cw_wait_ms"] for r in data),
                throttle_0x4_pct=100 * totals["throttle_0x4"] / totals["samples"],
            )
        changed = reports["L1"]["changed"]
        if not changed:
            holds.append("unchanged placement")
        return dict(
            arms=reports,
            HOLD=holds,
            changed=changed,
            l2_only_locks=reports["L2-only"]["clock_writes"],
            joint_locks=reports["L2-open"]["clock_writes"],
            measured_inputs=50,
            warmup_inputs_excluded=10,
        )
