"""Endpoint energy, uncapped telemetry and integer nanosecond partitions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Event, Thread
from time import monotonic_ns
from typing import TypeVar

from .clocks import ARMS, CLOCKS, WAIT_LIMIT_NS, Board, ClockLane, Command

STATES = ("active", "sync", "handoff", "tail", "clock")


@dataclass(frozen=True)
class Poll:
    """A poll belongs to a window only when both endpoints are inside it."""

    start_ns: int
    end_ns: int
    sm_mhz: int
    power_mw: int
    reasons: int


@dataclass(frozen=True)
class Trace:
    """Rank-local timestamps from one observer, including both energy readings."""

    index: int
    arm: str
    rank: int
    pre_ns: int
    initial_mj: int
    start_ns: int
    end_ns: int
    final_mj: int
    post_ns: int
    events: tuple[tuple[str, int], ...]
    commands: tuple[Command, ...]
    polls: tuple[Poll, ...]
    clean_at_cut: bool
    error: str | None = None

    @property
    def elapsed(self) -> int:
        """Return local elapsed time in integer nanoseconds."""
        return self.end_ns - self.start_ns

    @property
    def mj(self) -> int:
        """Return gross board energy in millijoules."""
        return self.final_mj - self.initial_mj


class Window:
    """One window per owner. Start the sampler before the measured cut.

    The training loop supplies the existing host-observed completion events
    and posts a release early enough to finish inside the window. Only call
    finish after all work, including the usual weight refresh, has completed.
    """

    def __init__(
        self,
        lane: ClockLane,
        index: int,
        rank: int,
        interval_s: float = 0.01,
        now: Callable[[], int] = monotonic_ns,
    ) -> None:
        if not 0 <= index < 60 or not 0 <= rank < 16 or not 0 < interval_s <= 1:
            raise ValueError("invalid input, rank or poll interval")
        self.lane, self.index, self.rank = lane, index, rank
        self._now, self._interval = now, interval_s
        self._events: list[tuple[str, int]] = []
        self._polls: list[Poll] = []
        self._fault: str | None = None
        self._stop = Event()
        self._thread = Thread(target=self._sample, args=(lane.board,), daemon=True)
        self._state = "new"

    def _sample(self, board: Board) -> None:
        try:
            while not self._stop.is_set():
                a = self._now()
                sm, mw, mask = board.telemetry()
                self._polls.append(Poll(a, self._now(), sm, mw, mask))
                self._stop.wait(self._interval)
        except Exception as exc:
            self._fault = type(exc).__name__

    def begin(self) -> None:
        """Take the gross energy endpoint immediately before the local start."""
        commands, clean = self.lane.snapshot()
        if self._state != "new" or commands or not clean:
            raise RuntimeError("expected a new window and clean one-use clock lane")
        self._thread.start()
        try:
            self._pre = self._now()
            self._e0 = self.lane.board.energy_mj()
            self._start = self._now()
            self._state = "live"
        except BaseException:
            self._stop.set()
            self._thread.join(2)
            self._state = "failed"
            raise

    def mark(self, state: str) -> None:
        """Classify the interval just completed. No device synchronization."""
        if self._state != "live" or state not in STATES[:-1]:
            raise ValueError(f"unexpected boundary {self._state}, {state}")
        self._events.append((state, self._now()))

    def post(self, phase: str, mhz: int) -> int:
        """Queue a new target on a live window."""
        if self._state != "live":
            raise RuntimeError("clock change outside window")
        return self.lane.post(phase, mhz)

    def finish(self, last: str = "sync") -> Trace:
        """Seal before joining the background sampler, never waiting on a lock."""
        if self._state != "live" or last not in STATES[:-1]:
            raise ValueError("invalid final boundary")
        end = self._now()
        self._state = "sealed"
        try:
            e1 = self.lane.board.energy_mj()
            post = self._now()
            commands, clean = self.lane.snapshot()
        finally:
            self._stop.set()
            self._thread.join(2)
        if self._thread.is_alive():
            raise TimeoutError("telemetry incomplete")
        self._events.append((last, end))
        return Trace(
            self.index,
            self.lane.arm,
            self.rank,
            self._pre,
            self._e0,
            self._start,
            end,
            e1,
            post,
            tuple(self._events),
            commands,
            tuple(p for p in self._polls if self._start <= p.start_ns and p.end_ns <= end),
            clean,
            self._fault,
        )

    def incomplete(self) -> dict:
        """Capture an interrupted local interval without inventing an endpoint."""
        if self._thread.is_alive():
            raise RuntimeError("stop sampling before taking an incomplete snapshot")
        return dict(
            index=self.index,
            arm=self.lane.arm,
            rank=self.rank,
            stage=self._state,
            events=tuple(self._events),
            polls=tuple(self._polls),
            pre_ns=getattr(self, "_pre", None),
            initial_mj=getattr(self, "_e0", None),
            start_ns=getattr(self, "_start", None),
            fault=self._fault,
        )

    def __enter__(self) -> Window:
        self.begin()
        return self

    def __exit__(self, *_: object) -> None:
        if self._state == "live":
            self._state = "aborted"
            self._stop.set()
            self._thread.join(2)


def partition(row: Trace, wall_ns: int) -> dict[str, int]:
    """Partition host service. Clock service can reclassify a free gap only."""
    endpoints = (
        row.pre_ns,
        row.start_ns,
        row.end_ns,
        row.post_ns,
        wall_ns,
        row.initial_mj,
        row.final_mj,
    )
    if any(type(x) is not int or x < 0 for x in endpoints):
        raise ValueError("expected nonnegative integer meter fields")
    if not (
        row.pre_ns <= row.start_ns < row.end_ns <= row.post_ns
        and row.elapsed <= wall_ns
        and row.events
        and row.events[-1][1] == row.end_ns
    ):
        raise ValueError("missing or reversed endpoint")
    controls = []
    last = row.start_ns
    for c in row.commands:
        if c.status == "written":
            if type(c.start_ns) is not int or type(c.end_ns) is not int or not last <= c.start_ns < c.end_ns:
                raise ValueError("overlapping or malformed clock calls")
            last = c.end_ns
            if c.start_ns < row.end_ns:
                controls.append((c.start_ns, min(row.end_ns, c.end_ns)))
    parts = dict.fromkeys(STATES, 0)
    last = row.start_ns
    for state, end in row.events:
        if state not in STATES[:-1] or type(end) is not int or not last <= end <= row.end_ns:
            raise ValueError("unordered or unknown cut")
        parts[state] += end - last
        if state in ("tail", "handoff"):
            for a, b in controls:
                overlap = max(0, min(end, b) - max(last, a))
                parts[state] -= overlap
                parts["clock"] += overlap
        last = end
    parts["tail"] += wall_ns - row.elapsed
    if min(parts.values()) < 0 or sum(parts.values()) != wall_ns:
        raise ValueError("unbalanced GPU nanoseconds")
    return parts


def flags(row: Trace) -> set[str]:
    """Distinguish requested settings, acknowledged writes and in-phase readback."""
    errors = set()
    if not row.clean_at_cut:
        errors.add("pending_at_cut")
    if row.error or not row.polls or row.mj <= 0:
        errors.add("missing_meter")
    edge = row.start_ns
    for poll in row.polls:
        if (
            not edge <= poll.start_ns <= poll.end_ns <= row.end_ns
            or poll.sm_mhz <= 0
            or poll.power_mw < 0
            or poll.reasons < 0
        ):
            errors.add("invalid_poll")
        edge = poll.end_ns
    current = 0
    edge = row.start_ns
    for i, c in enumerate(row.commands):
        if c.ordinal != i or not edge <= c.submit_ns <= row.end_ns or not c.phase:
            errors.add("command_order")
        edge = c.submit_ns
        if type(c.target) is not int or c.target not in CLOCKS:
            errors.add("unexpected_target")
        if c.target and row.arm in ARMS[:2]:
            errors.add("boost_only")
        if c.status not in ("unchanged", "written", "superseded"):
            errors.add("incomplete_request")
        if c.status == "superseded" and c.target:
            errors.add("lost_target")
        if c.end_ns is None or c.end_ns > row.end_ns or c.end_ns < c.submit_ns:
            errors.add("late_or_missing_ack")
            continue
        if c.status in ("superseded", "unchanged") and c.end_ns - c.submit_ns > WAIT_LIMIT_NS:
            errors.add("skipped_queue_gt5")
        if c.status == "written":
            if c.queue_ns is None or c.queue_ns < 0 or c.target == current:
                errors.add("invalid_write")
            elif c.queue_ns > WAIT_LIMIT_NS:
                errors.add("queue_gt5")
            current = c.target
        elif c.status == "unchanged" and current != c.target:
            errors.add("wrong_delta")
        if c.target and c.status in ("written", "unchanged"):
            until = row.commands[i + 1].submit_ns if i + 1 < len(row.commands) else row.end_ns
            if not any(c.end_ns <= p.start_ns and p.end_ns <= until and p.sm_mhz == c.target for p in row.polls):
                errors.add("missing_phase_readback")
    if current:
        errors.add("unreleased")
    return errors


def summarize(rows: Sequence[Trace], width: int) -> dict:
    """Reduce local durations at the existing all-rank completion point."""
    if width not in (8, 16) or [r.rank for r in rows] != list(range(width)):
        raise ValueError("missing or duplicate rank")
    if len({(r.index, r.arm) for r in rows}) != 1 or rows[0].arm not in ARMS:
        raise ValueError("mixed input or arm")
    wall = max(r.elapsed for r in rows)
    cuts = [partition(r, wall) for r in rows]
    bubble = width * wall - sum(v["active"] for v in cuts)
    errors = sorted(set().union(*(flags(r) for r in rows)))
    commands = [c for r in rows for c in r.commands]
    calls = [c for c in commands if c.status == "written"]
    polls = [p for r in rows for p in r.polls]
    gross = sum(r.mj for r in rows)
    return dict(
        index=rows[0].index,
        arm=rows[0].arm,
        warmup=rows[0].index < 10,
        T_ns=wall,
        E_mj=gross,
        B_gpu_ns=bubble,
        d49_ns=cuts,
        T_iter_ms=wall / 1e6,
        E_iter_j=gross / 1e3,
        P_avg_w=gross * 1e6 / wall,
        B_gpu_s=bubble / 1e9,
        targets_mhz=[[c.target for c in r.commands] for r in rows],
        clock_writes=sum(c.target != 0 for c in calls),
        clock_resets=sum(c.target == 0 for c in calls),
        superseded=sum(c.status == "superseded" for c in commands),
        cw_wait_ms=max(
            (c.queue_ns if c.start_ns is not None else (c.end_ns or c.submit_ns) - c.submit_ns for c in commands),
            default=0,
        )
        / 1e6,
        cw_call_ms=max((c.end_ns - c.start_ns for c in calls), default=0) / 1e6,
        samples=len(polls),
        throttle_0x4=sum(bool(p.reasons & 4) for p in polls),
        peak_mw=max((p.power_mw for p in polls), default=None),
        anomaly_flag=bool(errors),
        anomalies=errors,
    )


Value = TypeVar("Value")


def invoke(
    board: Board,
    owns: Callable[[], bool],
    index: int,
    rank: int,
    arm: str,
    step: Callable[[Window], Value],
    archive: Callable[[dict], None],
) -> tuple[Value, Trace]:
    """Run one real worker step, bound to a previously verified exclusive device.

    The caller supplies the framework's blocking step including its existing
    refresh and completion boundary. It posts the release inside that step.
    The archive callback must enqueue records, including partial failure data,
    into the worker's evidence sink outside timing. Never resume a failed block.
    """
    if not owns():
        raise PermissionError("exclusive ownership is required")
    lane = ClockLane(board, owns, arm)
    window: Window | None = None
    trace: Trace | None = None
    try:
        with lane:
            window = Window(lane, index, rank)
            with window:
                payload = step(window)
                trace = window.finish()
        if not owns():
            raise PermissionError("lost exclusive ownership")
        anomalies = flags(trace)
        if anomalies:
            raise RuntimeError(f"HOLD {sorted(anomalies)}")
    except BaseException as exc:
        commands, clean = lane.snapshot()
        partial = (
            window.incomplete() if trace is None and window is not None and not window._thread.is_alive() else None
        )
        archive(
            dict(
                HOLD=type(exc).__name__,
                commands=commands,
                clean=clean,
                index=index,
                rank=rank,
                arm=arm,
                trace=trace,
                partial=partial,
            )
        )
        raise
    archive(dict(trace=trace))
    return payload, trace
