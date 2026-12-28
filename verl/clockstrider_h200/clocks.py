"""One asynchronous writer per physical GPU with a complete request journal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Condition, Thread
from time import monotonic_ns
from typing import Protocol

CLOCKS = (0, 1650, 1500, 1350)
WAIT_LIMIT_NS = 5_000_000
ARMS = ("Native", "L1", "L2-only", "L2-open", "L2-full")


class Board(Protocol):
    """Single-device hardware operations. Zero releases a previous lock."""

    def apply(self, target_mhz: int) -> None: ...
    def energy_mj(self) -> int: ...
    def telemetry(self) -> tuple[int, int, int]: ...


@dataclass
class Command:
    """Times use the owner's monotonic clock. Queued changes can be superseded."""

    ordinal: int
    phase: str
    target: int
    submit_ns: int
    start_ns: int | None = None
    end_ns: int | None = None
    status: str = "queued"

    @property
    def queue_ns(self) -> int | None:
        """Return CPU queue latency only for an attempted device operation."""
        if self.start_ns is None:
            return None
        return self.start_ns - self.submit_ns


class ClockLane:
    """Post clocks without waiting for the driver, then audit at existing cuts.

    The caller checks initial unlocked state and holds exclusive ownership.
    The ownership check runs in the writer, including on release. A fault
    invalidates the entire window. Only an explicit release may follow it.
    """

    def __init__(
        self,
        board: Board,
        owns: Callable[[], bool],
        arm: str,
        now: Callable[[], int] = monotonic_ns,
    ) -> None:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        self.board = board
        self.arm = arm
        self._owns = owns
        self._now = now
        self._cond = Condition()
        self._history: list[Command] = []
        self._pending: Command | None = None
        self._active = False
        self._state: int | None = 0
        self._fault: Exception | None = None
        self._shutdown = False
        self._worker = Thread(target=self._loop, name="clock-writer", daemon=True)
        self._worker.start()

    def post(self, phase: str, mhz: int) -> int:
        """Replace only the unstarted request. Return its journal position."""
        if not phase or type(mhz) is not int or mhz not in CLOCKS:
            raise ValueError(f"invalid phase or target {phase!r}, {mhz!r}")
        if mhz and self.arm in ("Native", "L1"):
            raise ValueError(f"clock request forbidden on {self.arm}")
        with self._cond:
            if self._shutdown:
                raise RuntimeError("writer is closed")
            if self._fault and mhz:
                raise RuntimeError("clock service failed") from self._fault
            return self._offer(phase, mhz)

    def _offer(self, phase: str, mhz: int) -> int:
        cmd = Command(len(self._history), phase, mhz, self._now())
        self._history.append(cmd)
        if self._pending is not None:
            self._pending.status = "superseded"
            self._pending.end_ns = cmd.submit_ns
        self._pending = cmd
        self._cond.notify()
        return cmd.ordinal

    def _loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._pending is not None or self._shutdown)
                cmd = self._pending
                if cmd is None:
                    return
                self._pending = None
                if self._fault and cmd.target:
                    cmd.status, cmd.end_ns = "rejected", self._now()
                    continue
                if cmd.target == self._state:
                    cmd.status, cmd.end_ns = "unchanged", self._now()
                    continue
                self._active = True
                cmd.status = "checking"
            attempted = False
            try:
                if not self._owns():
                    raise PermissionError("device ownership lost")
                with self._cond:
                    if self._pending is not None:
                        cmd.status, cmd.end_ns = "superseded", self._now()
                        self._active = False
                        continue
                    cmd.status, cmd.start_ns = "submitted", self._now()
                attempted = True
                self.board.apply(cmd.target)
            except Exception as exc:
                with self._cond:
                    self._fault = exc
                    if attempted:
                        self._state = None
                    cmd.status, cmd.end_ns = "error", self._now()
                    self._active = False
            else:
                end_ns = self._now()
                with self._cond:
                    cmd.status, cmd.end_ns = "written", end_ns
                    self._state = cmd.target
                    self._active = False

    def snapshot(self) -> tuple[tuple[Command, ...], bool]:
        """Copy journal and unlocked status atomically, without waiting on NVML."""
        with self._cond:
            clean = self._pending is None and not self._active and self._state == 0 and self._fault is None
            return tuple(map(replace, self._history)), clean

    def close(self, timeout_s: float = 10.0) -> None:
        """Join outside timing. Preserve the fault even after a successful reset."""
        with self._cond:
            if not self._shutdown:
                if self._state != 0 or self._active or self._pending is not None:
                    self._offer("cleanup", 0)
                self._shutdown = True
                self._cond.notify()
        self._worker.join(timeout_s)
        if self._worker.is_alive():
            raise TimeoutError("unconfirmed SM reset")
        if self._fault or self._state != 0:
            raise RuntimeError("clock failure, check device state") from self._fault

    def __enter__(self) -> ClockLane:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
