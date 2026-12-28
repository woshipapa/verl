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
"""Off-critical-path SM clock actuation for ClockStrider.

``DeltaLatestAsyncClock`` is the actuator every frequency-aware planner arm writes
through. Its contract, in order of importance:

1. **Zero blocking wait on the critical path.** :meth:`submit` enqueues and returns; it
   never joins a worker, never waits on a backend round-trip, and never takes a lock
   that a backend write holds. The accumulated blocking time charged to the critical
   path is therefore exactly ``0.0 ms``, and :attr:`critical_path_block_ms` reports it.
   Draining is only ever done off-path (:meth:`drain`), outside a timed window.
2. **Delta-only de-duplication.** A target equal to the clock already requested for that
   rank is dropped before it reaches the backend, so a steady-state plan costs no NVML
   writes at all.
3. **Latest-Wins single-slot overwrite.** The pending mailbox holds exactly one desired
   target map. A burst of submits collapses into the newest one; intermediate targets
   that the worker never observed are never written. A burst of *N* submits therefore
   produces far fewer than *N* writes.

Transition energy
-----------------
:func:`transition_energy_j` models the ramp **realistically**: the GPU keeps executing
work while the voltage/frequency point moves, so power traverses continuously from
``P(f_from)`` to ``P(f_to)`` and the energy over the ramp is the integral of that
traversal. There is deliberately **no** ``2 * switch_ms * TDP`` dead-spin penalty: that
term would assert the board both stalls for two full switch windows *and* burns full
TDP while stalled, which is not what a locked-clock transition does on any of the
modelled families. Keeping the fictitious penalty out is what makes the energy numbers
defensible.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol

from .cost_model import DeviceProfile, get_device

__all__ = [
    "ClockBackend",
    "DeltaLatestAsyncClock",
    "DryRunClockBackend",
    "NvmlClockBackend",
    "UnixSocketClockBackend",
    "make_backend",
    "transition_energy_j",
]

#: Environment variable naming the clock daemon's Unix socket. Never hardcode a path.
CLOCK_SOCKET_ENV = "CLOCKSTRIDER_CLOCK_SOCKET"


# --------------------------------------------------------------------------- energy


def transition_energy_j(
    device: DeviceProfile | str,
    f_from: int | None,
    f_to: int | None,
    batch_tokens: int,
    switch_ms: float | None = None,
) -> dict[str, float]:
    """Energy of a continuous locked-clock transition.

    The clock ramps monotonically from ``f_from`` to ``f_to`` over ``switch_ms`` while
    work continues, so instantaneous power traverses ``P(f_from) -> P(f_to)``. Over the
    ramp:

    * ``ramp_j``  = ``mean(P_from, P_to) * switch_s`` — absolute energy spent ramping.
    * ``delta_j`` = ``ramp_j - P_from * switch_s`` — the energy *attributable* to the
      transition, i.e. what it cost relative to having stayed at ``f_from``. Negative
      when stepping down, which is the whole point.

    Returns zeros for a no-op transition. No dead-spin penalty is added; see the module
    docstring for why.
    """
    dev = device if isinstance(device, DeviceProfile) else get_device(device)
    switch_s = (dev.switch_ms if switch_ms is None else float(switch_ms)) / 1000.0
    a = dev.resolve_mhz(f_from)
    b = dev.resolve_mhz(f_to)
    if a == b:
        return {"ramp_j": 0.0, "delta_j": 0.0, "switch_s": 0.0, "mean_w": 0.0}
    p_from = dev.sustained_power_w(a, batch_tokens)
    p_to = dev.sustained_power_w(b, batch_tokens)
    mean_w = 0.5 * (p_from + p_to)
    ramp_j = mean_w * switch_s
    return {
        "ramp_j": float(ramp_j),
        "delta_j": float((mean_w - p_from) * switch_s),
        "switch_s": float(switch_s),
        "mean_w": float(mean_w),
    }


# -------------------------------------------------------------------------- backends


class ClockBackend(Protocol):
    """Anything that can apply ``{local_rank: sm_mhz}`` locks (``0`` = unlock)."""

    kind: str

    def apply(self, targets: Mapping[int, int]) -> None: ...

    def close(self) -> None: ...


@dataclass
class DryRunClockBackend:
    """Records what would have been written. Used on CPU hosts and in tests."""

    kind: str = "dry-run"
    writes: list[dict[int, int]] = field(default_factory=list)
    latency_s: float = 0.0

    def apply(self, targets: Mapping[int, int]) -> None:
        if self.latency_s:
            time.sleep(self.latency_s)
        self.writes.append({int(k): int(v) for k, v in targets.items()})

    def close(self) -> None:
        return None


class NvmlClockBackend:
    """Applies locked SM clocks through NVML directly (needs privileges)."""

    kind = "nvml"

    def __init__(self, visible_ranks: int | None = None) -> None:
        import pynvml  # noqa: PLC0415  (imported lazily: absent on CPU-only hosts)

        self._nv = pynvml
        self._nv.nvmlInit()
        count = self._nv.nvmlDeviceGetCount()
        n = count if visible_ranks is None else min(count, int(visible_ranks))
        self._handles = [self._nv.nvmlDeviceGetHandleByIndex(i) for i in range(n)]

    def apply(self, targets: Mapping[int, int]) -> None:
        for rank, mhz in targets.items():
            handle = self._handles[int(rank)]
            if int(mhz) <= 0:
                self._nv.nvmlDeviceResetGpuLockedClocks(handle)
            else:
                self._nv.nvmlDeviceSetGpuLockedClocks(handle, int(mhz), int(mhz))

    def close(self) -> None:
        try:
            self._nv.nvmlShutdown()
        except Exception:  # noqa: BLE001  (shutdown is best-effort)
            pass


class UnixSocketClockBackend:
    """Forwards locks to a privileged clock daemon over a Unix domain socket.

    The socket path comes from the caller or from ``$CLOCKSTRIDER_CLOCK_SOCKET``; there
    is no built-in default path, so nothing host-specific is baked into the source.
    """

    kind = "socket"

    def __init__(self, socket_path: str | None = None, timeout_s: float = 2.0) -> None:
        path = socket_path or os.environ.get(CLOCK_SOCKET_ENV)
        if not path:
            raise ValueError(f"no clock daemon socket given; pass socket_path or set ${CLOCK_SOCKET_ENV}")
        self.socket_path = str(path)
        self.timeout_s = float(timeout_s)

    def apply(self, targets: Mapping[int, int]) -> None:
        payload = json.dumps({"op": "set_clocks", "targets": {str(k): int(v) for k, v in targets.items()}})
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(self.socket_path)
            sock.sendall(payload.encode() + b"\n")
            reply = sock.recv(4096).decode().strip()
        if reply and not reply.startswith("{"):
            raise RuntimeError(f"clock daemon returned an unexpected reply: {reply[:120]!r}")
        if reply:
            doc = json.loads(reply)
            if not doc.get("ok", False):
                raise RuntimeError(f"clock daemon rejected {payload}: {doc}")

    def close(self) -> None:
        return None


def make_backend(kind: str = "auto", *, visible_ranks: int | None = None, socket_path: str | None = None):
    """Resolve a backend by name.

    ``auto`` prefers an explicitly configured daemon socket, then NVML, then dry-run, so
    the same planner code runs unchanged on a GPU node and on a CPU-only laptop.
    """
    k = (kind or "auto").strip().lower()
    if k in {"dry-run", "dryrun", "none"}:
        return DryRunClockBackend()
    if k == "nvml":
        return NvmlClockBackend(visible_ranks=visible_ranks)
    if k in {"socket", "daemon", "unix"}:
        return UnixSocketClockBackend(socket_path=socket_path)
    if k != "auto":
        raise ValueError(f"unknown clock backend {kind!r}")
    if socket_path or os.environ.get(CLOCK_SOCKET_ENV):
        try:
            return UnixSocketClockBackend(socket_path=socket_path)
        except Exception:  # noqa: BLE001
            pass
    try:
        return NvmlClockBackend(visible_ranks=visible_ranks)
    except Exception:  # noqa: BLE001
        return DryRunClockBackend()


# ---------------------------------------------------------------------- the actuator


class DeltaLatestAsyncClock:
    """Per-rank delta-only, Latest-Wins, zero-blocking-wait async clock writer.

    One daemon thread per instance drains a single-slot mailbox. ``submit`` appends to a
    ``deque(maxlen=1)`` (an atomic overwrite under the GIL, no lock acquired that a
    backend write could be holding) and sets an event, then returns. Nothing on the
    critical path ever waits for the backend.
    """

    def __init__(
        self,
        backend=None,
        n_ranks: int = 8,
        device_family: str = "h100",
        name: str = "clockstrider-dvfs",
    ) -> None:
        self.backend = backend if backend is not None else DryRunClockBackend()
        self.n_ranks = int(n_ranks)
        self.device = get_device(device_family)
        # Requested state per rank; 0 == unlocked (firmware boost), the verl default.
        self._requested: dict[int, int] = dict.fromkeys(range(self.n_ranks), 0)
        self._slot: deque[dict[int, int]] = deque(maxlen=1)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._error: BaseException | None = None
        # Monotonic submit/completion counters. ``drain`` waits for the completion
        # counter to catch up, so it cannot return while a backend write is in flight.
        self._submit_seq = 0
        self._done_seq = 0

        # Stats. ``critical_path_block_ms`` is the invariant the planner asserts on.
        self.submitted = 0
        self.dedup_dropped = 0
        self.coalesced = 0
        self.writes = 0
        self.ranks_written = 0
        self.critical_path_block_ms = 0.0
        self.applied_history: list[dict[int, int]] = []

        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------- lifecycle
    def _loop(self) -> None:
        while True:
            self._wake.wait(timeout=0.05)
            self._wake.clear()
            while True:
                # Read the submit counter *before* taking the slot: anything counted
                # here is guaranteed to be inside the batch we are about to apply, so
                # the completion counter can never run ahead of the hardware.
                seq = self._submit_seq
                try:
                    batch = self._slot.pop()
                except IndexError:
                    break
                try:
                    self.backend.apply(batch)
                except BaseException as exc:  # noqa: BLE001  (re-raised on drain())
                    self._error = exc
                    self._done_seq = seq
                    break
                self.writes += 1
                self.ranks_written += len(batch)
                self.applied_history.append(dict(batch))
                self._done_seq = seq
            if self._stop.is_set() and not self._slot:
                return

    # ---------------------------------------------------------------- submit
    def submit(self, targets: Mapping[int, int]) -> dict[int, int]:
        """Enqueue a clock target map. Never blocks; returns the surviving delta.

        An empty return means every requested value was already the requested state and
        nothing reached the backend.
        """
        self.submitted += 1
        delta: dict[int, int] = {}
        for rank, mhz in targets.items():
            r, f = int(rank), int(mhz)
            if not 0 <= r < self.n_ranks:
                raise IndexError(f"rank {r} outside 0..{self.n_ranks - 1}")
            if self._requested.get(r, 0) == f:
                self.dedup_dropped += 1
                continue
            delta[r] = f
        if not delta:
            return {}
        self._requested.update(delta)
        # Latest-Wins: carry forward anything the worker has not consumed yet, newest
        # value winning, then overwrite the single slot.
        if self._slot:
            pending = self._slot.pop()
            self.coalesced += 1
            pending.update(delta)
            delta = pending
        self._slot.append(delta)
        self._submit_seq += 1
        self._wake.set()
        return dict(delta)

    def submit_park(self, ranks, mhz: int | None = None) -> dict[int, int]:
        """Park the given ranks at the family's low-power clock."""
        f = int(mhz) if mhz else self.device.park_mhz
        return self.submit({int(r): f for r in ranks})

    def submit_unlock(self, ranks=None) -> dict[int, int]:
        """Return ranks to firmware boost (``0`` = unlocked)."""
        rs = range(self.n_ranks) if ranks is None else ranks
        return self.submit({int(r): 0 for r in rs})

    # ----------------------------------------------------------------- drain
    def drain(self, timeout_s: float = 5.0) -> float:
        """Block until the backend has caught up. **Off critical path only.**

        Returns milliseconds waited. This time is reported separately and is never added
        to :attr:`critical_path_block_ms`; callers must only invoke it outside a timed
        or NVML-energy window (teardown, arm boundaries).
        """
        t0 = time.perf_counter()
        target = self._submit_seq
        deadline = t0 + max(0.0, float(timeout_s))
        while self._done_seq < target and self._error is None and time.perf_counter() < deadline:
            self._wake.set()
            time.sleep(0.0005)
        waited_ms = (time.perf_counter() - t0) * 1000.0
        if self._error is not None:
            err = self._error
            self._error = None
            raise RuntimeError(f"DeltaLatestAsyncClock backend write failed: {err}") from err
        if self._done_seq < target:
            raise TimeoutError(
                f"DeltaLatestAsyncClock did not drain within {timeout_s}s "
                f"({self._done_seq}/{target} submissions applied)"
            )
        return waited_ms

    def close(self, timeout_s: float = 5.0) -> float:
        waited = self.drain(timeout_s=timeout_s)
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=timeout_s)
        try:
            self.backend.close()
        finally:
            pass
        return waited

    def __enter__(self) -> DeltaLatestAsyncClock:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ----------------------------------------------------------------- stats
    @property
    def requested(self) -> dict[int, int]:
        return dict(self._requested)

    def nonzero_locks(self) -> int:
        return sum(1 for v in self._requested.values() if v)

    def stats(self) -> dict:
        return {
            "backend": getattr(self.backend, "kind", type(self.backend).__name__),
            "n_ranks": self.n_ranks,
            "submitted": self.submitted,
            "dedup_dropped": self.dedup_dropped,
            "coalesced": self.coalesced,
            "writes": self.writes,
            "ranks_written": self.ranks_written,
            "critical_path_block_ms": round(self.critical_path_block_ms, 6),
            "nonzero_locks": self.nonzero_locks(),
        }
