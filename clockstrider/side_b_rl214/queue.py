"""Per-rank latest-wins requests, one serialized signed update channel.

There are no device operations here. Supply the update callback of an already
verified eight-device delta scope. Actual commands are recovered independently
from the completed scope journal, not inferred from the queue.
"""

from __future__ import annotations

import threading
from time import monotonic, monotonic_ns
from math import isfinite
from .pins import check


RANKS = tuple(range(8))
BOOST = (0,) * 8


class DeltaQueue:
    def __init__(self, update, rungs, timeout=120.0):
        check(
            callable(update) and isfinite(timeout) and 0 < timeout <= 120,
            "bounded channel",
        )
        self.rungs = frozenset(rungs)
        check(
            self.rungs and all(type(f) is int and f > 0 for f in self.rungs),
            "approved frequencies",
        )
        self._write = update
        self._timeout = timeout
        self._cv = threading.Condition()
        self._done = False
        self._closing = False
        self._error = None
        self._active = None
        self._desired = list(BOOST)
        self._ack = BOOST
        self._pending = {}
        self.history = []
        self.transitions = []
        self.joins = []
        self._thread = threading.Thread(
            target=self._consume, name="clockstrider-delta", daemon=True
        )
        self._thread.start()

    def _healthy(self):
        if self._error is not None:
            raise RuntimeError(
                "signed update failed, defer to independent recovery"
            ) from self._error

    def submit(self, phase, changes, *, critical=()):
        """Nonblocking enqueue. A protected rank has a mandatory Boost target."""
        check(isinstance(phase, str) and phase, "phase identity")
        check(type(changes) is dict, "explicit rank targets")
        crit = tuple(critical)
        check(all(type(i) is int and i in RANKS for i in (*crit, *changes)), "rank")
        check(
            all(
                type(f) is int and (f == 0 or f in self.rungs) for f in changes.values()
            ),
            "frequency",
        )
        check(all(not changes.get(i, 0) for i in crit), "critical protection")
        with self._cv:
            self._healthy()
            check(not self._closing, "queue closing")
            return self._stage(phase, {**changes, **dict.fromkeys(crit, 0)})

    def _stage(self, phase, changes):
        now = monotonic_ns()
        queued = []
        for i, v in sorted(changes.items()):
            if v == self._desired[i]:
                continue
            stale = self._pending.pop(i, None)
            if stale is not None:
                stale.update(status="superseded", end_ns=now)
            row = dict(
                id=len(self.history),
                phase=phase,
                rank=i,
                mhz=v,
                queued_ns=now,
                status="pending",
            )
            self.history.append(row)
            self._desired[i] = v
            # Already scheduled firmware commands cannot be retracted. A new
            # request equal to the in-flight target cancels only its successor.
            expected = self._ack if self._active is None else self._active
            if expected[i] == v:
                row.update(status="coalesced", end_ns=now)
            else:
                self._pending[i] = row
                queued.append(row["id"])
        self._cv.notify_all()
        return tuple(queued)

    def _consume(self):
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._pending or self._done)
                    if self._done and not self._pending:
                        return
                    items = tuple(self._pending[i] for i in sorted(self._pending))
                    self._pending.clear()
                    target = tuple(self._desired)
                    delta = tuple(i for i in RANKS if target[i] != self._ack[i])
                    check(
                        tuple(r["rank"] for r in items) == delta and delta,
                        "per-rank delta",
                    )
                    self._active = target
                    seq = len(self.transitions)
                    for r in items:
                        r.update(status="in_flight", seq=seq)
                    tx = dict(
                        seq=seq,
                        previous=self._ack,
                        target=target,
                        ranks=delta,
                        ids=tuple(r["id"] for r in items),
                        begin_ns=monotonic_ns(),
                    )
                    self.transitions.append(tx)
                self._write(dict(enumerate(target)))
                with self._cv:
                    tx.update(ack_ns=monotonic_ns())
                    for r in items:
                        r.update(status="ack", end_ns=tx["ack_ns"])
                    self._ack = target
                    self._active = None
                    self._cv.notify_all()
        except BaseException as err:
            with self._cv:
                self._error = err
                for r in self.history:
                    if r["status"] in ("pending", "in_flight"):
                        r.update(status="unverified", end_ns=monotonic_ns())
                self._cv.notify_all()

    def ready(self, critical, phase):
        """Only before re-use. No GPU operation or feedback-time wait."""
        critical = tuple(critical)
        check(all(type(i) is int and i in RANKS for i in critical), "critical rank")
        with self._cv:
            self._healthy()

            def restored():
                return not any(
                    self._ack[i]
                    or self._desired[i]
                    or (self._active and self._active[i])
                    for i in critical
                )

            start = monotonic_ns()
            waited = not restored()
            deadline = monotonic() + self._timeout
            while not restored():
                self._healthy()
                check(
                    all(self._desired[i] == 0 for i in critical),
                    "restore was not requested",
                )
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("Boost acknowledgement")
                self._cv.wait(remaining)
            self._healthy()
            stop = monotonic_ns()
            row = dict(
                phase=phase,
                ranks=critical,
                start_ns=start,
                end_ns=stop,
                cw_wait_ms=(stop - start) / 1e6 if waited else 0.0,
            )
            self.joins.append(row)
            return row

    def finish(self):
        with self._cv:
            check(not self._closing, "closed queue")
            self._closing = True
            if self._error is None:
                self._stage("end", dict.fromkeys(RANKS, 0))
        try:
            self.ready(RANKS, "end")
        finally:
            with self._cv:
                self._done = True
                self._cv.notify_all()
            self._thread.join(self._timeout)
            check(not self._thread.is_alive(), "service failed to drain")
        self._healthy()
        check(
            self._ack == BOOST and self._active is None and not self._pending,
            "release incomplete",
        )
        return dict(
            history=self.history, transitions=self.transitions, joins=self.joins
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.finish()


def _live_scope(s):
    """Check an already-released hardware journal without importing its owner."""
    check(
        s["validation"] == "nvml-live-v1" and s["indices"] == list(RANKS),
        "wrong live scope",
    )
    re = s["recovery"]
    check(
        re["ok"] is True
        and re["mapping_ok"] is True
        and re["checks"] == []
        and re["reset_rc"] == [0] * 8
        and re["readback"] == [[2032, 3996, "P0", 0, 0, 1100]] * 8,
        "incomplete independent release",
    )

    def guard(g, r, i, first, last):
        check(
            [g[k] for k in ("ordinal", "index", "abi", "cards", "limit_mw")]
            == [r, i, 3, 8, 1100000],
            "guard identity",
        )
        x, y, z = g["counts"]
        check(
            all(type(v) is int and v >= 0 for v in (x, y, z))
            and max(x, y) <= z <= x + y,
            "holder counts",
        )
        times = g["ns"]
        check(
            len(times) == 5
            and times == sorted(times)
            and all(type(t) is int and first <= t <= last for t in times),
            "live timing",
        )
        return times[-1]

    previous = 0
    for i, r in enumerate(s["requests"]):
        check(previous <= r["begin_ns"] <= r["end_ns"], "lease request order")
        t = guard(r["screen"], i, -1, r["begin_ns"], r["end_ns"])
        for op, g in zip(
            s["commands"][r["first"] : r["stop"]], r["guards"], strict=True
        ):
            guard(g, i, op[0], t, op[2])
            t = op[3]
        previous = r["end_ns"]


def reconcile(receipt, journal):
    """Audit a single queue per scope. Independent lease validation is still mandatory."""
    check(
        journal["protocol"] == "sm-delta-v1" and journal.get("failed", False) is False,
        "failed scope",
    )
    if "recovery" in journal:
        _live_scope(journal)
    else:
        check("failed" in journal, "missing status")
    req = journal["requests"]
    ops = journal["commands"]
    codes = journal["codes"]
    check(
        len(codes) == len(ops) and all(type(x) is int and x == 0 for x in codes),
        "hardware failure",
    )
    check(
        len(req) == 1 + len(receipt["transitions"])
        and tuple(req[0]["targets"]) == BOOST
        and req[0]["delta"] is True
        and req[0]["first"] == req[0]["stop"] == 0,
        "scope must start at Boost",
    )
    last = BOOST
    cursor = 0
    writes = []
    ids = []
    for j, (tx, r) in enumerate(zip(receipt["transitions"], req[1:], strict=True)):
        check(
            r["delta"] is True and tx["seq"] == j and tuple(tx["previous"]) == last,
            "vector provenance",
        )
        target = tuple(r["targets"])
        check(
            len(target) == 8 and tuple(tx["target"]) == target and target != last,
            "unexpected vector",
        )
        check(tx["begin_ns"] <= r["begin_ns"] <= r["end_ns"] <= tx["ack_ns"], "window")
        changed = [i for i in RANKS if target[i] != last[i]]
        check(changed == list(tx["ranks"]) and r["first"] == cursor, "delta ranks")
        end = r["begin_ns"]
        for i, idx in zip(changed, tx["ids"], strict=True):
            op = ops[cursor]
            row = receipt["history"][idx]
            check(
                row["id"] == idx
                and row["seq"] == j
                and row["status"] == "ack"
                and row["end_ns"] == tx["ack_ns"]
                and row["queued_ns"] <= tx["begin_ns"],
                "ack linkage",
            )
            check(
                (i, target[i]) == (row["rank"], row["mhz"]) == tuple(op[:2]),
                "hardware identity",
            )
            check(end <= op[2] <= op[3] <= r["end_ns"], "command order")
            end = op[3]
            ids.append(idx)
            writes.append(
                dict(
                    phase=row["phase"],
                    rank=i,
                    mhz=target[i],
                    begin_ns=op[2],
                    end_ns=op[3],
                    queued_ns=row["queued_ns"],
                    ack_ns=tx["ack_ns"],
                )
            )
            cursor += 1
        check(cursor == r["stop"], "missing command")
        last = target
    check(last == BOOST and cursor == len(ops), "unaccounted command")
    check(
        all(
            row["status"] in ("ack", "superseded", "coalesced")
            for row in receipt["history"]
        ),
        "open request",
    )
    check(
        sorted(ids)
        == [i for i, r in enumerate(receipt["history"]) if r["status"] == "ack"],
        "request replay",
    )
    return dict(
        clock_writes=len(writes),
        lock_writes=sum(x["mhz"] > 0 for x in writes),
        reset_writes=sum(x["mhz"] == 0 for x in writes),
        writes=writes,
    )
