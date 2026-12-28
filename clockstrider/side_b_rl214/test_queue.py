"""CPU simulation only. Inject real concurrency without calling a device."""

import unittest
from threading import Event, Thread
from time import monotonic_ns
from copy import deepcopy
from random import Random
from .queue import DeltaQueue, RANKS, BOOST, reconcile


class Trace:
    def __init__(self, hold=False):
        self.started = Event()
        self.release = Event()
        self.received = BOOST
        self.d = dict(
            protocol="sm-delta-v1", failed=False, codes=[], requests=[], commands=[]
        )
        if not hold:
            self.release.set()
        self(dict(enumerate(BOOST)))

    def __call__(self, m):
        q = self.d["commands"]
        tx = dict(
            targets=list(m.values()), first=len(q), begin_ns=monotonic_ns(), delta=True
        )
        if self.d["requests"]:
            self.started.set()
            if not self.release.wait(2):
                raise TimeoutError("unreleased simulated actuator")
        for i, v in m.items():
            if self.received[i] != v:
                q.append([i, v, monotonic_ns(), monotonic_ns()])
                self.d["codes"].append(0)
        self.received = tuple(m.values())
        self.d["requests"].append(dict(tx, end_ns=monotonic_ns(), stop=len(q)))


class QueueTests(unittest.TestCase):
    def test_boost(self):
        hw = Trace()
        q = DeltaQueue(hw, [1350, 1500])
        for _ in range(50):
            self.assertFalse(q.submit("train", {}, critical=RANKS))
        self.assertEqual(reconcile(q.finish(), hw.d)["clock_writes"], 0)
        self.assertEqual(len(hw.d["requests"]), 1)
        with self.assertRaises(ValueError):
            q.submit("decode", {0: 1350})

    def test_supersession(self):
        hw = Trace(hold=True)
        q = DeltaQueue(hw, [1350, 1500])
        q.submit("decode", {4: 1350})
        self.assertTrue(hw.started.wait(1))
        q.submit("update", {4: 1500, 5: 1350, 7: 1350})
        q.submit("split", {4: 1350, 5: 1500, 7: 0})
        self.assertFalse(q.submit("split", {4: 1350, 5: 1500}))
        self.assertEqual(q.ready([0, 1, 2, 3], "other")["cw_wait_ms"], 0)
        hw.release.set()
        with q._cv:
            self.assertTrue(q._cv.wait_for(lambda: q._ack[5] == 1500, 2))
        r = q.finish()
        stats = reconcile(r, hw.d)
        self.assertEqual([e["status"] for e in r["history"]].count("superseded"), 3)
        self.assertEqual([e["status"] for e in r["history"]].count("coalesced"), 2)
        self.assertEqual(
            [(r["rank"], r["mhz"]) for r in stats["writes"]],
            [(4, 1350), (5, 1500), (4, 0), (5, 0)],
        )
        self.assertEqual(hw.received, BOOST)
        for bad in (
            "target",
            "code",
            "time",
            "missing",
            "failed",
            "duplicate",
            "reorder",
            "receipt",
        ):
            copy = deepcopy(hw.d)
            z = deepcopy(r)
            if bad == "target":
                copy["commands"][0][1] = 1500
            if bad == "code":
                copy["codes"][1] = 1
            if bad == "time":
                copy["commands"][0][2] = -1
            if bad == "missing":
                copy["commands"].pop()
            if bad == "failed":
                copy["failed"] = True
            if bad == "duplicate":
                copy["requests"].append(copy["requests"][-1])
            if bad == "reorder":
                copy["commands"][-2:] = copy["commands"][-2:][::-1]
            if bad == "receipt":
                z["history"][0]["status"] = "coalesced"
            with self.assertRaises(ValueError, msg=bad):
                reconcile(z, copy)

    def test_restore_barrier(self):
        hw = Trace(True)
        q = DeltaQueue(hw, [1500], timeout=0.02)
        q.submit("decode", {4: 1500})
        self.assertTrue(hw.started.wait(1))
        with self.assertRaises(ValueError):
            q.ready([4], "early")
        q.submit("restore", {}, critical=[4])
        with self.assertRaises(TimeoutError):
            q.ready([4], "wait")
        hw.release.set()
        self.assertEqual(reconcile(q.finish(), hw.d)["clock_writes"], 2)

    def test_untrusted_callback(self):
        def fail(_):
            raise OSError("device guard")

        q = DeltaQueue(fail, [1500])
        q.submit("stage", {1: 1500})
        with q._cv:
            self.assertTrue(q._cv.wait_for(lambda: q._error is not None, 1))
        with self.assertRaises(RuntimeError):
            q.finish()
        self.assertFalse(q._thread.is_alive())

    def test_invalid_target(self):
        hw = Trace()
        with DeltaQueue(hw, [1500]) as q:
            for change in ({-1: 0}, {8: 1500}, {2: True}, {True: 1500}, {5: 1540}):
                with self.assertRaises(ValueError):
                    q.submit("phase", change)
            with self.assertRaises(ValueError):
                q.submit("critical", {7: 1500}, critical=(7,))
        self.assertEqual(hw.d["commands"], [])

    def test_independent_producers(self):
        hw = Trace()
        q = DeltaQueue(hw, [1500, 1350])

        def sender(i):
            random = Random(421 + i)
            for k in range(1000):
                q.submit(str(k), {i: random.choice((0, 1350, 1500))})
            q.submit("tail", {i: 0})

        started = [Thread(target=sender, args=(i,)) for i in RANKS]
        for t in started:
            t.start()
        for t in started:
            t.join()
        r = q.finish()
        self.assertGreater(len(r["history"]), 4500)
        reconcile(r, hw.d)
        self.assertEqual(hw.received, BOOST)


if __name__ == "__main__":
    unittest.main()
