"""Synthetic records, deliberately unverified by hardware. No published metrics."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from unittest import TestCase
from .framework import (
    Selection,
    Physical,
    ARMS,
    BASE,
    L1,
    ONLY,
    FULL,
    visit,
    order,
)
from .test_policy import HELD, CH, R, jobs, anchor, quote
from .queue import BOOST, RANKS
from .pins import PINS, digest
from .audit import audit
from .feedback import Feedback, Observed
from .metering import window, BUSY, IDLE


def meter(start, index, arm):
    ns = 3_000_000_000
    stop = start + ns
    j = 900.0 if index >= 10 else 1300.0
    p = dict(
        active_s=3.0,
        valid=True,
        endpoints_ok=True,
        per_card_j=[j] * 8,
        total_j=8 * j,
        cards=[dict(gpu=i, samples=5, covered=True) for i in RANKS],
    )
    g = dict(
        gross_includes_closing_quiet=True,
        open_overhang_ns=21,
        close_overhang_ns=24,
        energy_envelope_ns=ns + 45,
    )
    state = {k: 0 for k in BUSY + IDLE}
    state.update(decode_prefill=2_100_000_000, tail_idle=900_000_000)
    activity = [[i, index, arm] for i in RANKS]
    d = dict(
        activity_ns_sha256=digest(activity),
        valid=True,
        G_ns=ns * 8,
        A_ns=2_100_000_000 * 8,
        B_ns=900_000_000 * 8,
        by_state={k: v * 8 for k, v in state.items()},
        bubble_frac=0.3,
        by_rank=[
            dict(
                gpu=i,
                by_state=state.copy(),
                host_segments=4,
                concurrent_duplicate_ns=0,
                device_active_ns=2_100_000_000,
                bubble_ns=900_000_000,
            )
            for i in RANKS
        ],
    )
    return dict(
        measure=dict(start_ns=start, end_ns=stop),
        metered_ns=[start, stop],
        step_ms=3000.0,
        energy_j=8 * j,
        energy=dict(guard=g, profile=p, valid=True),
        device_activity=dict(validated=d, activity=activity),
        device_trace_valid=True,
    )


def dataset():
    x = []
    j = dict(
        protocol="sm-delta-v1",
        failed=False,
        codes=[],
        commands=[],
        requests=[
            dict(first=0, stop=0, targets=list(BOOST), delta=True, begin_ns=1, end_ns=2)
        ],
    )
    q = dict(transitions=[], history=[], joins=[])

    def request(key, old, new, t):
        seq = len(q["transitions"])
        first = len(j["commands"])
        i = 1
        q["history"].append(
            dict(
                id=first,
                seq=seq,
                status="ack",
                phase=key,
                rank=i,
                mhz=new[i],
                queued_ns=t,
                end_ns=t + 10,
            )
        )
        q["transitions"].append(
            dict(
                seq=seq,
                previous=old,
                target=new,
                ranks=[i],
                ids=[first],
                begin_ns=t + 1,
                ack_ns=t + 10,
            )
        )
        j["commands"].append([i, new[i], t + 3, t + 5])
        j["codes"].append(0)
        j["requests"].append(
            dict(
                first=first,
                stop=first + 1,
                targets=list(new),
                delta=True,
                begin_ns=t + 2,
                end_ns=t + 9,
            )
        )

    fit = Physical(tuple(v.model for v in jobs()), (240.0,) * 8, CH, R)
    controls = Feedback(R, CH, fit.idle_w)
    valid = [
        [anchor(i, k, w, f) for k, w in zip(HELD, (300, 1170)) for f in (0, 1500)]
        for i in RANKS
    ]
    a = quote()
    original = tuple((2 * i, 2 * i + 1) for i in RANKS)
    for i in range(60):
        if i == 10:
            controls.begin_measured()
        for arm in order(i):
            t = 4_000_000_000 * (1 + len(x))
            d = meter(t, i, arm)
            layout = original if arm in (BASE, ONLY) else original[::-1]
            native = dict(
                commit=PINS["verl"]["commit"],
                framework="verl",
                schedule_sha256=digest(layout),
            )
            h = digest(layout)
            key = visit(i, arm, h)
            static = targets = BOOST if arm in (BASE, L1) else a.targets
            events = []
            observed = {}
            if arm == FULL:
                targets = controls.before(i, h, a).applied_request
                o = Observed(
                    a.boost.ms,
                    a.boost.ms,
                    850.0,
                    0,
                    790.0,
                    a.nominal_j - 5,
                    True,
                    False,
                )
                observed = {1: asdict(o)}
                events = controls.after({1: o})
            choice = Selection(
                i,
                arm,
                layout,
                original,
                None if arm == BASE else a,
                static,
                targets,
                h,
                native,
                (),
                0 if arm == BASE else 16,
            )
            pulses = []
            if targets != BOOST:
                request(key, BOOST, targets, t + 100)
                request(key + "/exit", targets, BOOST, t + 1_000_000_000)
                pulses = [
                    [1, t + dt, t + dt + 2, targets[1]]
                    for dt in (300_000_000, 400_000_000)
                ]
            q["joins"].append(
                dict(
                    phase=key,
                    ranks=RANKS,
                    start_ns=t + 2_000_000_000,
                    end_ns=t + 2_000_000_010,
                    cw_wait_ms=0.0,
                )
            )
            ids = {
                f: digest([i, f])
                for f in (
                    "input",
                    "checkpoint",
                    "behavior_logp",
                    "response_tokens",
                    "advantages",
                    "train_order",
                    "gradient",
                    "updated_weights",
                    "next_policy",
                    "offload_mode",
                )
            }
            work = dict(
                requests=16,
                updates=1,
                installed=8,
                extra_attempts=0,
                extra_forward_tokens=0,
                flops=2000,
                generated_tokens=122,
                actor_tokens=522,
                query_tokens=506,
                layers=36,
                actor_dp=4,
                actor_order_matches=True,
            )
            d.update(
                identities=ids,
                allocation="fixed",
                migration_log=[],
                work=work,
                selection=choice,
                selection_id=digest(asdict(choice)),
                events=events,
                observed=observed,
                measured=i >= 10,
                pulses=pulses,
            )
            x.append(d)
    q["joins"].append(dict(phase="end", ranks=RANKS, cw_wait_ms=0.0))
    return [x, fit, valid, q, j]


class BlockTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block = dataset()

    def test_schedule(self):
        for lo, stop in ((0, 10), (10, 60)):
            rows = [order(i) for i in range(lo, stop)]
            quota = (stop - lo) // 5
            for position in zip(*rows, strict=True):
                self.assertEqual(Counter(position), Counter({a: quota for a in ARMS}))
            self.assertEqual(
                Counter((x, y) for r in rows for x, y in zip(r, r[1:])),
                Counter({(x, y): quota for x in ARMS for y in ARMS if x != y}),
            )

    def test_controller(self):
        r = audit("verl", *self.block)
        self.assertEqual(r["measured_visits"], 250)
        self.assertEqual(r["excluded_visits"], 50)
        self.assertEqual(r["excluded_commands"], 60)
        self.assertFalse(r["eligible"])
        self.assertIn("no released live scope", r["hold"])
        a = r["arms"]
        for arm in ARMS:
            self.assertEqual(a[arm]["E_j"], 360000.0)
            self.assertEqual(a[arm]["T_s"], 150.0)
            self.assertEqual(a[arm]["B_gpu_s"], 360.0)
            self.assertEqual(a[arm]["clock_writes"], 0 if arm in (BASE, L1) else 100)
            self.assertEqual(
                a[arm]["replanned_of_50"], 0 if arm in (BASE, ONLY) else 50
            )
            self.assertEqual(a[arm]["feedback_evals"], 50 if arm == FULL else 0)
        self.assertEqual(a[FULL]["step_downs"], 16)
        self.assertEqual(a[FULL]["holds"], 34)
        self.assertEqual(a[FULL]["rewrites"], 16)

    def test_block_attacks(self):
        def change(rows, name):
            row = next(
                r
                for r in rows
                if r["selection"].arm == FULL and r["selection"].index == 10
            )
            if name == "drop":
                rows.pop()
            if name == "shuffle":
                rows[50], rows[51] = rows[51], rows[50]
            if name == "warm":
                row["measured"] = False
            if name == "work":
                row["work"]["flops"] += 1
            if name == "offload":
                row["identities"]["offload_mode"] = digest("unbalanced")
            if name == "response":
                row["identities"]["response_tokens"] = digest("new generation")
            if name == "missing step":
                row["events"].clear()
            if name == "future":
                row["events"][0]["index"] = 11
            if name == "wait":
                row["observed"][1]["wait_ms"] = 50
            if name == "target":
                row["selection"] = replace(row["selection"], static=BOOST)
            if name == "clock":
                row["pulses"][0][1] = row["measure"]["start_ns"]
            if name == "dispatch":
                row["selection"].route_proof["schedule_sha256"] = digest("another")

        for mode in (
            "drop",
            "shuffle",
            "warm",
            "work",
            "offload",
            "response",
            "missing step",
            "future",
            "wait",
            "target",
            "clock",
            "dispatch",
        ):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                data = deepcopy(self.block)
                change(data[0], mode)
                audit("verl", *data)

    def test_no_proof(self):
        data = deepcopy(self.block)
        x = next(r for r in data[0] if r["measured"] and r["selection"].arm == FULL)
        x["pulses"][0][-1] = 2032
        del x["device_activity"]
        del x["device_trace_valid"]
        r = audit("verl", *data)
        a = r["arms"][FULL]
        self.assertEqual(a["confirmed_locks"], 49)
        self.assertIn("unconfirmed effective frequency", r["hold"])
        self.assertIn("unobserved D49", r["hold"])
        self.assertIsNone(a["vs_base"]["B_gpu_s"])

    def test_energy_union(self):
        for mode in (
            "partition",
            "energy",
            "guard",
            "interval",
            "id",
            "missing",
            "invalid",
        ):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                d = meter(10, 2, BASE)
                if mode == "partition":
                    d["device_activity"]["validated"]["by_rank"][1]["by_state"][
                        "tail_idle"
                    ] -= 1
                if mode == "energy":
                    d["energy"]["profile"]["per_card_j"][0] = 2100
                if mode == "guard":
                    d["energy"]["guard"]["close_overhang_ns"] = 10
                if mode == "interval":
                    d["measure"]["end_ns"] += 1
                if mode == "id":
                    d["device_activity"]["activity"][3][0] = 1
                if mode == "missing":
                    d["energy"]["profile"]["cards"].pop()
                if mode == "invalid":
                    d["device_trace_valid"] = False
                window(d)
