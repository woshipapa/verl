"""Analytic CPU-only regression cases. All values are invented test fixtures."""

from dataclasses import replace
from unittest import TestCase
from .physics import train, Anchor, Coordinate
from .policy import plan, Job, Route, Switch, choose
from .feedback import Feedback, Observed
from .queue import BOOST

R = (1350, 1500, 1650, 1800)
CH = {i: Switch(15 + i, 16 + i, 0.3 * i) for i in range(1, 9)}
TRAIN = ("a", "b", "c", "d")
HELD = ("e", "f")


def anchor(rank, k, w, f=0, beta=0.85, dyn=0.42):
    scale = f / 2000 if f else 1
    t = (20 + 0.9 * w) * (1 + beta * (1 / scale - 1))
    j = t * 0.8 * (1 - dyn * (1 - scale**2))
    return Anchor("decode", rank, k, w, f, f or 2000, t, j)


def points(i):
    return [
        anchor(i, k, w, f)
        for k, w in zip(TRAIN, (220, 500, 900, 1400))
        for f in ((0, 1350) if k in "bd" else (0,))
    ]


def jobs(work=(1400, 740, 1400, 1400, 1400, 1400, 1400, 1400)):
    return tuple(
        Job(train(points(i), TRAIN, HELD), w, 240.0) for i, w in enumerate(work)
    )


def quote():
    return plan(jobs(), R, CH)


class ModelTests(TestCase):
    def test_matched(self):
        model = train(points(1), TRAIN, HELD)
        self.assertLess(model.u_time, 1e-12)
        self.assertAlmostEqual(model.curve.sensitivity, 0.85)
        self.assertAlmostEqual(model.curve.dynamic, 0.42)
        metrics = model.validate_holdout(
            [anchor(1, k, w, f) for k, w in zip(HELD, (340, 1250)) for f in (0, 1650)]
        )
        self.assertLess(metrics["cs"]["time_pct"], 1e-8)
        self.assertLess(metrics["cs"]["energy_pct"], 1e-8)
        self.assertGreater(metrics["boost_only_proxy"]["time_pct"], 1)
        self.assertEqual(Coordinate(500, 400).work(1e3, 2e3), 500)

    def test_contamination(self):
        p = points(0)
        for invalid in (
            p[:2],
            p + [p[0]],
            p + [anchor(0, "e", 555)],
            p[:-1] + [anchor(1, "d", 1400, 1350)],
            p[:-1] + [replace(p[-1], effective_mhz=2032)],
        ):
            with self.assertRaises(ValueError):
                train(invalid, TRAIN, HELD)
        with self.assertRaises(ValueError):
            train(p, TRAIN, ("d",))
        with self.assertRaises(ValueError):
            train(p, TRAIN, HELD).validate_holdout(
                [anchor(0, "e", 220), anchor(0, "f", 830, 1650)]
            )
        with self.assertRaises(ValueError):
            train(
                [anchor(0, a.bucket, a.work_ms, a.target, 0.0, 0.0) for a in p],
                TRAIN,
                HELD,
            )

    def test_trapezoids(self):
        # The earlier weak-savings example must now abstain when both
        # transition integrals displace the old idle budget.
        weak = tuple(
            replace(
                j,
                model=train(
                    [
                        anchor(i, a.bucket, a.work_ms, a.target, dyn=0.38)
                        for a in points(i)
                    ],
                    TRAIN,
                    HELD,
                ),
            )
            for i, j in enumerate(jobs())
        )
        self.assertEqual(plan(weak, R, CH).targets, BOOST)
        q = quote()
        a = q.actions[0]
        j = jobs()[a.rank]
        old, new = j.active(0), j.active(a.mhz)
        edge = CH[q.width]
        paid = (edge.entry_ms + edge.exit_ms) * (old.watts + new.watts) / 2000
        self.assertAlmostEqual(a.switch_j, paid)
        self.assertAlmostEqual(
            a.modeled_j,
            paid + new.j + (q.boost.ms - new.ms - edge.window) * j.idle_w / 1000,
        )
        self.assertAlmostEqual(
            q.nominal_j,
            q.boost.j
            - old.j
            - (q.boost.ms - old.ms) * j.idle_w / 1000
            + a.modeled_j
            + edge.incremental_j,
        )

    def test_critical(self):
        q = quote()
        self.assertGreater(q.targets[1], 1350)
        self.assertEqual(q.width, 1)
        self.assertLess(q.nominal_j, q.boost.j)
        self.assertGreater(q.min_saving_j, 0.0)
        self.assertLess(q.actions[0].guard_ms, q.boost.ms)
        self.assertEqual(plan(jobs([700] * 8), R, CH).targets, BOOST)
        self.assertEqual(plan(jobs([50] * 7 + [2100]), R, CH).targets, BOOST)
        self.assertEqual(plan(jobs(), R, {1: Switch(20, 20, 300)}).targets, BOOST)
        self.assertEqual(plan(jobs(), R, {1: None}).targets, BOOST)
        self.assertEqual(
            plan(tuple(replace(j, protected=True) for j in jobs()), R, CH).targets,
            BOOST,
        )

    def test_routes(self):
        z = jobs()
        r = Route(tuple((2 * i, 2 * i + 1) for i in range(8)), z, (60,) * 8, 10.0, 2.0)
        y = Route(r.assignments[::-1], jobs([1317.5] * 8), (70,) * 8, 12.0, 2.0)
        high = replace(y, resident_bytes=(83,) * 8)
        copy = replace(y, transfer_ms=500.0)
        win, native, joint, log = choose(r, [high, copy, y], (80,) * 8, R, CH)
        self.assertEqual(win, y)
        self.assertEqual([x["eligible"] for x in log], [False, False, True])
        self.assertEqual(native.width, 1)
        self.assertEqual(joint.width, 0)
        with self.assertRaises(ValueError):
            choose(r, [replace(y, assignments=((),) * 8)], (80,) * 8, R, CH)


class ControllerTests(TestCase):
    def setUp(self):
        self.q = quote()
        self.fb = Feedback(R, CH, [240] * 8)
        self.obs = Observed(
            self.q.boost.ms,
            self.q.boost.ms,
            850.0,
            1.0,
            790.0,
            self.q.nominal_j - 5,
            True,
            False,
        )

    def visit(self, j, summary=None, context="a"):
        d = self.fb.before(j, context, self.q)
        (r,) = self.fb.after({1: summary or self.obs})
        return d.applied_request[1], r

    def test_isolation(self):
        f = self.q.targets[1]
        self.visit(6)
        self.visit(8)
        self.fb.begin_measured()
        self.assertEqual(self.visit(10)[0], f)
        self.assertEqual(self.visit(11)[0], f)
        self.assertEqual(self.visit(12, context="b")[0], f)
        low, r = self.visit(13)
        self.assertEqual(low, R[R.index(f) - 1])
        self.assertEqual(r["action"], "step_down")
        self.assertEqual(self.visit(14)[0], f)
        with self.assertRaises(ValueError):
            self.visit(14)

    def test_veto(self):
        self.fb.begin_measured()
        for j, changes in enumerate(
            [
                dict(wait_ms=4.01),
                dict(achieved=False),
                dict(peer_ms=852.0),
                dict(wall_ms=self.q.boost.ms * 1.01),
                dict(board_j=self.q.boost.j),
                dict(critical=True),
            ]
        ):
            i = 10 + j * 3
            _, v = self.visit(i, replace(self.obs, **changes))
            self.assertTrue(v["reason"])
            self.assertEqual(self.visit(i + 1)[0], 0)
            self.assertGreater(self.visit(i + 2)[0], 0)

    def test_no_gain(self):
        self.fb.begin_measured()
        for i in range(10, 60):
            t, r = self.visit(i, replace(self.obs, rank_j=340.0))
            self.assertEqual(t, self.q.targets[1])
            self.assertEqual(r["category"], "holds")
        self.assertEqual(len(self.fb.events), 50)
