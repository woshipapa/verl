"""Synthetic physical priors for testing. Never admissible as measurements."""

from unittest import TestCase
from dataclasses import replace
from .transition import (
    Layout,
    Tail,
    Prior,
    Migration,
    Forecast,
    destinations,
    optimize,
    price,
)
from .pins import digest
from .test_policy import jobs, points, TRAIN, HELD, R, CH
from .physics import train, Cost
from .policy import Job

ENDS = (64, 1024)
SAMPLES = ((72, 88, 106, 114), (99, 141, 156, 162))
PRIOR = Prior(ENDS, SAMPLES, digest([ENDS, SAMPLES]))
MOVE = Migration(0.4, 10, 0.1, 320, digest("synthetic training"))
SHAPES = (981, 64, 63, 31, 400, 32, 50, 47, 70, 88, 55, 500)


def live(total, tp=1):
    return [Tail(i, i % (8 // tp), ((i, SHAPES[i], 12),)) for i in range(total)]


def layout(kind, tp=1):
    return Layout(kind, tp, 1, (1, 2, 4, 8), 4096, 147456, (48_000_000_000,) * 8, 32)


def training():
    return tuple(
        Job(
            train([replace(a, phase="update") for a in points(i)], TRAIN, HELD),
            1400 if i else 740,
            240,
        )
        for i in range(8)
    )


class TransitionTests(TestCase):
    def test_censored(self):
        self.assertEqual(PRIOR.demand(32, 80, 4096), 23)
        self.assertEqual(PRIOR.demand(32, 80, 121), 9)
        for x in ((200, 161, 4096), (1705, 12, 2048), (32, 160, 128)):
            with self.assertRaises(ValueError):
                PRIOR.demand(*x)
        with self.assertRaises(ValueError):
            replace(PRIOR, samples=SAMPLES[::-1])

    def test_dispatch(self):
        for kind in ("rp", "rlinf"):
            for tp in (1, 2):
                topology = layout(kind, tp)
                owners = topology.instances(4)
                q = destinations(topology, PRIOR, live(8, tp), 4, 8, 16)
                self.assertEqual(set(dict(q.location).values()), set(owners))
                self.assertEqual(
                    sum(q.reserve_bytes),
                    8 * topology.context * topology.kv_bytes_per_token,
                )
                cost = {
                    g.key: g.evaluate(
                        PRIOR, topology.context, topology.kv_bytes_per_token
                    )
                    for g in live(8, tp)
                }
                old = [cost[i][1] for i, _, _, _ in q.moved]
                self.assertEqual(old, sorted(old, reverse=True))
                self.assertEqual(
                    q.payload_bytes,
                    sum(cost[i][0] for i, a, b, _ in q.moved if a != b),
                )
                self.assertEqual(sum(q.load_bytes), sum(w for _, w in cost.values()))
                self.assertIsNone(
                    destinations(
                        replace(topology, free_bytes=(5,) * 8),
                        PRIOR,
                        live(8, tp),
                        4,
                        8,
                        16,
                    )
                )
                with self.assertRaises(ValueError):
                    destinations(
                        topology,
                        PRIOR,
                        live(8, tp),
                        4,
                        8,
                        16,
                        native=dict.fromkeys(range(8), -1),
                    )
                with self.assertRaises(ValueError):
                    topology.instances(5)
        self.assertEqual(
            MOVE.charge(
                destinations(layout("rp"), PRIOR, live(4), 4, 8, 16), [240] * 8
            ),
            (0.0, 0.0),
        )

    def test_pages(self):
        # One partial page at the end. Two separate groups must each round.
        prior = Prior((256,), ((814, 825),), digest([(256,), ((814, 825),)]))
        groups = [Tail(4, 4, ((4, 71, 769),))]
        base = layout("rp")
        q = destinations(base, prior, groups, 4, 8, 16)
        self.assertEqual(q.payload_bytes, 53 * 16 * 147456)
        self.assertEqual(q.transfer_bytes, 250085376)
        w = destinations(
            replace(base, context=4089, echo=False), prior, groups, 4, 8, 16
        )
        self.assertEqual(q.reserve_bytes, w.reserve_bytes)
        self.assertEqual(w.transfer_bytes, q.payload_bytes)
        y = destinations(base, prior, groups + [Tail(5, 5, ((5, 71, 769),))], 4, 8, 16)
        self.assertEqual(y.transfer_bytes, 2 * q.transfer_bytes)

    def test_conservation(self):
        topology = layout("rp")
        with self.assertRaises(ValueError):
            destinations(topology, PRIOR, live(4) + live(1), 4, 8, 16)
        with self.assertRaises(ValueError):
            destinations(
                topology, PRIOR, live(4) + [Tail(7, 5, ((0, 32, 12),))], 4, 8, 16
            )
        with self.assertRaises(ValueError):
            destinations(topology, PRIOR, live(4), 4, 8, 16, native={})
        with self.assertRaises(ValueError):
            replace(topology, rollout_tp=3).instances(4)

    def test_search(self):
        decode = jobs()
        update = training()
        for kind in ("rp", "rlinf"):
            topology = layout(kind)
            projections = {n: live(16 - n) for n in (4, 8, 12)}
            targets = topology.instances(4)
            native = destinations(
                topology,
                PRIOR,
                projections[8],
                4,
                8,
                16,
                native={i: targets[i % 4] for i in range(8)},
            )

            def forecast(s):
                # Deterministic fixtures, including a deliberately dominated
                # layout and a nonzero penalty for resizing the training pool.
                rates = topology.instances(s.rollout_gpus)
                full = tuple(
                    replace(j, work_ms=j.work_ms * s.finished / 8) for j in decode
                )
                hold = tuple(
                    replace(decode[i], work_ms=s.load_bytes[i] / 35_000_000)
                    if i in rates
                    else replace(update[i], work_ms=200 * s.finished / (8 - len(rates)))
                    for i in range(8)
                )
                extra = 2000 if len(rates) == 7 else 10
                return Forecast(
                    full,
                    hold,
                    update,
                    Cost(extra, extra * 2.4),
                    Cost(50, 140),
                    digest("same projected work"),
                )

            a, b, trail = optimize(
                topology, PRIOR, projections, native, forecast, MOVE, R, CH
            )
            self.assertLess(b.joint.j, a.joint.j)
            self.assertLessEqual(b.boost.ms, a.boost.ms)
            self.assertLessEqual(b.boost.j, a.boost.j)
            self.assertNotEqual(b.split, native)
            self.assertTrue(any(v[2] == "dominated" for v in trail))
            self.assertGreater(a.transfer_j, 0.0)
            vectors = b.vectors(topology)
            self.assertEqual(
                tuple(
                    x + y
                    for x, y in zip(
                        vectors["tail_roll"], vectors["early_train"], strict=True
                    )
                ),
                b.overlap.targets,
            )
            self.assertGreater(sum(vectors["final_train"]), 0)
            self.assertEqual(len(vectors["full_roll"]), 8)
            self.assertGreater(b.split.rho, 0)
            with self.assertRaises(ValueError):
                optimize(
                    topology,
                    PRIOR,
                    projections,
                    native,
                    lambda s: replace(forecast(s), work_id=digest(s.finished)),
                    MOVE,
                    R,
                    CH,
                )
            with self.assertRaises(ValueError):
                price(
                    topology,
                    b.split,
                    replace(forecast(b.split), overlap=decode),
                    MOVE,
                    R,
                    CH,
                )
