"""Synthetic fixed prefixes. No measured or private lengths."""

from dataclasses import replace
from unittest import TestCase
from .projection import freeze, project, revalidate, split_at
from .transition import Tail, Prior
from .test_transition import layout
from .pins import digest

E = (32, 128, 256, 1024)
S = ((12, 12), (35, 35), (50, 50), (80, 80))
P = Prior(E, S, digest([E, S]))


def groups(tp):
    return tuple(
        Tail(i, i % (8 // tp), ((2 * i, n, 1), (2 * i + 1, n, 2)))
        for i, n in enumerate((70, 8, 384, 86, 120, 32, 243, 161))
    )


class ProjectionTests(TestCase):
    def test_conserves(self):
        for kind in ("rp", "rlinf"):
            for tp in (1, 2, 4):
                current = groups(tp)
                v = freeze(layout(kind, tp), P, current)
                expected = sum(
                    sum(
                        range(
                            n + seen,
                            n + S[next(i for i, e in enumerate(E) if e >= n)][0],
                        )
                    )
                    for g in current
                    for _, n, seen in g.live
                )
                self.assertEqual(v.total_bytes, expected * 147456)
                first = project(v, 1)
                if kind == "rlinf":
                    self.assertIsNone(first)
                else:
                    self.assertEqual(first.done, 2)
                    self.assertEqual(first.ticks, 11)
                for n in range(1, v.units):
                    a = project(v, n)
                    if a is None:
                        continue
                    self.assertGreaterEqual(a.done, a.threshold)
                    self.assertEqual(a.work_id, v.work_id)
                    self.assertEqual(
                        set(a.complete) ^ set(g.key for g in a.remaining), set(range(8))
                    )
                    for width in (4, 6, 7):
                        if width % tp:
                            continue
                        x = split_at(v, a, width)
                        self.assertEqual(x.transfer_bytes, 2 * x.payload_bytes)
                        self.assertEqual(
                            sum(a.before_bytes) + sum(x.load_bytes), v.total_bytes
                        )
                        b, same = revalidate(v, a, x, P, a.remaining)
                        self.assertTrue(same)
                        self.assertEqual(b.location, x.location)
                        native = dict(x.location)
                        c = split_at(v, a, width, native=native)
                        self.assertEqual(c.location, x.location)
                        self.assertEqual(c.reserve_bytes, x.reserve_bytes)

    def test_drift(self):
        v = freeze(layout("rp"), P, groups(1))
        a = project(v, 4)
        x = split_at(v, a, 4)
        g = a.remaining[0]
        s, n, k = g.live[0]

        def sample(live):
            return (replace(g, live=(live, *g.live[1:])), *a.remaining[1:])

        for bad in (
            sample((s, n, 0)),
            sample((s, n + 1, k)),
            sample((1000, n, k)),
            v.groups,
            (),
        ):
            with self.assertRaises(ValueError):
                revalidate(v, a, x, P, bad)
        c, same = revalidate(v, a, x, P, sample((s, n, k + 1)))
        self.assertFalse(same)
        self.assertNotEqual(c.load_bytes, x.load_bytes)
        with self.assertRaises(ValueError):
            split_at(v, replace(a, pending_bytes=1), 4)
        with self.assertRaises(ValueError):
            revalidate(v, a, replace(x, payload_bytes=7), P, a.remaining)

    def test_static_lengths(self):
        v = freeze(layout("rlinf"), P, groups(1))
        # Conditional estimates must stay at their original total during a search.
        e = v.estimates.entries[0]
        self.assertEqual(
            v.estimates.demand(e.prefix, e.seen + 3, 4096, slot=e.slot), e.tokens - 3
        )
        with self.assertRaises(ValueError):
            v.estimates.demand(e.prefix + 4, e.seen + 3, 4096, slot=e.slot)
        for n in (0, -1, True, 16):
            with self.assertRaises(ValueError):
                project(v, n)
        with self.assertRaises(ValueError):
            freeze(layout("rp"), P, (groups(1)[0],) * 2)
        with self.assertRaises(ValueError):
            freeze(replace(layout("rp"), max_sequences=1), P, groups(1))
        with self.assertRaises(ValueError):
            freeze(layout("rp"), P, (Tail(0, 0, ((1, 1, 2), (2, 8, 2))),))
