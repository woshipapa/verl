"""Private gate exercised with toy IDs. All 36 logical layer witnesses are synthetic."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from .pins import digest
from .migration import Move, callbacks, verify_moves
from .continuation import merge_segments, terminal
from .test_ri_continuation import segment
from .audit import work_proof


class MovementTests(TestCase):
    def setUp(self):
        self.req = "sample"
        a, b, c = (6, 7), (2, 3), (0, 1)
        self.moves = [Move(self.req, 0, a, b), Move(self.req, 1, b, c)]
        prompt = (4, 5, 6)
        values = (10, 11, 12, 13, 14, 15)
        lp = tuple(-i / 100 for i in values)
        weights = digest("model")
        self.snapshots = {}
        for j, n in enumerate([1, 4]):
            state = dict(
                engine="smoke",
                weights_digest=weights,
                kv_digest=digest(["kv", j]),
                rng_digest=digest(["stream", n]),
                behavior_logp=lp[:n],
                kv_positions=len(prompt) + n - 1,
            )
            m = self.moves[j]
            self.snapshots[m.validate()] = dict(
                contract="original",
                source=dict(
                    request_id=self.req,
                    owners=m.source,
                    prompt=prompt,
                    emitted=values[:n],
                    limit=6,
                    state=state,
                ),
                destination=dict(
                    request_id=self.req,
                    owners=m.dest,
                    prefix=prompt + values[:n],
                    remaining=6 - n,
                    state=deepcopy(state),
                ),
            )
        self.final = {
            self.req: dict(
                reason="length",
                prompt=prompt,
                limit=6,
                tokens=values,
                behavior_logp=lp,
                weights_digest=weights,
                queries={
                    i: [(0, 3, 6, a), (3, 6, 15, b), (6, 8, 15, c)] for i in range(36)
                },
            )
        }

    def prove(self, **overrides):
        args = dict(
            planned=self.moves,
            actual=self.moves,
            snapshots=self.snapshots,
            outcomes=self.final,
            protocol="original",
            registered="original",
        )
        return verify_moves(**{**args, **overrides})

    def test_accepted(self):
        p = self.prove()
        self.assertEqual(p["requests"], 1)
        self.assertEqual(p["transfers"], 2)
        self.assertEqual(p["layer_queries"], 288)
        self.assertEqual(p["layer_pairs"], 1296)
        self.assertFalse(p["eligible"])
        self.assertNotIn(self.req, str(p))
        for rec in (
            {},
            {"allocation": "dynamic", "migration_log": []},
            {"allocation": "fixed", "migration_log": ["m"]},
        ):
            with self.assertRaisesRegex(ValueError, "fixed allocation"):
                work_proof(rec)

    def test_wrong_cut(self):
        for key, value in (
            ("prefix", (10,)),
            ("prefix", (4, 5, 6, 10.0)),
            ("remaining", 6),
            ("owners", (0, 1)),
            ("request_id", "other"),
            ("rng_digest", digest("bad")),
            ("weights_digest", digest("bad")),
            ("kv_positions", 0),
            ("behavior_logp", ()),
            ("behavior_logp", (-3.0,)),
            ("engine", "new"),
            ("kv_digest", digest("bad")),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                x = deepcopy(self.snapshots)
                dst = x[(self.req, 0)]["destination"]
                target = dst if key in dst else dst["state"]
                target[key] = value
                self.prove(snapshots=x)

    def test_no_replay(self):
        for attr in (
            "gap",
            "owner",
            "repeated",
            "pair_count",
            "layer",
            "moved_cut",
            "final_lp",
            "nonterminal",
            "overrun",
            "mutated",
        ):
            with self.subTest(attr=attr), self.assertRaises(ValueError):
                x = deepcopy(self.final)
                o = x[self.req]
                p = o["queries"][35]
                if attr == "gap":
                    p.pop(1)
                if attr == "owner":
                    p[1] = (3, 6, 15, (6, 7))
                if attr == "repeated":
                    p.insert(1, p[0])
                if attr == "pair_count":
                    p[0] = (0, 3, 7, (6, 7))
                if attr == "layer":
                    o["queries"].pop(0)
                if attr == "moved_cut":
                    p[:2] = [(0, 4, 10, (6, 7)), (4, 6, 11, (2, 3))]
                if attr == "final_lp":
                    o["behavior_logp"] = (-1.0,) * 6
                if attr == "nonterminal":
                    o["reason"] = "abort"
                if attr == "overrun":
                    o["limit"] = 5
                if attr == "mutated":
                    o["tokens"] = (0, 11, 12, 13, 14, 15)
                self.prove(outcomes=x)

    def test_identity(self):
        with self.assertRaises(ValueError):
            self.prove(protocol="v1-suffix")
        with self.assertRaises(ValueError):
            self.prove(protocol="sglang-suffix", registered="sglang-suffix")
        for row in [
            [],
            self.moves[:1],
            self.moves[:1] * 2,
            [self.moves[0], replace(self.moves[1], dest=(0, 6))],
        ]:
            with self.assertRaises(ValueError):
                self.prove(actual=row)

    def test_callbacks(self):
        sources = (4, 5, 6, 7)
        exp = {4: ["p"], 5: [], 6: ["q"], 7: []}
        a = [(r, r, exp[r]) for r in sources]
        self.assertEqual(callbacks(sources, exp, a, 9, 10), 2)
        for ack in (
            a[:3],
            a[:3] + [a[0]],
            a[:3] + [(7, 10, [])],
            a[:3] + [(7, 8, ["q"])],
        ):
            with self.assertRaises(ValueError):
                callbacks(sources, exp, ack, 9, 10)
        with self.assertRaises(ValueError):
            callbacks(sources, exp, a, 9, 8)

    def test_lp(self):
        a, b = segment((1, 2), "abort"), segment((3,), "stop")
        with self.assertRaises(ValueError):
            merge_segments([a, b], [1, 2, 3], 3)
        for case in range(6):
            x, y = deepcopy(a), deepcopy(b)
            z = y["meta_info"]["output_token_logprobs"]
            if case == 0:
                z.clear()
            if case == 1:
                z[0] = (-0.01, 2, None)
            if case == 2:
                z[0] = (1, 3, None)
            if case == 3:
                z[0] = (float("nan"), 3, None)
            if case == 4:
                x["meta_info"]["finish_reason"]["type"] = "stop"
            if case == 5:
                y["meta_info"]["finish_reason"]["type"] = "abort"
            with self.assertRaises(ValueError):
                merge_segments([x, y], [1, 2, 3], 3, contract="sglang-suffix")
        self.assertTrue(terminal([7], [-1], 1))
        with self.assertRaises(ValueError):
            terminal([7, 8], [-1, -2], 1)
