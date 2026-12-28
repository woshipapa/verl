from dataclasses import replace
from unittest import TestCase
from .pins import digest
from .continuation import Progress, normalize, certificate, verify_transfer


class TransferChecks(TestCase):
    def setUp(self):
        self.s = Progress("p", (1, 2, 3), (1, 2, 3, 4), 7)
        self.x = {"p": self.s}
        self.data = dict(
            request_id="p",
            prompt_length=3,
            prompt_token_ids=[1, 2, 3],
            token_ids=[1, 2, 3, 4],
        )
        self.z = dict(
            engine="v1",
            weights_digest=digest(1),
            kv_digest=digest(2),
            rng_digest=digest(3),
            behavior_logp=[-1.0] * 4,
            kv_positions=6,
        )
        h = certificate(self.s, **self.z)
        self.transfer = dict(
            source_digest=h,
            destination_digest=h,
            seen_queries=[(0, 3, 6), (3, 6, 15), (6, 8, 15)],
            final_prefix=3,
            final_emitted=6,
            pre_index=2,
            kv_positions=6,
        )

    def test_explicit_variant(self):
        # The generated suffix can itself start with the entire prompt.
        with self.assertRaises(ValueError):
            normalize([self.data], self.x)
        (p,) = normalize([self.data], self.x, contract="v1-suffix")
        self.s.check_received(p["token_ids"], 3)
        self.assertEqual(self.data["token_ids"], [1, 2, 3, 4])
        self.assertIs(normalize([p], self.x)[0], p)
        with self.assertRaises(ValueError):
            normalize([p], self.x, contract="v1-suffix")
        with self.assertRaises(ValueError):
            normalize([p, p], self.x)

    def test_mismatch(self):
        for s in (
            replace(self.s, prompt=(1, 2)),
            replace(self.s, emitted=(4,)),
            replace(self.s, new_token_limit=4),
        ):
            with self.assertRaises(ValueError):
                normalize([self.data], {"p": s}, contract="v1-suffix")
        with self.assertRaises(ValueError):
            self.s.check_received(self.s.prefix, 4)
        with self.assertRaises(ValueError):
            self.s.check_received(self.s.emitted, 3)

    def test_snapshot(self):
        for k, v in (
            ("weights_digest", digest(2)),
            ("engine", "v0"),
            ("kv_digest", digest(1)),
            ("rng_digest", digest(4)),
            ("behavior_logp", [-1, -1, -1, -2]),
        ):
            q = certificate(self.s, **{**self.z, k: v})
            with self.assertRaises(ValueError):
                verify_transfer(**dict(self.transfer, destination_digest=q))
        for k, v in (
            ("kv_positions", 4),
            ("behavior_logp", [-1, -2]),
            ("behavior_logp", [1.0] * 4),
        ):
            with self.assertRaises(ValueError):
                certificate(self.s, **{**self.z, k: v})

    def test_complete(self):
        self.assertEqual(verify_transfer(**self.transfer)["causal_pairs"], 36)
        for k, v in (
            ("final_emitted", 7),
            ("pre_index", 1),
            ("kv_positions", 5),
            ("seen_queries", [(0, 3, 6), (3, 6, 15), (0, 8, 36)]),
            ("seen_queries", [(0, 3, 6), (3, 6, 15), (6, 8, 14)]),
        ):
            with self.assertRaises(ValueError):
                verify_transfer(**{**self.transfer, k: v})
