"""Synthetic negative controls for envelope separation and vector admission."""

from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from .audit import audit, reduce_arm
from .feedback import Feedback, Observed
from .framework import ARMS, BASE
from .policy import Switch, plan
from .test_audit import dataset
from .test_policy import CH, R, jobs


class BoundaryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.block = dataset()

    def test_guard_overlap(self):
        for index, field in ((50, "open"), (49, "close"), (60, "open"), (290, "close")):
            with self.subTest(i=index, k=field):
                block = deepcopy(self.block)
                g = block[0][index]["energy"]["guard"]
                old = g[field + "_overhang_ns"]
                new = 1000000001
                g[field + "_overhang_ns"] = new
                g["energy_envelope_ns"] += new - old
                with self.assertRaisesRegex(ValueError, "overlapping energy"):
                    audit("verl", *block)

    def test_quiet_envelopes(self):
        # No active overlap but the two endpoint windows overlap by one ns.
        block = deepcopy(self.block)
        g = block[0][50]["energy"]["guard"]
        g["open_overhang_ns"] = 10**9 - 23
        g["energy_envelope_ns"] = 4 * 10**9 + 1
        with self.assertRaisesRegex(ValueError, "overlapping energy"):
            audit("verl", *block)
        g["open_overhang_ns"] -= 1
        g["energy_envelope_ns"] -= 1
        self.assertFalse(audit("verl", *block)["eligible"])

    def test_means(self):
        block = deepcopy(self.block)
        for rec in block[0]:
            if rec["measured"] and rec["selection"].arm == BASE:
                p = rec["energy"]["profile"]
                d = 1 if rec["selection"].index % 2 else 3
                p["per_card_j"][0] += d
                p["total_j"] += d
                rec["energy_j"] += d
        a = audit("verl", *block)["arms"]
        for arm in ARMS:
            r = a[arm]
            expected = [0, 0] * 25 if arm == BASE else [0.003, 0.001] * 25
            self.assertEqual(
                [p["index"] for p in r["pairs_vs_native"]], list(range(10, 60))
            )
            self.assertEqual([p["saved_kJ"] for p in r["pairs_vs_native"]], expected)
            self.assertEqual(r["mean_T_s"], 3)
            self.assertEqual(r["mean_E_kJ"], 7.202 if arm == BASE else 7.2)
            self.assertEqual(r["mean_E_saved_kJ"], 0 if arm == BASE else 0.002)
            self.assertAlmostEqual(r["delta_E_pct"], 0 if arm == BASE else -200 / 7202)
            self.assertEqual(r["delta_T_pct"], 0)

    def test_same_width_board_charge(self):
        charges = {**CH, 1: Switch(16, 17, 4.3)}
        q = plan(jobs(), R, charges)
        obs = Observed(
            q.boost.ms, q.boost.ms, 850, 1, 790, q.nominal_j - 5, True, False
        )
        fb = Feedback(R, charges, [240] * 8)
        fb.begin_measured()
        for i in range(10, 13):
            d = fb.before(i, "fixed", q)
            self.assertEqual(d.applied_request[1], 1500)
            (e,) = fb.after({1: obs})
        self.assertEqual(e["price_veto"], "board_budget")
        self.assertEqual(e["category"], "vetoes")
        self.assertAlmostEqual(e["candidate_board_saving_j"], -0.1544408148)
        self.assertAlmostEqual(e["approved_board_saving_j"], 0.2140666667)

    def test_width_change(self):
        q = plan(jobs((1400, 740, 740, 1400, 1400, 1400, 1400, 1400)), R, {2: CH[2]})
        self.assertEqual(q.width, 2)
        fb = Feedback(R, {2: CH[2]}, [240] * 8)
        obs = Observed(
            q.boost.ms, q.boost.ms, 850, 1, 790, q.nominal_j - 5, True, False
        )
        fb.begin_measured()
        fb.before(10, "fixed", q)
        fb.after({1: replace(obs, critical=True), 2: obs})
        self.assertFalse(any(fb.before(11, "fixed", q).applied_request))
        events = fb.after({1: obs, 2: obs})
        self.assertEqual([e["rollback"] for e in events], [True, True])
        self.assertEqual([e["price_veto"] for e in events], ["", "board_budget"])

    def test_actions_and_outcomes(self):
        q = plan(jobs(), R, CH)
        fb = Feedback(R, CH, [240] * 8)
        fb.begin_measured()
        obs = Observed(
            q.boost.ms, q.boost.ms, 850, 1, 790, q.nominal_j - 5, True, False
        )
        group = []
        for i in range(10, 60):
            fb.before(i, "fixed", q)
            events = fb.after({1: replace(obs, critical=(i in {12, 13, 16}))})
            group.append(
                dict(
                    index=i,
                    feedback=events,
                    window=dict(T_ns=10, E_j=1, D49=None),
                    cw_wait_ms=0,
                    changed=True,
                    static_locks=1,
                    requested_locks=1,
                    writes=2,
                    confirmed=1,
                )
            )
        a = reduce_arm(group)
        self.assertEqual(a["evals"], 50)
        self.assertEqual(a["vetoes"], 3)
        self.assertEqual(a["step_down_vetoes"], 1)
        self.assertEqual(a["rollback_vetoes"], 1)
        self.assertEqual(a["rollbacks"], 3)
        self.assertEqual(a["rollbacks_or_vetoes"], 5)
        self.assertEqual(
            sum(a[k] for k in ("step_downs", "rollbacks", "veto_only", "holds")), 50
        )
