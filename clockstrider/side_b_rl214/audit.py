"""Offline replay of the five-arm protocol. Supplied records stay private.

Input consists of independently replayed schedules, attested work identities,
eight-rank meter summaries, per-rank samples and the original clock journal.
This module cannot authorize a run or grant eligibility for a paper table.
"""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import asdict
from math import fsum
from .feedback import Feedback, Observed
from .framework import ARMS, BASE, L1, ONLY, OPEN, FULL, order, visit
from .metering import window, natural
from .pins import check, digest, PINS
from .queue import BOOST, RANKS, reconcile


def digest_ok(h):
    return type(h) is str and len(h) == 64 and not set(h) - set("0123456789abcdef")


def work_proof(record):
    check(
        record.get("allocation") == "fixed" and record.get("migration_log") == [],
        "fixed allocation cannot certify migrated work",
    )
    ids = record["identities"]
    for field in (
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
    ):
        check(digest_ok(ids[field]), "missing identity " + field)
    work = record["work"]
    check(
        work["requests"] == 16 and work["updates"] == 1 and work["installed"] == 8,
        "trajectory",
    )
    check(work["extra_attempts"] == work["extra_forward_tokens"] == 0, "replayed work")
    for k in ("flops", "generated_tokens", "actor_tokens", "query_tokens"):
        check(natural(work[k]) and work[k] > 0, "work budget")
    check(
        work["layers"] == 36
        and work["actor_dp"] == 4
        and work["actor_order_matches"] is True,
        "actor topology",
    )
    return digest([ids, work])


def plan_proof(s, kind, fit):
    check(
        s.route_proof["commit"] == PINS[kind]["commit"]
        and s.route_proof["framework"] == kind
        and s.route_proof["schedule_sha256"] == digest(s.layout),
        "upstream dispatch",
    )
    check(
        len(s.layout) == 8
        and sorted(x for r in s.layout for x in r) == list(range(16)),
        "slots",
    )
    if s.arm in (BASE, ONLY):
        check(s.layout == s.baseline and not s.variants, "modified reference")
    if s.arm in (BASE, L1):
        check(s.static == s.targets == BOOST, "reference target")
    if s.arm == BASE:
        check(s.costs is None and s.frequency_fit_rows == 0, "fit leak")
        return
    check(
        s.frequency_fit_rows == sum(m.locked_count for m in fit.model_by_rank) > 0
        and s.costs is not None,
        "missing cost correction",
    )
    check(s.costs.boost.j > 0 and s.costs.boost.ms > 0, "physical price")
    if s.arm != L1:
        check(s.static == s.costs.targets, "missing static action")
    if s.arm != FULL:
        check(s.static == s.targets, "unregistered rewrite")
    check(
        len(s.targets) == 8
        and all(
            type(t) is int and (t == 0 or (t in fit.rungs and s.layout[i]))
            for i, t in enumerate(s.targets)
        ),
        "unapproved action",
    )


def evidence(s, w, ops, probes):
    key = visit(s.index, s.arm, s.key)
    requested = {i for i, f in enumerate(s.targets) if f}
    check(len(ops) == 2 * len(requested), "partial, unplanned or coalesced pulse")
    by_rank = defaultdict(list)
    for op in ops:
        i = op["rank"]
        check(
            i in requested
            and w["start_ns"]
            <= op["queued_ns"]
            <= op["begin_ns"]
            <= op["end_ns"]
            <= op["ack_ns"]
            <= w["end_ns"],
            "actuation window",
        )
        by_rank[i].append(op)
    samples = defaultdict(list)
    for i, t0, t1, m in probes:
        check(
            i in requested and natural(t0) and natural(t1) and natural(m) and t0 <= t1,
            "unbound probe",
        )
        samples[i].append((t0, t1, m))
    hits = {}
    for i in sorted(requested):
        check(len(by_rank[i]) == 2, "missing restore")
        a, b = by_rank[i]
        check(
            a["phase"] == key
            and b["phase"] == key + "/exit"
            and a["mhz"] == s.targets[i]
            and b["mhz"] == 0
            and a["ack_ns"] < b["queued_ns"],
            "phase identity",
        )
        prev = a["ack_ns"]
        values = []
        for start, end, actual in samples[i]:
            check(prev < start <= end < b["queued_ns"], "probe outside pulse")
            values.append(abs(actual - a["mhz"]) <= 30)
            prev = end
        hits[i] = dict(
            samples=len(values),
            matches=sum(values),
            confirmed=len(values) >= 2 and all(values),
        )
    return hits


def grouped(arms, field):
    return sum(r[field] for r in arms)


def compare(a, ref):
    out = {}
    for k in ("T_s", "E_j", "P_avg_w", "B_gpu_s", "B_excl_nccl_s", "B_compute_only_s"):
        out[k] = None if not ref[k] or a[k] is None else (a[k] / ref[k] - 1) * 100
    out["bubble_frac_pp"] = (
        None
        if out["B_gpu_s"] is None
        else 100 * (a["B_gpu_s"] / a["T_s"] - ref["B_gpu_s"] / ref["T_s"]) / 8
    )
    out["delta_B_gpu_s"] = (
        None if out["B_gpu_s"] is None else a["B_gpu_s"] - ref["B_gpu_s"]
    )
    return out


def reduce_arm(group):
    check(
        len(group) == 50 and [a["index"] for a in group] == list(range(10, 60)),
        "selected observations",
    )
    ns = sum(a["window"]["T_ns"] for a in group)
    joules = fsum(a["window"]["E_j"] for a in group)

    def union(k):
        observations = [a["window"]["D49"] for a in group]
        return None if None in observations else sum(x[k] for x in observations) / 1e9

    evidence = [e for a in group for e in a["feedback"]]
    events = Counter(e["category"] for e in evidence)
    counts = {k: events[k] for k in ("holds", "step_downs", "rollbacks", "vetoes")}
    check(sum(counts.values()) == len(evidence), "unknown decision")
    counts["veto_only"] = counts["vetoes"]
    counts["vetoes"] = sum(e["veto"] for e in evidence)
    counts["rollbacks_or_vetoes"] = sum(e["rollback"] or e["veto"] for e in evidence)
    counts["step_down_vetoes"] = sum(
        e["veto"] and e["category"] == "step_downs" for e in evidence
    )
    counts["rollback_vetoes"] = sum(e["veto"] and e["rollback"] for e in evidence)
    check(
        counts["vetoes"]
        == counts["veto_only"] + counts["step_down_vetoes"] + counts["rollback_vetoes"],
        "veto accounting",
    )
    return dict(
        T_s=ns / 1e9,
        mean_T_s=ns / 50e9,
        mean_E_kJ=joules / 50000,
        evals=len(evidence),
        E_j=joules,
        P_avg_w=joules * 1e9 / ns,
        B_gpu_s=union("B_ns"),
        B_excl_nccl_s=union("B_excl_nccl_ns"),
        B_compute_only_s=union("B_compute_only_ns"),
        replanned_of_50=grouped(group, "changed"),
        static_locks=grouped(group, "static_locks"),
        requested_locks=grouped(group, "requested_locks"),
        clock_writes=grouped(group, "writes"),
        confirmed_locks=grouped(group, "confirmed"),
        feedback_evals=events.total(),
        rewrites=sum(
            e["static"] != e["requested"] for a in group for e in a["feedback"]
        ),
        cw_wait_ms=max(a["cw_wait_ms"] for a in group),
        cw_wait_sum_ms=fsum(a["cw_wait_ms"] for a in group),
        FLOP_r=1.0,
        **counts,
    )


def audit(kind, records, fit, held, receipt, scope):
    check(kind in PINS and len(records) == 300, "60 iterations with five arms")
    check(len(held) == 8, "holdout ranks")
    estimates = [
        model.validate_holdout(rows)
        for model, rows in zip(fit.model_by_rank, held, strict=True)
    ]
    hw = reconcile(receipt, scope)
    transactions = defaultdict(list)
    for op in hw["writes"]:
        transactions[op["phase"].removesuffix("/exit")].append(op)
    joins = defaultdict(list)
    for j in receipt["joins"]:
        if j["phase"] == "end":
            check(
                j["cw_wait_ms"] == 0 and tuple(j["ranks"]) == RANKS,
                "unmetered final wait",
            )
            continue
        joins[j["phase"]].append(j)
    controller = Feedback(fit.rungs, fit.switches, fit.idle_w)
    by_arm = {k: [] for k in ARMS}
    excluded = 0
    end = 0
    gross_end = 0
    problems = set()
    for i in range(60):
        if i == 10:
            controller.begin_measured()
        same = {}
        for pos, arm in enumerate(order(i)):
            rec = records[5 * i + pos]
            s = rec["selection"]
            check(
                (s.index, s.arm) == (i, arm) and rec["measured"] is (i >= 10),
                "counterbalancing",
            )
            plan_proof(s, kind, fit)
            check(rec["selection_id"] == digest(asdict(s)), "execution vs replay")
            same[arm] = (s, work_proof(rec))
            w = window(rec)
            check(end < w["start_ns"], "overlapping visit")
            # Raw whole-board joules include the endpoint envelope. Never
            # prorate or subtract synthetic idle energy from a mixed reading.
            check(gross_end <= w["gross_start_ns"], "overlapping energy envelope")
            gross_end = w["gross_end_ns"]
            end = w["end_ns"]
            key = visit(i, arm, s.key)
            ops = transactions.pop(key, [])
            hits = evidence(s, w, ops, rec["pulses"])
            js = joins.pop(key, [])
            check(
                len(js) == 1 and tuple(js[0]["ranks"]) == RANKS,
                "per-visit reuse barrier",
            )
            j = js[0]
            check(
                w["start_ns"] <= j["start_ns"] <= j["end_ns"] <= end
                and j["cw_wait_ms"] in (0, (j["end_ns"] - j["start_ns"]) / 1e6)
                and all(a["ack_ns"] <= j["end_ns"] for a in ops),
                "unaccounted wait",
            )
            check(
                j["cw_wait_ms"] or all(a["ack_ns"] <= j["start_ns"] for a in ops),
                "masked wait",
            )
            events = []
            if arm == FULL:
                d = controller.before(i, s.key, s.costs)
                check(
                    s.targets == d.applied_request and s.static == d.static,
                    "controller replay",
                )
                obs = {int(k): Observed(**o) for k, o in rec["observed"].items()}
                check(len(obs) == len(rec["observed"]), "duplicate rank")
                for rank, o in obs.items():
                    check(o.wait_ms == j["cw_wait_ms"], "feedback wait")
                    if s.targets[rank] and o.achieved and not hits[rank]["confirmed"]:
                        problems.add("online observation not confirmed")
                events = controller.after(obs)
            else:
                check(not rec["observed"], "feedback outside Full")
            check(events == rec["events"], "feedback provenance")
            if i < 10:
                excluded += len(ops)
                continue
            if any(not h["confirmed"] for h in hits.values()):
                problems.add("unconfirmed effective frequency")
            if w["D49"] is None:
                problems.add("unobserved D49")
            if j["cw_wait_ms"] > 4:
                problems.add("clock wait above 4 ms")
            by_arm[arm].append(
                dict(
                    index=i,
                    window=w,
                    changed=s.layout != s.baseline,
                    static_locks=sum(f > 0 for f in s.static),
                    requested_locks=len(hits),
                    writes=len(ops),
                    confirmed=sum(h["confirmed"] for h in hits.values()),
                    cw_wait_ms=j["cw_wait_ms"],
                    feedback=events,
                )
            )
        ref = same[BASE][0]
        check(
            len({v for _, v in same.values()}) == 1,
            "work, input, training or model mismatch",
        )
        check(
            all(q.baseline == ref.layout for q, _ in same.values()), "baseline changed"
        )
        check(
            same[L1][0].layout == same[OPEN][0].layout == same[FULL][0].layout
            and same[L1][0].costs == same[OPEN][0].costs == same[FULL][0].costs,
            "ablation mismatch",
        )
    check(not transactions and not joins, "stray hardware or join")
    result = {a: reduce_arm(g) for a, g in by_arm.items()}
    check(
        excluded + sum(a["clock_writes"] for a in result.values())
        == hw["clock_writes"],
        "write conservation",
    )
    for arm in ARMS:
        a = result[arm]
        a["vs_base"] = compare(a, result[BASE])
        pairs = []
        for left, right in zip(by_arm[BASE], by_arm[arm], strict=True):
            check(left["index"] == right["index"], "iteration alignment")
            b = left["window"]
            w = right["window"]
            pairs.append(
                dict(
                    index=left["index"],
                    T_s=w["T_ns"] / 1e9,
                    E_kJ=w["E_j"] / 1000,
                    saved_kJ=(b["E_j"] - w["E_j"]) / 1000,
                    delta_T_pct=100 * (w["T_ns"] / b["T_ns"] - 1),
                    delta_E_pct=100 * (w["E_j"] / b["E_j"] - 1),
                )
            )
        a["pairs_vs_native"] = pairs
        a["mean_E_saved_kJ"] = fsum(p["saved_kJ"] for p in pairs) / 50
        # Cell deltas are ratios of the two means, never a mean of ratios.
        a["delta_T_pct"] = a["vs_base"]["T_s"]
        a["delta_E_pct"] = a["vs_base"]["E_j"]
        a["vs_l1"] = compare(a, result[L1])
        if arm in (BASE, L1):
            check(
                a["clock_writes"] == a["static_locks"] == a["requested_locks"] == 0,
                "boost contamination",
            )
        elif not a["static_locks"] or not a["confirmed_locks"]:
            problems.add(arm + " inactive")
    full = result[FULL]
    if not full["feedback_evals"] or not full["replanned_of_50"]:
        problems.add("no evaluations or unchanged L1")
    if not all(
        full["vs_base"][k] is not None and full["vs_base"][k] < 0
        for k in ("T_s", "E_j", "B_gpu_s", "B_excl_nccl_s")
    ):
        problems.add("triple win not established")
    if full["vs_l1"]["T_s"] >= 0.5 or full["vs_l1"]["E_j"] >= 0:
        problems.add("knee criterion failed")
    if "recovery" not in scope:
        problems.add("no released live scope")
    return dict(
        eligible=False,
        review_required=True,
        hold=sorted(problems),
        arms=result,
        l2_only_locks=result[ONLY]["static_locks"],
        joint_locks=result[OPEN]["static_locks"],
        excluded_commands=excluded,
        measured_visits=250,
        excluded_visits=50,
        held_mape=estimates,
        scope_sha256=digest(scope),
        queue_sha256=digest(receipt),
    )
