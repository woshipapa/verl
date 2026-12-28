"""Recheck exported whole-board windows. Never synthesize missing activity."""

from math import fsum, isclose
from .pins import check, digest
from .physics import finite

BUSY = (
    "collective_kernel",
    "copy",
    "memset",
    "train_optimizer",
    "decode_prefill",
    "transition_kernel",
)
IDLE = (
    "clock_wait",
    "sync_after_local_call",
    "tail_idle",
    "inside_call_gap",
    "dag_handoff",
)


def natural(x):
    return type(x) is int and x >= 0


def device_union(ns, d):
    """Independent arithmetic check after a raw device reader has been verified."""
    check(d["valid"] is True and len(d["by_rank"]) == 8, "missing device coverage")
    ranks = []
    total = {k: 0 for k in BUSY + IDLE}
    for i, r in enumerate(d["by_rank"]):
        s = r["by_state"]
        check(
            r["gpu"] == i
            and set(s) == set(total)
            and all(natural(v) for v in s.values()),
            "attribution",
        )
        check(
            natural(r["concurrent_duplicate_ns"]) and r["host_segments"] > 0,
            "interval union",
        )
        a = sum(s[k] for k in BUSY)
        b = sum(s[k] for k in IDLE)
        check(
            a > 0
            and a + b == ns
            and r["device_active_ns"] == a
            and r["bubble_ns"] == b,
            "rank accounting",
        )
        for key in total:
            total[key] += s[key]
        ranks.append((a, b))
    active, bubble = map(sum, zip(*ranks))
    check(
        total == d["by_state"]
        and (active, bubble, ns * 8) == (d["A_ns"], d["B_ns"], d["G_ns"]),
        "aggregate accounting",
    )
    check(d["bubble_frac"] == bubble / (ns * 8), "bubble denominator")
    return dict(
        A_ns=active,
        B_ns=bubble,
        B_excl_nccl_ns=bubble + total["collective_kernel"],
        B_compute_only_ns=bubble + sum(total[k] for k in BUSY[:3]),
        by_state=total,
        rank_active_bubble_ns=ranks,
    )


def window(x):
    lo = x["measure"]["start_ns"]
    hi = x["measure"]["end_ns"]
    check(
        all(natural(t) for t in (lo, hi))
        and 0 < lo < hi
        and x["metered_ns"] == [lo, hi],
        "common interval",
    )
    ns = hi - lo
    p = x["energy"]["profile"]
    g = x["energy"]["guard"]
    check(
        x["energy"]["valid"] is p["valid"] is p["endpoints_ok"] is True,
        "invalid endpoint",
    )
    check(
        g["gross_includes_closing_quiet"] is True
        and natural(g["energy_envelope_ns"])
        and natural(g["open_overhang_ns"])
        and g["open_overhang_ns"] <= lo
        and natural(g["close_overhang_ns"])
        and g["energy_envelope_ns"]
        == ns + g["open_overhang_ns"] + g["close_overhang_ns"],
        "unreported endpoint overhang",
    )
    check(
        isclose(ns / 1e9, p["active_s"], rel_tol=1e-12)
        and isclose(ns / 1e6, x["step_ms"], rel_tol=1e-12),
        "time disagreement",
    )
    j = p["per_card_j"]
    check(
        len(j) == len(p["cards"]) == 8 and all(finite(e) and e > 0 for e in j),
        "energy coverage",
    )
    check(
        all(
            card["gpu"] == i and card["samples"] > 0 and card["covered"] is True
            for i, card in enumerate(p["cards"])
        ),
        "rank profile",
    )
    total = fsum(j)
    check(
        all(isclose(e, total, rel_tol=1e-12) for e in (p["total_j"], x["energy_j"])),
        "energy disagreement",
    )
    d = x.get("device_activity")
    if d is None:
        check(x.get("device_trace_valid") is not True, "unobserved validity")
        result = None
    else:
        check(
            x["device_trace_valid"] is True
            and d["validated"]["activity_ns_sha256"] == digest(d["activity"]),
            "activity source",
        )
        result = device_union(ns, d["validated"])
    return dict(
        start_ns=lo,
        end_ns=hi,
        T_ns=ns,
        E_j=total,
        rank_j=j,
        P_avg_w=total * 1e9 / ns,
        D49=result,
        overhang_ns=[g["open_overhang_ns"], g["close_overhang_ns"]],
        gross_start_ns=lo - g["open_overhang_ns"],
        gross_end_ns=hi + g["close_overhang_ns"],
    )
