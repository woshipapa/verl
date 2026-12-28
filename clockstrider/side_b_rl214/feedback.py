"""L2 consumes only the already-collected phase summary of a completed step."""

from dataclasses import dataclass
from math import fsum, isclose
from .pins import check
from .physics import finite
from .queue import BOOST, RANKS


@dataclass(frozen=True)
class Observed:
    wall_ms: float
    peer_ms: float
    busy_ms: float
    wait_ms: float
    rank_j: float
    board_j: float
    achieved: bool
    critical: bool

    def validate(self):
        check(
            all(
                finite(x) and x > 0
                for x in (self.wall_ms, self.busy_ms, self.rank_j, self.board_j)
            )
            and all(finite(x) and x >= 0 for x in (self.peer_ms, self.wait_ms)),
            "positive observed summary",
        )
        check(
            max(self.peer_ms, self.busy_ms) <= self.wall_ms
            and self.rank_j <= self.board_j
            and type(self.achieved) is type(self.critical) is bool,
            "summary mismatch",
        )


@dataclass(frozen=True)
class Decision:
    context: tuple
    static: tuple
    applied_request: tuple
    reasons: tuple
    vetoes: tuple
    candidate_saving_j: float | None
    approved_saving_j: float
    measured: bool
    index: int


class Feedback:
    """One controller per Full arm. A fresh epoch is required after warmup."""

    def __init__(self, rungs, charges, idle_w):
        self.rungs = tuple(rungs)
        check(
            self.rungs
            and tuple(sorted(set(self.rungs))) == self.rungs
            and all(type(m) is int and m > 0 for m in self.rungs),
            "feedback band",
        )
        self.charges = dict(charges)
        check(
            len(idle_w) == 8 and all(finite(w) and 0 < w <= 1100 for w in idle_w),
            "whole-board idle W",
        )
        self.idle = tuple(idle_w)
        self._state = {}
        self._last = {}
        self._pending = None
        self._measured = False
        self.events = []

    def begin_measured(self):
        check(not self._measured and self._pending is None, "invalid feedback boundary")
        self._state.clear()
        self._last.clear()
        self._measured = True

    def before(self, index, phase_key, quote):
        check(self._pending is None, "unclosed phase")
        check(
            type(index) is int and 0 <= index < 60 and self._measured == (index >= 10),
            "measurement boundary",
        )
        check(
            isinstance(phase_key, str) and phase_key, "frozen prefix and placement key"
        )
        check(
            len(quote.targets) == 8
            and sum(f > 0 for f in quote.targets) == quote.width,
            "vector width",
        )
        # A prespecified placement and prefix bucket may recur. Prices are
        # rechecked on every occurrence against the current visible state.
        key = (phase_key, quote.targets)
        check(index > self._last.get(key, -1), "repeated or out-of-order frontier")
        self._last[key] = index
        targets = list(quote.targets)
        reasons = ["boost"] * 8
        vetoes = [""] * 8
        for i in RANKS:
            if not targets[i]:
                continue
            f = targets[i]
            check(f in self.rungs, "approved rung")
            state = self._state.get((key, i))
            prices = {z.mhz: z for z in quote.prices[i]}
            check(f in prices and prices[f].idle_w == self.idle[i], "offer identity")
            if state and state["veto"]:
                targets[i] = 0
                reasons[i] = "rollback"
            elif state and state["next"] != f:
                if state["next"] not in prices:
                    vetoes[i] = "expired_offer"
                    reasons[i] = "hold"
                    continue
                lower = prices[state["next"]]
                extra_ms = max(0.0, lower.guard_ms - prices[f].load_ms)
                if (
                    state["margin"] >= extra_ms
                    and state["net_j"] > 0
                    and lower.net_j > 0
                ):
                    targets[i] = lower.mhz
                    reasons[i] = "step_down"
                else:
                    vetoes[i] = "expired_margin"
                    reasons[i] = "hold"
            else:
                reasons[i] = "hold"

        def saving(vector):
            width = sum(v > 0 for v in vector)
            if not width:
                return 0.0
            sw = self.charges.get(width)
            old = self.charges.get(quote.width)
            # Offers already include each rank's gross entry and exit integral
            # and the training-only uncertainty. Shorter edges cannot be
            # assumed cheaper if idle power exceeds the active edge average.
            # Keep a conservative bound, or fall back to Boost.
            if (
                sw is None
                or old is None
                or sw.entry_ms > old.entry_ms
                or sw.exit_ms > old.exit_ms
            ):
                return None
            rows = []
            for rank, freq in enumerate(vector):
                if not freq:
                    continue
                offers = [z for z in quote.prices[rank] if z.mhz == freq]
                check(len(offers) == 1, "ambiguous quote")
                z = offers[0]
                check(
                    z.rank == rank
                    and z.idle_w == self.idle[rank]
                    and finite(z.net_j)
                    and z.net_j > 0
                    and z.guard_ms <= quote.boost.ms,
                    "unsafe quoted action",
                )
                # Pay for any added idle tail. Take no refund on either edge.
                rows.append(z.net_j - (old.window - sw.window) * z.idle_w / 1000)
            return fsum(rows) - sw.incremental_j

        original = saving(quote.targets)
        check(
            original is not None
            and isclose(original, quote.min_saving_j, abs_tol=1e-10)
            and (not quote.width or original > 0),
            "static price",
        )
        candidate = approved = saving(targets)
        if any(targets) and (candidate is None or candidate <= 0):
            # Never restore a vetoed rank just to keep the old width.
            if "rollback" in reasons:
                for i, f in enumerate(targets):
                    if f:
                        vetoes[i] = "board_budget"
                        reasons[i] = "rollback"
                targets = list(BOOST)
                approved = 0.0
            else:
                for i, r in enumerate(reasons):
                    if r == "step_down":
                        reasons[i] = "hold"
                        vetoes[i] = "board_budget"
                targets = list(quote.targets)
                approved = original
        check(not any(targets) or approved > 0, "rewrite loses board energy")
        self._pending = Decision(
            key,
            quote.targets,
            tuple(targets),
            tuple(reasons),
            tuple(vetoes),
            candidate,
            approved,
            self._measured,
            index,
        )
        self._quote = quote
        return self._pending

    def after(self, summary):
        d = self._pending
        check(
            d is not None and set(summary) == {i for i, f in enumerate(d.static) if f},
            "feedback identities",
        )
        if summary:
            check(
                len({(v.board_j, v.wall_ms) for v in summary.values()}) == 1,
                "shared endpoint",
            )
        q = self._quote
        records = []
        for i, o in summary.items():
            o.validate()
            m = d.applied_request[i]
            base = d.static[i]
            prices = {a.mhz: a for a in q.prices[i]}
            state_key = (d.context, i)
            prev = self._state.get(state_key, {})
            slack = o.peer_ms - o.busy_ms
            bound = self.charges[q.width].exit_ms
            why = ""
            if m:
                if not o.achieved:
                    why = "unobserved"
                elif o.wait_ms > 4:
                    why = "wait_spike"
                elif o.critical or slack < bound:
                    why = "critical"
                elif o.wall_ms >= 1.005 * q.boost.ms:
                    why = "time_overrun"
                elif o.board_j >= q.boost.j:
                    why = "board_loss"
            # A rollback is a one-visit Boost check. Clear the veto only on
            # a fresh observation with sufficient headroom and normal wait.
            elif (
                o.wait_ms > 4
                or o.critical
                or slack < bound
                or o.wall_ms >= 1.005 * q.boost.ms
            ):
                why = "still_unsafe"
            ordinal = self.rungs.index(base)
            lower = self.rungs[ordinal - 1] if ordinal else None
            allow = False
            net_j = 0.0
            extra = 0.0
            if not why and m == base and lower in prices:
                c = prices[lower]
                extra = max(0.0, c.guard_ms - o.busy_ms)
                stretch = max(0.0, extra - slack)
                # Reprice the observed incumbent at the peer wall and debit
                # all waiting cards if a lower clock would prolong the join.
                predicted = c.modeled_j + (o.wall_ms - q.boost.ms) * self.idle[i] / 1000
                net_j = o.rank_j - predicted - stretch * sum(self.idle) / 1000
                allow = stretch == 0 and net_j > 0 and c.net_j > 0

            def ema(name, v):
                return (
                    v
                    if name not in prev or not m or m != prev.get("at")
                    else (prev[name] + 2 * v) / 3
                )

            margin = ema("margin", slack)
            net = ema("net_j", net_j)
            streak = (
                1 + prev.get("streak", 0)
                if allow and net > 0 and margin >= extra
                else 0
            )
            target = lower if streak >= 2 else base
            self._state[state_key] = dict(
                next=target,
                at=m,
                margin=margin,
                net_j=net,
                streak=streak,
                veto=bool(why),
            )
            # A command and feedback on its outcome are distinct. A
            # step-down can trigger a veto for the next visit.
            rollback = d.reasons[i] == "rollback"
            veto = bool(why or d.vetoes[i])
            if rollback:
                category = "rollbacks"
            elif d.reasons[i] == "step_down":
                category = "step_downs"
            elif veto:
                category = "vetoes"
            else:
                category = "holds"
            records.append(
                dict(
                    index=d.index,
                    phase=d.context[0],
                    rank=i,
                    static=base,
                    requested=m,
                    measured=d.measured,
                    action=d.reasons[i],
                    category=category,
                    reason=why,
                    price_veto=d.vetoes[i],
                    veto=veto,
                    rollback=rollback,
                    candidate_board_saving_j=d.candidate_saving_j,
                    approved_board_saving_j=d.approved_saving_j,
                    observed=o.achieved,
                    margin_ms=slack,
                    ema_margin_ms=margin,
                    ema_net_j=net,
                    next_mhz=0 if why else target,
                    streak=streak,
                )
            )
        self._pending = None
        self.events.extend(records)
        return records
