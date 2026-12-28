"""L1 admission and L2 actions on one observed eight-rank phase frontier.

A frontier starts after its actual incoming dependencies are complete. Each
rank has one bounded, independent work item ending at the same existing join.
Protect ranks with earlier outgoing dependencies instead of assuming slack.
"""

from dataclasses import dataclass
from math import fsum
from itertools import combinations
from .pins import check
from .queue import BOOST
from .physics import Cost, Model, finite


@dataclass(frozen=True)
class Switch:
    entry_ms: float
    exit_ms: float
    incremental_j: float

    def __post_init__(self):
        # Excess measured board energy above the nominal integral, once per
        # vector change. The margins protect time without adding TDP again.
        check(
            all(finite(v) and v >= 15 for v in (self.entry_ms, self.exit_ms))
            and finite(self.incremental_j)
            and self.incremental_j >= 0,
            "measured switch",
        )

    @property
    def window(self):
        return self.entry_ms + self.exit_ms


@dataclass(frozen=True)
class Job:
    model: Model
    work_ms: float
    idle_w: float
    protected: bool = False

    def __post_init__(self):
        check(
            finite(self.work_ms)
            and self.work_ms >= 0
            and finite(self.idle_w)
            and 0 < self.idle_w <= 1100,
            "rank price",
        )
        check(type(self.protected) is bool, "protected flag")

    def active(self, f):
        check(self.work_ms > 0, "no active work")
        return self.model.curve.cost(self.work_ms, f)


@dataclass(frozen=True)
class Action:
    rank: int
    mhz: int
    load_ms: float
    guard_ms: float
    net_j: float
    modeled_j: float
    idle_w: float
    switch_j: float


@dataclass(frozen=True)
class Quote:
    boost: Cost
    targets: tuple
    nominal_j: float
    min_saving_j: float
    actions: tuple
    prices: tuple
    width: int


def frontier(jobs, *, overlap=False):
    check(
        len(jobs) == 8 and all(j.model.curve.rank == i for i, j in enumerate(jobs)),
        "rank identity",
    )
    phases = {j.model.curve.phase for j in jobs}
    check(
        phases == {"decode", "update"} if overlap else len(phases) == 1, "mixed phase"
    )
    active = [j.active(0) if j.work_ms else None for j in jobs]
    check(any(active), "empty frontier")
    t = max(r.ms for r in active if r)
    e = fsum(
        (c.j if c else 0) + j.idle_w * (t - (c.ms if c else 0)) / 1000
        for c, j in zip(active, jobs, strict=True)
    )
    return Cost(t, e), active


def options(jobs, rungs, switch, wall, original):
    # Each rank's clock change is local. Peers running at Boost bound the join.
    choices = []
    for rank, (job, old) in enumerate(zip(jobs, original, strict=True)):
        if not old or job.protected or old.ms >= wall:
            choices.append(())
            continue
        m = job.model
        ready = max(
            (
                v.ms * (1 - jobs[i].model.u_time)
                for i, v in enumerate(original)
                if v and i != rank
            ),
            default=0.0,
        )
        menu = []
        for f in rungs:
            if not m.curve.low <= f < m.curve.boost_mhz:
                continue
            new = job.active(f)
            bound = new.ms * (1 + m.u_time) + switch.window
            # Do not let the controller purchase savings on a critical rank.
            if min(old.ms, new.ms) < 10 * switch.entry_ms or bound > ready:
                continue
            # Gross nominal energy includes the waiting tail of this rank.
            # No credit is taken for reducing idle time on the other ranks.
            old_j = old.j + (wall - old.ms) * job.idle_w / 1000
            # Integrate each changed card along both edges. Remove exactly
            # the displaced idle duration. Every untouched card is still in
            # frontier(). The measured board residual is added once per vector.
            edge_j = switch.window * (old.watts + new.watts) / 2000
            tail_ms = wall - new.ms - switch.window
            check(tail_ms >= -1e-9, "negative tail")
            nominal = new.j + max(0, tail_ms) * job.idle_w / 1000 + edge_j
            safe_saving = old_j - nominal - (old.j + new.j + edge_j) * m.u_energy
            if safe_saving > 0:
                menu.append(
                    Action(
                        rank, f, new.ms, bound, safe_saving, nominal, job.idle_w, edge_j
                    )
                )
        choices.append(tuple(menu))
    return tuple(choices)


def plan(jobs, rungs, charges, *, overlap=False):
    check(
        rungs
        and tuple(rungs) == tuple(sorted(set(rungs)))
        and all(type(f) is int and f > 0 for f in rungs),
        "rungs",
    )
    check(
        charges and all(type(k) is int and 0 < k <= 8 for k in charges), "switch widths"
    )
    boost, old = frontier(jobs, overlap=overlap)
    best = Quote(boost, BOOST, boost.j, 0.0, (), ((),) * 8, 0)
    for width, sw in sorted(charges.items()):
        if sw is None:
            continue
        prices = options(jobs, rungs, sw, boost.ms, old)
        # Since each action leaves its original critical peer unmodified,
        # savings are additive at fixed elapsed time for a fixed switch width.
        by_rank = [max(menu, key=lambda a: (a.net_j, a.mhz)) for menu in prices if menu]
        if len(by_rank) < width:
            continue
        for picked in combinations(by_rank, width):
            saving = fsum(x.net_j for x in picked) - sw.incremental_j
            if saving <= best.min_saving_j:
                continue
            target = list(BOOST)
            gross = boost.j + sw.incremental_j
            for x in picked:
                p = old[x.rank]
                gross += x.modeled_j - p.j - (boost.ms - p.ms) * x.idle_w / 1000
                target[x.rank] = x.mhz
            check(
                max(v.ms for i, v in enumerate(old) if v and not target[i]) == boost.ms,
                "unprotected join",
            )
            check(0 < gross < boost.j, "board cost")
            best = Quote(
                boost, tuple(target), gross, saving, tuple(picked), prices, width
            )
    return best


@dataclass(frozen=True)
class Route:
    assignments: tuple
    jobs: tuple
    resident_bytes: tuple
    transfer_ms: float
    transfer_j: float

    def validate(self, budget):
        check(
            len(self.assignments) == len(self.resident_bytes) == len(budget) == 8,
            "world",
        )
        check(
            sorted(x for r in self.assignments for x in r) == list(range(16)),
            "slot conservation",
        )
        check(
            all(type(x) is int and x >= 0 for x in (*budget, *self.resident_bytes)),
            "memory",
        )
        check(
            all(finite(x) and x >= 0 for x in (self.transfer_ms, self.transfer_j)),
            "transfer",
        )
        check(
            all(
                bool(w) == bool(j.work_ms)
                for w, j in zip(self.assignments, self.jobs, strict=True)
            ),
            "rank workload",
        )
        return all(x <= b for x, b in zip(self.resident_bytes, budget, strict=True))


def choose(native, candidates, budget, rungs, charges):
    """Keep each upstream dispatcher intact. Evaluate feasible L1 choices only."""
    check(native.validate(budget), "infeasible native")

    def quote(r):
        q = plan(r.jobs, rungs, charges)
        return (
            q.boost.ms + r.transfer_ms,
            q.boost.j + r.transfer_j,
            q.nominal_j + r.transfer_j,
            q,
        )

    baseline = quote(native)
    approved = [(baseline, native)]
    trace = []
    for r in candidates:
        check(
            all(
                p.model.train_id == q.model.train_id and p.idle_w == q.idle_w
                for p, q in zip(r.jobs, native.jobs, strict=True)
            ),
            "model or idle drift",
        )
        fits = r.validate(budget)
        if not fits:
            trace.append(dict(eligible=False, reason="memory"))
            continue
        a = quote(r)
        safe = a[0] <= baseline[0] and a[1] <= baseline[1] and a[2] <= baseline[1]
        trace.append(
            dict(
                eligible=safe,
                ms=a[0],
                boost_j=a[1],
                joint_j=a[2],
                assignments=r.assignments,
            )
        )
        if safe:
            approved.append((a, r))
    # Include frequency-sensitive joint pricing under the no-regression mask.
    a, r = min(approved, key=lambda v: (v[0][0] * v[0][2], v[0][0], v[0][1]))
    return r, baseline[3], a[3], trace
