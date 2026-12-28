"""Counterfactual transitions from one visible rollout frontier.

This sparse forecast assumes one token per active slot per decode tick. A
clock decision never gets the future answer length. One conditional estimate
per slot is shared by all thresholds to avoid changing work in the search.
"""

from dataclasses import asdict, dataclass
from .pins import check, digest
from .transition import Layout, Prior, Tail, destinations


def positions(n, k):
    """Number of KV positions read by k more decode steps."""
    return n * k + k * (k - 1) // 2


@dataclass(frozen=True)
class Estimate:
    slot: int
    prefix: int
    seen: int
    tokens: int


@dataclass(frozen=True)
class Frozen:
    entries: tuple
    context: int
    prior_id: str

    def demand(self, length, seen, capacity, *, slot):
        check(capacity == self.context, "context drift")
        (est,) = tuple(q for q in self.entries if q.slot == slot)
        check(
            est.prefix == length and est.seen <= seen < est.seen + est.tokens,
            "slot drift",
        )
        return est.seen + est.tokens - seen


@dataclass(frozen=True)
class Frontier:
    layout: Layout
    estimates: Frozen
    groups: tuple
    units: int
    total_bytes: int
    work_id: str


def freeze(layout, prior, groups):
    """All prompts are admitted, all slots live and at least one token seen."""
    layout.check()
    check(type(prior) is Prior and type(groups) is tuple and groups, "initial frontier")
    check(len({g.key for g in groups}) == len(groups), "prompt identity")
    series = []
    total = 0
    counts = [0] * 8
    for g in groups:
        check(
            type(g) is Tail
            and type(g.live) is tuple
            and len({x[1] for x in g.live}) == 1,
            "group",
        )
        # Validate slot numbers, observed lengths, context and bytes.
        _, load = g.evaluate(
            prior, layout.context, layout.kv_bytes_per_token, layout.page_tokens
        )
        total += load
        for j in layout.ranks(g.owner):
            counts[j] += len(g.live)
            check(
                counts[j] <= layout.max_sequences
                and counts[j]
                * layout.padded
                * layout.kv_bytes_per_token
                // layout.rollout_tp
                <= layout.free_bytes[j],
                "initial capacity",
            )
        for slot, n, k in g.live:
            series.append(Estimate(slot, n, k, prior.demand(n, k, layout.context)))
    check(len({e.slot for e in series}) == len(series), "duplicate live slot")
    estimates = Frozen(tuple(series), layout.context, prior.calibration_id)
    work_id = digest([asdict(layout), asdict(estimates), [asdict(g) for g in groups]])
    return Frontier(
        layout,
        estimates,
        groups,
        len(groups) if layout.kind == "rp" else len(series),
        total,
        work_id,
    )


@dataclass(frozen=True)
class Projected:
    threshold: int
    done: int
    ticks: int
    remaining: tuple
    complete: tuple
    before_bytes: tuple
    pending_bytes: int
    work_id: str


def project(view, threshold):
    """RP counts whole prompts. RLinf counts individual rollout tasks."""
    check(type(threshold) is int and 0 < threshold < view.units, "threshold")
    q = view.estimates
    layout = view.layout
    demand = {e.slot: e.tokens for e in q.entries}
    finishing = (
        [max(demand[x[0]] for x in g.live) for g in view.groups]
        if layout.kind == "rp"
        else list(demand.values())
    )
    ticks = sorted(finishing)[threshold - 1]
    pending = []
    done = []
    full = [0] * 8
    rest = 0
    for g in view.groups:
        live = []
        for slot, n, seen in g.live:
            k = min(ticks, demand[slot])
            work = positions(n + seen, k) * layout.kv_bytes_per_token
            for i in layout.ranks(g.owner):
                full[i] += work // layout.rollout_tp
            if k < demand[slot]:
                live.append((slot, n, seen + k))
        if live:
            p = Tail(g.key, g.owner, tuple(live))
            rest += p.evaluate(
                q, layout.context, layout.kv_bytes_per_token, layout.page_tokens
            )[1]
            pending.append(p)
        else:
            done.append(g.key)
    check(sum(full) + rest == view.total_bytes, "forecast KV work changed")
    # A tie can complete the batch or leave no fully scored group for GRPO.
    if not pending or not done:
        return None
    return Projected(
        threshold,
        sum(x <= ticks for x in finishing),
        ticks,
        tuple(pending),
        tuple(done),
        tuple(full),
        rest,
        view.work_id,
    )


def split_at(view, point, width, *, native=None):
    check(point == project(view, point.threshold), "unbound projection")
    s = destinations(
        view.layout,
        view.estimates,
        point.remaining,
        width,
        point.threshold,
        view.units,
        native=native,
    )
    if s is not None:
        check(sum(s.load_bytes) == point.pending_bytes, "tail work changed")
    return s


def revalidate(view, point, choice, prior, observed, *, native=None):
    """At the real threshold recompute using current prefixes. No forecasts are executed.

    The scheduler supplies the complete current live set at an existing frontier.
    A drift in the discrete action invalidates its clock plan. Even a matching
    assignment needs fresh timing and net-joule checks on the returned split.
    """
    check(
        type(prior) is Prior and prior.calibration_id == view.estimates.prior_id,
        "prior drift",
    )
    check(
        choice == split_at(view, point, choice.rollout_gpus, native=native),
        "choice drift",
    )
    check(type(observed) is tuple and observed, "empty transition")
    live = {g.key: g for g in view.groups}
    slots = 0
    for g in observed:
        check(
            type(g) is Tail and g.key in live and live[g.key].owner == g.owner,
            "wrong group owner",
        )
        src = {slot: (n, k) for slot, n, k in live[g.key].live}
        for slot, n, k in g.live:
            check(
                slot in src and src[slot][0] == n and src[slot][1] <= k, "prefix drift"
            )
            slots += 1
    done = view.units - (len(observed) if view.layout.kind == "rp" else slots)
    check(done >= point.threshold and len(observed) < len(live), "premature transition")
    current = destinations(
        view.layout,
        prior,
        observed,
        choice.rollout_gpus,
        done,
        view.units,
        native=native,
    )
    return current, bool(
        current
        and observed == point.remaining
        and current.location == choice.location
        and current.moved == choice.moved
        and current.load_bytes == choice.load_bytes
        and done == point.done
    )
