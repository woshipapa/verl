"""veRL V1 actor balancing hook with identical group and padding constraints."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import fsum

from .clocks import ARMS, WAIT_LIMIT_NS
from .meter import Window
from .prices import Prices

SWITCH_NS = 15_000_000
SERVICE_NS = 10 * SWITCH_NS
Layout = tuple[tuple[tuple[int, ...], ...], ...]
Balance = Callable[
    [Sequence[float], Sequence[Sequence[int]], int, int],
    Sequence[Sequence[Sequence[int]]],
]


@dataclass(frozen=True)
class Point:
    """A phase's local guarded duration and incremental energy above idle."""

    mhz: int
    active_ns: int
    guarded_ns: int
    dynamic_j: float
    estimated_power_w: float


@dataclass(frozen=True)
class Plan:
    """Caller dispatches layout[window][rank] through the original role update."""

    layout: Layout
    targets: tuple[tuple[int, ...], ...]
    prices: tuple[tuple[tuple[Point, ...], ...], ...]
    corrections: int

    def submit(self, window: Window, mini_batch: int, actor_rank: int) -> int:
        """Request the phase clock at the worker's usual entry hook."""
        return window.post(f"update-{mini_batch}", self.targets[mini_batch][actor_rank])


def _layout(
    fn: Balance,
    weights: Sequence[float],
    windows: Sequence[Sequence[int]],
    dp: int,
    group: int,
) -> Layout:
    result = tuple(tuple(tuple(ids) for ids in row) for row in fn(weights, windows, dp, group))
    if not result or len(result) != len(windows):
        raise ValueError("window count changed")
    for assigned, ids in zip(result, windows, strict=True):
        if not ids or len(assigned) != dp or len(ids) % (dp * group):
            raise ValueError("unbalanced dispatch")
        if sorted(x for chunk in assigned for x in chunk) != sorted(ids):
            raise ValueError("missing or repeated assignment")
        for chunk in assigned:
            if len(chunk) * dp != len(ids):
                raise ValueError("changed actor mini-batch")
            for j in range(0, len(chunk), group):
                start = chunk[j]
                if start % group or chunk[j : j + group] != tuple(range(start, start + group)):
                    raise ValueError("split trajectory group")
    return result


def _curve(amount: int, prices: Prices, idle_w: float) -> tuple[Point, ...]:
    # Per-rank actor FLOPs at the registered DP width, with one actor per GPU.
    base = prices.estimate("actor", 1, 0, amount)
    curve = []
    for hz in prices.menu("actor", 1):
        q = prices.estimate("actor", 1, hz, amount)
        ns = max(base.duration_ns, q.duration_ns)
        charge = q.power_w * q.duration_ns
        guard = 0
        if hz:
            ns += 2 * SWITCH_NS
            charge += 2 * SWITCH_NS * 700
            guard = base.guard_ns + q.guard_ns
        # Charge idle on other ranks over the complete phase in _score.
        curve.append(
            Point(
                hz,
                q.duration_ns,
                ns + guard,
                (charge - idle_w * (q.duration_ns + 2 * SWITCH_NS * bool(hz))) / 1e9,
                q.power_w,
            )
        )
    return tuple(curve)


def _knee(curve: tuple[Point, ...], limit_ns: int) -> Point:
    base = curve[0]
    if base.active_ns < SERVICE_NS:
        return base
    frontier = [base]
    for p in sorted(curve[1:], key=lambda p: (p.guarded_ns, p.dynamic_j, -p.mhz)):
        if p.active_ns >= SERVICE_NS and p.guarded_ns <= limit_ns and p.dynamic_j < frontier[-1].dynamic_j:
            frontier.append(p)
    if len(frontier) <= 2:
        return frontier[-1]
    # Maximum normalized savings above the chord. Reject a dominated rung.
    last = frontier[-1]
    duration = last.guarded_ns - base.guarded_ns
    saving = base.dynamic_j - last.dynamic_j

    def score(p: Point) -> tuple[float, float, int]:
        excess = (base.dynamic_j - p.dynamic_j) / saving - (p.guarded_ns - base.guarded_ns) / duration
        return excess, -p.dynamic_j, p.mhz

    return max(frontier, key=score)


def _score(layout: Layout, amount: Sequence[int], prices: Prices, idle_w: float) -> tuple[Plan, int, float]:
    rows = []
    targets = []
    dt = corrections = 0
    joules = []
    for assignments in layout:
        curves = tuple(_curve(sum(amount[i] for i in indices), prices, idle_w) for indices in assignments)
        span = max(row[0].active_ns for row in curves)
        dt += span
        chosen = tuple(_knee(row, span) for row in curves)
        corrections += sum(
            (p.active_ns, p.estimated_power_w) != (row[0].active_ns, row[0].estimated_power_w)
            for row in curves
            for p in row[1:]
        )
        rows.append(curves)
        targets.append(tuple(c.mhz for c in chosen))
        joules.append(len(assignments) * idle_w * span / 1e9 + fsum(p.dynamic_j for p in chosen))
    return Plan(layout, tuple(targets), tuple(rows), corrections), dt, fsum(joules)


def dispatch(
    arm: str,
    native_weights: Sequence[float],
    windows: Sequence[Sequence[int]],
    dp: int,
    group_size: int,
    *,
    actor_flops: Sequence[int] = (),
    prices: Prices | None = None,
    idle_w: float = 0,
    balance: Balance | None = None,
) -> Plan:
    """Use exact pre-padded upstream indices. Price only after Native returns.

    Supply the trainer's already calculated weights and retain its shuffle
    seed and padding. Actor FLOPs must be known before the current update.
    """
    if arm not in ARMS or dp not in (8, 16) or group_size <= 0:
        raise ValueError("invalid arm or group geometry")
    if balance is None:
        from verl.utils.tensor.seqlen_balancing import get_window_balanced_layout

        balance = get_window_balanced_layout
    if sorted(x for group in windows for x in group) != list(range(len(native_weights))):
        raise ValueError("missing input or synthetic padding index")
    layout = _layout(balance, native_weights, windows, dp, group_size)
    zero = tuple((0,) * dp for _ in windows)
    if arm == "Native":
        if prices is not None or len(actor_flops):
            raise ValueError("unexpected optimized input for Native")
        return Plan(layout, zero, (), 0)
    if (
        prices is None
        or not 0 < idle_w < 700
        or len(actor_flops) != len(native_weights)
        or any(type(x) is not int or x <= 0 for x in actor_flops)
    ):
        raise ValueError("missing or invalid sparse prices or update work")
    plan, baseline_ns, baseline_j = _score(layout, actor_flops, prices, idle_w)
    if arm == "L2-only":
        return plan
    # All optimized arms deterministically select the same layout. Price the
    # original ordering too, with identical actor granularity and idle charge.
    candidates = [(baseline_ns * baseline_j, 0, plan)]
    for idx, hz in enumerate(prices.menu("actor", 1), 1):
        costs = [prices.estimate("actor", 1, hz, amount).duration_ns for amount in actor_flops]
        candidate = _layout(balance, costs, windows, dp, group_size)
        if candidate == layout:
            continue
        q, t, e = _score(candidate, actor_flops, prices, idle_w)
        if t <= baseline_ns and e <= baseline_j:
            candidates.append((t * e, idx, q))
    best = min(candidates, key=lambda v: (v[0], v[1]))[-1]
    return Plan(best.layout, zero, best.prices, best.corrections) if arm == "L1" else best


@dataclass(frozen=True)
class Sample:
    """Completion record for one rank in an already joined actor mini-batch."""

    ns: int
    executed_mhz: int
    observed: bool
    wait_ns: int


def _adjacent(row: tuple[Point, ...], target: int, wall: int, margin_ns: float) -> int:
    position = next(i for i, p in enumerate(row) if p.mhz == target)
    if position + 1 < len(row):
        before, trial = row[position : position + 2]
        if (
            min(before.active_ns, trial.active_ns) >= SERVICE_NS
            and trial.guarded_ns <= wall
            and trial.dynamic_j < before.dynamic_j
            and trial.guarded_ns - before.active_ns < margin_ns
        ):
            return trial.mhz
    return target


class ActorFeedback:
    """Use prior completed paired inputs only. Never request an extra collective."""

    def __init__(self) -> None:
        self._state: dict[tuple[int, int], tuple[int, float, int, int, bool]] = {}
        self._last = -1
        self._offers: dict[tuple[int, int], int] = {}

    def observe(
        self,
        index: int,
        plan: Plan,
        samples: Sequence[Sequence[Sample]],
        full_ns: int,
        l1_ns: int,
    ) -> tuple[str, ...]:
        """Return feedback decisions after completion of the existing matched pair."""
        if not 10 <= index < 60 or index <= self._last or not plan.prices or min(full_ns, l1_ns) <= 0:
            raise ValueError("unpaired, duplicate or warmup feedback")
        states = {}
        offers = {}
        actions = []
        for j, (batch, targets) in enumerate(zip(samples, plan.targets, strict=True)):
            span = max(p.ns for p in batch)
            for rank, (p, target) in enumerate(zip(batch, targets, strict=True)):
                if p.ns <= 0 or p.wait_ns < 0 or p.executed_mhz not in {v.mhz for v in plan.prices[j][rank]}:
                    raise ValueError("invalid sample or executed target")
                key = j, rank
                slack = (span - p.ns) / span
                prior = self._state.get(key)
                ema = slack
                streak = int(slack > 0.03)
                if (
                    prior
                    and self._last == index - 1
                    and prior[0] == target
                    and not prior[4]
                    and prior[3] == p.executed_mhz
                ):
                    ema = (2 * slack + prior[1]) / 3
                    streak = prior[2] + 1 if min(slack, ema) > 0.03 else 0
                stop = (
                    min(slack, ema) < 0.01
                    or p.ns < SERVICE_NS
                    or p.wait_ns > WAIT_LIMIT_NS
                    or full_ns * 1000 > l1_ns * 1005
                    or (p.executed_mhz and not p.observed)
                )
                if stop:
                    actions.append("rollbacks" if p.executed_mhz else "vetoes")
                elif streak >= 2 and p.executed_mhz == target:
                    hz = _adjacent(plan.prices[j][rank], target, span, min(ema, slack) * span)
                    actions.append("step_downs" if hz != target else "holds")
                    if hz != target:
                        offers[key] = hz
                else:
                    actions.append("holds")
                states[key] = (
                    target,
                    ema,
                    0 if stop else streak,
                    p.executed_mhz,
                    bool(stop),
                )
        self._last = index
        self._state = states
        self._offers = offers
        return tuple(actions)

    def next_plan(self, index: int, static: Plan) -> tuple[Plan, int, int]:
        """Recheck the next input's actual curve, both switches and net joules."""
        if not 10 <= index < 60 or index <= self._last or not static.prices:
            raise ValueError("invalid input or missing curves")
        if self._last < 0 or index != self._last + 1:
            return static, 0, 0
        result = []
        downs = rewrites = 0
        for j, (curves, targets) in enumerate(zip(static.prices, static.targets, strict=True)):
            choices = list(targets)
            wall = max(row[0].active_ns for row in curves)
            for k, (row, target) in enumerate(zip(curves, targets, strict=True)):
                previous = self._state.get((j, k))
                if previous is None:
                    continue
                former, ema, streak, executed, stop = previous
                if stop:
                    choices[k] = 0
                elif former == target and executed == target and streak >= 2 and ema > 0.03:
                    hz = _adjacent(row, target, wall, ema * wall)
                    if self._offers.get((j, k)) == hz and hz != target:
                        choices[k] = hz
                        downs += 1
                rewrites += int(choices[k] != target)
            result.append(tuple(choices))
        return (
            Plan(static.layout, tuple(result), static.prices, static.corrections),
            downs,
            rewrites,
        )
