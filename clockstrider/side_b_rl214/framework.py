"""Five-arm routing policy. The release call accepts visible prompts only.

All checkpoint, memory, timing and CUDA work belongs to the caller. The
scheduling interface deliberately has no field for future completion lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from .native import native, native_pool, place
from .pins import check, digest
from .policy import Job, Route, choose, plan
from .queue import BOOST, RANKS

BASE, L1, ONLY, OPEN, FULL = ARMS = (
    "Native",
    "L1",
    "L2-only",
    "L1+L2-open",
    "L1+L2-full",
)


def order(index):
    check(type(index) is int and 0 <= index < 60, "10+50")
    row = tuple(ARMS[(index // 2 + i) % 5] for i in (0, 1, 4, 2, 3))
    return row[::-1] if index % 2 else row


@dataclass(frozen=True)
class Limits:
    budget_bytes: tuple
    fixed_bytes: tuple
    kv_bytes_per_token: int
    context: int

    def validate(self):
        check(len(self.budget_bytes) == len(self.fixed_bytes) == 8, "world")
        check(
            all(
                type(k) is int and k > 0
                for k in (
                    *self.budget_bytes,
                    *self.fixed_bytes,
                    self.kv_bytes_per_token,
                    self.context,
                )
            ),
            "memory budget",
        )

    def reserve(self, layout):
        self.validate()
        return tuple(
            self.fixed_bytes[i]
            + len(layout[i]) * self.context * self.kv_bytes_per_token
            for i in RANKS
        )


@dataclass(frozen=True)
class Physical:
    model_by_rank: tuple
    idle_w: tuple
    switches: dict
    rungs: tuple

    def __post_init__(self):
        check(len(self.model_by_rank) == len(self.idle_w) == 8, "per-device models")


@dataclass(frozen=True)
class Selection:
    index: int
    arm: str
    layout: tuple
    baseline: tuple
    costs: object
    static: tuple
    targets: tuple
    key: str
    route_proof: dict
    variants: tuple
    frequency_fit_rows: int


def select(
    kind,
    root,
    ids,
    handles,
    limits,
    index,
    arm,
    *,
    fit=None,
    estimate=None,
    feedback=None,
):
    """Run the upstream router on each eligible admission pool.

    estimate(layout, prefix_lengths) returns eight physical work coordinates
    in milliseconds and the separately calibrated transfer time and joules.
    Host code must use a frozen prefix-only function. Route construction and
    estimates for optimized arms run inside the same gross timing boundary.
    """
    check(arm in ARMS and arm in order(index), "arm identity")
    check((arm == FULL) == (feedback is not None), "feedback arm")
    check(
        len(ids) == 16 and all(0 < len(p) < limits.context for p in ids),
        "request shape",
    )
    lengths = tuple(map(len, ids))
    original, proof = native(kind, root, ids, handles)
    check(
        all(
            a <= b
            for a, b in zip(limits.reserve(original), limits.budget_bytes, strict=True)
        ),
        "native memory",
    )

    def key(layout):
        return digest(
            [kind, layout, lengths, limits.context, limits.kv_bytes_per_token]
        )

    if arm == BASE:
        check(fit is estimate is None, "reference cannot receive optimized inputs")
        return Selection(
            index,
            arm,
            original,
            original,
            None,
            BOOST,
            BOOST,
            key(original),
            proof,
            (),
            0,
        )
    check(callable(estimate) and isinstance(fit, Physical), "calibrated model")

    def route(layout):
        work, comm_ms, comm_j = estimate(layout, lengths)
        check(len(work) == 8, "work partition")
        jobs = tuple(Job(fit.model_by_rank[i], work[i], fit.idle_w[i]) for i in RANKS)
        return Route(layout, jobs, limits.reserve(layout), comm_ms, comm_j)

    n = route(original)
    check(n.validate(limits.budget_bytes), "native envelope")
    variants = ()
    if arm == ONLY:
        chosen = n
        price = plan(n.jobs, fit.rungs, fit.switches)
    else:
        # The four actor ranks stay fixed. No candidate changes the native
        # actor checkpointing scheme or shrinks the shared KV allowance.
        pools = set()
        layouts = {}
        for width in (2, 4):
            for pool in combinations(range(4), width):
                if pool == native_pool(kind):
                    continue
                cand, meta = place(kind, root, ids, handles, pool)
                check(meta["commit"] == proof["commit"], "mixed upstream route")
                if cand != original and cand not in layouts:
                    layouts[cand] = meta
                    pools.add(cand)
        chosen, _, price, trace = choose(
            n,
            [route(x) for x in sorted(pools)],
            limits.budget_bytes,
            fit.rungs,
            fit.switches,
        )
        variants = tuple(trace)
        if chosen.assignments != original:
            proof = layouts[chosen.assignments]
    static = price.targets if arm != L1 else BOOST
    signature = key(chosen.assignments)
    targets = (
        feedback.before(index, signature, price).applied_request
        if arm == FULL
        else static
    )
    check(arm != ONLY or chosen.assignments == original, "L2-only changed placement")
    check(arm != L1 or targets == BOOST, "L1 target leak")
    return Selection(
        index,
        arm,
        chosen.assignments,
        original,
        price,
        static,
        targets,
        signature,
        proof,
        variants,
        sum(m.locked_count for m in fit.model_by_rank),
    )


def visit(index, arm, key):
    # A recurring prefix shares EMA state. Physical operations never share IDs.
    check(arm in order(index), "visit index")
    return f"{index:02d}/{arm}/{key}"


def start_phase(queue, s):
    """Dispatch once at the existing frontier. No explicit GPU operations."""
    if s.arm in (BASE, L1):
        check(s.static == s.targets == BOOST, "Boost-only arm")
        return ()
    return queue.submit(
        visit(s.index, s.arm, s.key),
        dict(enumerate(s.targets)),
        critical=tuple(i for i in RANKS if not s.targets[i]),
    )


def retire(queue, s):
    """Request the reset in advance of the real dependency, including on veto."""
    if s.arm in (BASE, L1):
        return ()
    return queue.submit(visit(s.index, s.arm, s.key) + "/exit", {}, critical=RANKS)
