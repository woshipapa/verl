"""Forecast and price a rollout-to-training transition in L1.

The native scheduler runs independently. These functions take only the
continuations visible at a frontier, or forecasts made from training lengths.
A request never contains the measured length of its unseen suffix.
"""

from dataclasses import dataclass, asdict
from math import ceil
from statistics import mean
from .physics import Cost, finite
from .pins import check, digest
from .policy import plan
from .queue import RANKS


@dataclass(frozen=True)
class Prior:
    """Length estimates fitted on disjoint completed training sequences."""

    ends: tuple
    samples: tuple
    calibration_id: str

    def __post_init__(self):
        check(
            0 < len(self.ends) <= 8
            and len(self.samples) == len(self.ends)
            and tuple(sorted(set(self.ends))) == self.ends,
            "frozen buckets",
        )
        check(
            all(type(e) is int and e > 0 for e in self.ends)
            and all(
                len(s) >= 2 and all(type(x) is int and x > 0 for x in s)
                for s in self.samples
            ),
            "length distribution",
        )
        check(
            digest([self.ends, self.samples]) == self.calibration_id,
            "training identity",
        )

    def demand(self, length, seen, capacity, *, slot=None):
        check(
            all(type(v) is int for v in (length, seen, capacity))
            and 0 < length <= self.ends[-1]
            and 0 <= seen < capacity - length,
            "visible context",
        )
        i = next(j for j, v in enumerate(self.ends) if v >= length)
        survivors = [
            min(capacity - length, v) - seen for v in self.samples[i] if v > seen
        ]
        # An out-of-support observation cannot authorize a transition.
        check(len(survivors) >= 2, "insufficient conditional length support")
        return ceil(mean(survivors))


@dataclass(frozen=True)
class Tail:
    """One indivisible continuation group at a tensor-parallel instance."""

    key: int
    owner: int
    live: tuple  # (slot, prompt length, observed generated length)

    def evaluate(self, prior, context, kv_bytes, page_tokens=16):
        check(
            type(self.key) is int
            and self.key >= 0
            and type(self.owner) is int
            and self.owner >= 0
            and self.live,
            "live group",
        )
        check(type(kv_bytes) is int and kv_bytes > 0, "KV bytes")
        cached = traffic = 0
        for slot, prefix, seen in self.live:
            check(type(slot) is int and slot >= 0, "slot")
            r = prior.demand(prefix, seen, context, slot=slot)
            n = prefix + seen
            check(
                type(page_tokens) is int and page_tokens > 0 and seen >= 1,
                "post-decode transfer only",
            )
            # Per sequence. Unfilled KV pages still cross the link.
            cached += ((n - 1 + page_tokens - 1) // page_tokens) * page_tokens
            traffic += n * r + r * (r - 1) // 2
        return cached * kv_bytes, traffic * kv_bytes


@dataclass(frozen=True)
class Layout:
    kind: str
    rollout_tp: int
    actor_mp: int
    valid_actor_dp: tuple
    context: int
    kv_bytes_per_token: int
    # Per-device *available* rollout bytes after weights and reserve.
    free_bytes: tuple
    max_sequences: int
    page_tokens: int = 16
    echo: bool = True

    @property
    def padded(self):
        return (
            (self.context + self.page_tokens - 1) // self.page_tokens
        ) * self.page_tokens

    def check(self):
        check(
            self.kind in ("rp", "rlinf") and type(self.echo) is bool,
            "transition framework",
        )
        check(
            all(
                type(n) is int and n > 0
                for n in (
                    self.rollout_tp,
                    self.actor_mp,
                    self.context,
                    self.page_tokens,
                    self.kv_bytes_per_token,
                    *self.valid_actor_dp,
                    *self.free_bytes,
                    self.max_sequences,
                )
            ),
            "positive capacities",
        )
        check(
            len(self.free_bytes) == 8
            and self.valid_actor_dp == tuple(sorted(set(self.valid_actor_dp)))
            and self.valid_actor_dp,
            "capacity keys",
        )
        check(
            8 % self.rollout_tp == 0
            and 8 % self.actor_mp == 0
            and self.kv_bytes_per_token % self.rollout_tp == 0,
            "TP alignment",
        )
        check(max(self.valid_actor_dp) * self.actor_mp <= 8, "actor size")

    def instances(self, rollout_gpus):
        self.check()
        check(
            type(rollout_gpus) is int
            and 0 < rollout_gpus < 8
            and rollout_gpus % self.rollout_tp == 0,
            "rollout TP",
        )
        check(
            8 - rollout_gpus in [n * self.actor_mp for n in self.valid_actor_dp],
            "invalid actor DP",
        )
        count = rollout_gpus // self.rollout_tp
        world = 8 // self.rollout_tp
        lo = 0 if self.kind == "rp" else world - count
        return tuple(range(lo, lo + count))

    def ranks(self, i):
        tp = self.rollout_tp
        check(type(i) is int and 0 <= i < 8 // tp, "instance")
        return tuple(range(i * tp, (i + 1) * tp))


@dataclass(frozen=True)
class Split:
    finished: int
    total: int
    rollout_gpus: int
    location: tuple
    moved: tuple
    payload_bytes: int
    transfer_bytes: int
    load_bytes: tuple
    reserve_bytes: tuple

    @property
    def rho(self):
        return self.finished / self.total


def destinations(layout, prior, groups, rollout_gpus, finished, total, *, native=None):
    """Only displaced groups move. Capacity uses full contexts, never a mean."""
    survivors = layout.instances(rollout_gpus)
    check(
        type(finished) is type(total) is int and 0 < finished < total and groups,
        "nontrivial threshold",
    )
    check(len({g.key for g in groups}) == len(groups), "duplicate group")
    slots = [z[0] for g in groups for z in g.live]
    check(len(slots) == len(set(slots)), "replayed live slot")
    if native is not None:
        check(set(native) == {g.key for g in groups}, "native coverage")
    work = {
        g.key: g.evaluate(
            prior, layout.context, layout.kv_bytes_per_token, layout.page_tokens
        )
        for g in groups
    }
    assigned = {}
    load = [0] * 8
    reserve = [0] * 8
    size = [0] * 8
    moved = []
    waiting = []

    def can_fit(g, i):
        mem = layout.padded * layout.kv_bytes_per_token // layout.rollout_tp
        return all(
            size[j] + len(g.live) <= layout.max_sequences
            and reserve[j] + len(g.live) * mem <= layout.free_bytes[j]
            for j in layout.ranks(i)
        )

    def book(g, i):
        assigned[g.key] = i
        for j in layout.ranks(i):
            size[j] += len(g.live)
            reserve[j] += (
                len(g.live)
                * layout.padded
                * layout.kv_bytes_per_token
                // layout.rollout_tp
            )
            load[j] += work[g.key][1] // layout.rollout_tp

    for g in groups:
        layout.ranks(g.owner)
        if g.owner in survivors:
            check(
                native is None or native[g.key] == g.owner,
                "native moved resident group",
            )
            if not can_fit(g, g.owner):
                return None
            book(g, g.owner)
        else:
            waiting.append(g)
    if native is None:
        waiting.sort(key=lambda g: (-work[g.key][1], g.key))
    for g in waiting:
        if native is not None:
            target = native[g.key]
            check(target in survivors, "inactive native destination")
            if not can_fit(g, target):
                return None
        else:
            available = [i for i in survivors if can_fit(g, i)]
            if not available:
                return None
            target = min(
                available, key=lambda i: (max(load[j] for j in layout.ranks(i)), i)
            )
        book(g, target)
        moved.append((g.key, g.owner, target, work[g.key][0]))
    check(
        sum(load) == sum(v[1] for v in work.values()) and len(assigned) == len(groups),
        "KV conservation",
    )
    return Split(
        finished,
        total,
        rollout_gpus,
        tuple(sorted(assigned.items())),
        tuple(moved),
        sum(m[-1] for m in moved),
        sum(m[-1] for m in moved) * (2 if layout.echo else 1),
        tuple(load),
        tuple(reserve),
    )


@dataclass(frozen=True)
class Migration:
    """Measured whole-board incremental transfer coefficients.

    GB counts full logical wire bytes including the verification echo.
    Coefficients must be computed from an independently admitted training
    panel. Transfer is charged serially, with no credit for speculative overlap.
    """

    setup_ms: float
    ms_per_gb: float
    handoff_ms: float
    residual_w: float
    calibration_id: str

    def charge(self, s, watts):
        check(len(watts) == 8 and all(finite(w) and w > 0 for w in watts), "idle board")
        check(
            all(
                finite(v) and v >= 0
                for v in (
                    self.setup_ms,
                    self.ms_per_gb,
                    self.handoff_ms,
                    self.residual_w,
                )
            )
            and self.ms_per_gb > 0
            and self.handoff_ms > 0
            and len(self.calibration_id) == 64,
            "transfer calibration",
        )
        if not s.moved:
            return 0.0, 0.0
        ms = (
            self.setup_ms
            + self.handoff_ms * len(s.moved)
            + self.ms_per_gb * s.transfer_bytes / 1e9
        )
        return ms, ms * (sum(watts) + self.residual_w) / 1e3


@dataclass(frozen=True)
class Forecast:
    full: tuple
    overlap: tuple
    final: tuple
    # No deferred, unpriced reload or synchronization boundary.
    repack: Cost
    synchronize: Cost
    work_id: str


@dataclass(frozen=True)
class Price:
    split: Split
    full: object
    overlap: object
    final: object
    transfer_ms: float
    transfer_j: float
    boost: Cost
    joint: Cost
    work_id: str
    calibration_id: str

    def vectors(self, layout):
        rollout = {
            j
            for g in layout.instances(self.split.rollout_gpus)
            for j in layout.ranks(g)
        }
        o = self.overlap.targets
        return dict(
            full_roll=self.full.targets,
            tail_roll=tuple(o[i] if i in rollout else 0 for i in RANKS),
            early_train=tuple(o[i] if i not in rollout else 0 for i in RANKS),
            final_train=self.final.targets,
        )


def price(layout, split, timing, migration, rungs, switches):
    """The two overlapping branches share one physical join and idle integral."""
    check(
        isinstance(timing, Forecast) and len(timing.work_id) == 64,
        "forecast work identity",
    )
    survivors = layout.instances(split.rollout_gpus)
    rollout = {j for k in survivors for j in layout.ranks(k)}
    for name, stage in (
        ("full", timing.full),
        ("overlap", timing.overlap),
        ("final", timing.final),
    ):
        check(len(stage) == 8 and any(z.work_ms for z in stage), "frontier")
        for i, job in enumerate(stage):
            expected = (
                "decode"
                if name == "full" or (name == "overlap" and i in rollout)
                else "update"
            )
            check(
                job.model.curve.phase == expected
                and job.model.curve.rank == i
                and job.model.locked_count > 0,
                "phase/rank model",
            )
            check(job.idle_w == timing.full[i].idle_w, "idle drift")
            if name == "overlap":
                parent = timing.full[i] if i in rollout else timing.final[i]
                check(job.model == parent.model, "different parameters at overlap")
            if name == "overlap" and i in rollout:
                check(
                    bool(split.load_bytes[i]) == bool(job.work_ms),
                    "missing decode work",
                )
    check(
        any(timing.overlap[i].work_ms for i in RANKS if i not in rollout),
        "no early work",
    )
    idle = [z.idle_w for z in timing.full]
    ms, j = migration.charge(split, idle)
    phases = tuple(
        plan(stage, rungs, switches, overlap=(n == 1))
        for n, stage in enumerate((timing.full, timing.overlap, timing.final))
    )
    t = timing.repack.ms + timing.synchronize.ms + ms + sum(q.boost.ms for q in phases)
    other = timing.repack.j + timing.synchronize.j + j
    gold = Cost(t, other + sum(q.boost.j for q in phases))
    joint = Cost(t, other + sum(q.nominal_j for q in phases))
    check(joint.j <= gold.j, "unprofitable candidate")
    # Bind all phase fits, even those for ranks that happened to be idle.
    calibration = digest(
        [
            asdict(migration),
            [asdict(z.model) for z in timing.full],
            [asdict(z.model) for z in timing.final],
            idle,
            rungs,
            [[w, asdict(s) if s else None] for w, s in sorted(switches.items())],
        ]
    )
    return Price(split, *phases, ms, j, gold, joint, timing.work_id, calibration)


def optimize(layout, prior, projections, native, forecast, migration, rungs, switches):
    """Select threshold, resources and clocks from one visible prefix.

    projections maps candidate numbers of completed prompts to *predicted*
    unfinished groups. Revalidate all destinations on the actual frontier.
    native is the projected count-based route before any optimization.
    """
    check(isinstance(native, Split) and callable(forecast), "native counterfactual")
    check(native.finished in projections, "no native threshold")

    def quote(s):
        return price(layout, s, forecast(s), migration, rungs, switches)

    recalculated = destinations(
        layout,
        prior,
        projections[native.finished],
        native.rollout_gpus,
        native.finished,
        native.total,
        native=dict(native.location),
    )
    check(native == recalculated, "native projection has changed")
    baseline = quote(native)
    pool = [baseline]
    trail = []
    for n, groups in sorted(projections.items()):
        for dp in layout.valid_actor_dp:
            width = 8 - dp * layout.actor_mp
            if not 0 < width < 8 or width % layout.rollout_tp:
                continue
            candidate = destinations(layout, prior, groups, width, n, native.total)
            if candidate is None:
                trail.append((n, width, "capacity"))
                continue
            if candidate == native:
                continue
            v = quote(candidate)
            check(v.work_id == baseline.work_id, "work changed")
            # Require identical trained model assignments by device and role,
            # regardless of which half that device occupies in the overlap.
            check(v.calibration_id == baseline.calibration_id, "fit mismatch")
            good = (
                v.boost.ms <= baseline.boost.ms
                and v.boost.j <= baseline.boost.j
                and v.joint.j <= baseline.joint.j
            )
            trail.append((n, width, "eligible" if good else "dominated"))
            if good:
                pool.append(v)
    best = min(pool, key=lambda v: (v.joint.j * v.joint.ms, v.boost.ms, v.boost.j))
    return baseline, best, trail
