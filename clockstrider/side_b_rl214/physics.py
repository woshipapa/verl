"""Small, predeclared per-phase fits. Displayed Base errors never feed Native."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from math import fsum, isfinite
from statistics import median, mean
from .pins import check, digest


def finite(x):
    return type(x) in (float, int) and isfinite(x)


@dataclass(frozen=True)
class Coordinate:
    # FLOP and memory traffic coefficients use an independently fixed roofline.
    # KV traffic must be estimated from the visible prefix at the decision.
    flops: int
    traffic_bytes: int

    def work(self, flop_per_s, bytes_per_s):
        check(
            all(type(x) is int and x >= 0 for x in (self.flops, self.traffic_bytes))
            and max(self.flops, self.traffic_bytes) > 0,
            "phase work",
        )
        check(all(finite(x) and x > 0 for x in (flop_per_s, bytes_per_s)), "roofline")
        return 1e3 * max(self.flops / flop_per_s, self.traffic_bytes / bytes_per_s)


@dataclass(frozen=True)
class Anchor:
    phase: str
    rank: int
    bucket: str
    work_ms: float
    target: int
    effective_mhz: float
    duration_ms: float
    energy_j: float

    def validate(self):
        check(
            self.phase in ("prefill", "decode", "update", "weight_sync", "drain")
            and type(self.rank) is int
            and 0 <= self.rank < 8,
            "anchor identity",
        )
        check(
            type(self.bucket) is str
            and self.bucket
            and all(
                finite(x) and x > 0
                for x in (
                    self.work_ms,
                    self.effective_mhz,
                    self.duration_ms,
                    self.energy_j,
                )
            ),
            "positive observations",
        )
        check(
            type(self.target) is int
            and self.target >= 0
            and (not self.target or abs(self.effective_mhz - self.target) <= 30),
            "unconfirmed calibration clock",
        )
        check(self.energy_j * 1e3 / self.duration_ms <= 1100, "board energy")


@dataclass(frozen=True)
class Cost:
    ms: float
    j: float

    def __post_init__(self):
        check(all(finite(x) and x > 0 for x in (self.ms, self.j)), "invalid price")

    @property
    def watts(self):
        return 1000 * self.j / self.ms


@dataclass(frozen=True)
class Line:
    intercept: float
    slope: float

    def __call__(self, x):
        return self.intercept + self.slope * x


def fit_line(data):
    x, y = zip(*data)
    check(len(set(x)) >= 2, "unidentified slope")
    a, b = mean(x), mean(y)
    slope = max(
        0.0, fsum((u - a) * (v - b) for u, v in data) / fsum((u - a) ** 2 for u in x)
    )
    if b - slope * a >= 0:
        return Line(b - slope * a, slope)
    return Line(0.0, fsum(u * v for u, v in data) / fsum(u * u for u in x))


@dataclass(frozen=True)
class Curve:
    phase: str
    rank: int
    time: Line
    energy: Line
    boost_mhz: float
    low: int
    sensitivity: float
    dynamic: float

    def cost(self, work_ms, target):
        check(finite(work_ms) and work_ms > 0, "forecast work")
        check(
            type(target) is int
            and (target == 0 or self.low <= target < self.boost_mhz),
            "frequency outside fitted band",
        )
        t, e = self.time(work_ms), self.energy(work_ms)
        if not target:
            return Cost(t, e)
        f = target / self.boost_mhz
        # The clock-sensitive part scales inversely with frequency. Dynamic
        # power is fitted separately so a time reduction need not reduce power.
        factor = 1 + self.sensitivity * (1 / f - 1)
        power_fraction = 1 - self.dynamic * (1 - f * f)
        return Cost(t * factor, e * power_fraction * factor)


def _fit(rows):
    points = {r.bucket: r for r in rows if r.target == 0}
    locked = [r for r in rows if r.target]
    check(len(locked) >= 1 and len(points) + len(locked) == len(rows), "matched rows")
    low = {r.target for r in locked}
    check(len(low) == 1, "use one predeclared low frequency")
    beta = []
    dynamic = []
    for r in locked:
        p = points[r.bucket]
        check(p.work_ms == r.work_ms, "matched underlying work")
        f = r.effective_mhz / p.effective_mhz
        check(0 < f < 1 and r.target < p.effective_mhz, "locked range")
        slow = r.duration_ms / p.duration_ms
        beta.append((slow - 1) / (1 / f - 1))
        dynamic.append((1 - r.energy_j / p.energy_j / slow) / (1 - f * f))

    def clip(x):
        return max(0.0, min(median(x), 1.0))

    first = rows[0]
    return Curve(
        first.phase,
        first.rank,
        fit_line([(p.work_ms, p.duration_ms) for p in points.values()]),
        fit_line([(p.work_ms, p.energy_j) for p in points.values()]),
        median(p.effective_mhz for p in points.values()),
        low.pop(),
        clip(beta),
        clip(dynamic),
    )


@dataclass(frozen=True)
class Model:
    curve: Curve
    u_time: float
    u_energy: float
    train_id: str
    train_buckets: tuple
    train_work: tuple
    validation_buckets: tuple
    boost_count: int
    locked_count: int

    def validate_holdout(self, test):
        rows = validate(test, self.validation_buckets)
        check(
            not set(r.work_ms for r in rows).intersection(self.train_work),
            "same work hidden by different label",
        )

        def errors(values, boost_proxy):
            check(values, "empty holdout")
            pairs = []
            for p in values:
                check(
                    (p.phase, p.rank) == (self.curve.phase, self.curve.rank),
                    "held identity",
                )
                q = self.curve.cost(p.work_ms, 0 if boost_proxy else p.target)
                pairs.append((abs(q.ms / p.duration_ms - 1), abs(q.j / p.energy_j - 1)))
            return dict(
                n=len(values),
                time_pct=100 * mean(v[0] for v in pairs),
                energy_pct=100 * mean(v[1] for v in pairs),
            )

        return dict(
            train_id=self.train_id,
            held_id=digest([asdict(r) for r in rows]),
            boost_only_proxy=errors(rows, True),
            cs=errors(rows, False),
            shared_boost=errors([r for r in rows if not r.target], False),
            locked=errors([r for r in rows if r.target], False),
        )


def validate(rows, buckets):
    rows = tuple(rows)
    for a in rows:
        a.validate()
    check(len({(p.phase, p.rank) for p in rows}) == 1, "mixed rank or phase")
    check(
        set(p.bucket for p in rows) == set(buckets)
        and len(buckets) == len(set(buckets)),
        "predeclared keys",
    )
    check(
        len({(p.bucket, p.target) for p in rows}) == len(rows),
        "duplicate calibration row",
    )
    return rows


def train(rows, training_buckets, holdout_buckets):
    """Fit from training rows only. Even the residual margin never sees a held row."""
    train_keys = tuple(training_buckets)
    test_keys = tuple(holdout_buckets)
    check(
        test_keys
        and len(set(test_keys)) == len(test_keys)
        and not set(train_keys) & set(test_keys),
        "disjoint validation",
    )
    rows = validate(rows, train_keys)
    boost = [p for p in rows if not p.target]
    locks = [p for p in rows if p.target]
    check(
        len(boost) == len(train_keys)
        and len(set(r.work_ms for r in boost)) == len(boost),
        "one unique Boost shape per key",
    )
    check(3 <= len(boost) <= 8 and 2 <= len(locks) <= 3, "sparse shape budget")
    curve = _fit(rows)
    check(
        curve.sensitivity > 0 or curve.dynamic > 0, "no frequency-dependent correction"
    )
    t_err = []
    e_err = []
    for held in train_keys:
        leave = _fit([p for p in rows if p.bucket != held])
        for p in rows:
            if p.bucket == held:
                pred = leave.cost(p.work_ms, p.target)
                t_err.append(abs(pred.ms / p.duration_ms - 1))
                e_err.append(abs(pred.j / p.energy_j - 1))
    return Model(
        curve,
        median(t_err),
        median(e_err),
        digest([asdict(r) for r in rows]),
        train_keys,
        tuple(r.work_ms for r in boost),
        test_keys,
        len(boost),
        len(locks),
    )
