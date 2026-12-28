"""Training-only interpolation for per-device service time and power."""

from bisect import bisect_left
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import median


@dataclass(frozen=True, order=True)
class Key:
    role: str
    group_size: int
    mhz: int
    work: int


@dataclass(frozen=True)
class Anchor:
    key: Key
    split: str
    duration_ns: int
    per_device_mj: int
    warmup: bool = False

    @property
    def watts(self):
        return self.per_device_mj * 1e6 / self.duration_ns


@dataclass(frozen=True)
class Estimate:
    duration_ns: int
    power_w: float
    guard_ns: int


def interpolation(obs, work):
    """Piecewise linear time. Constant throughput outside the sampled range."""
    i = bisect_left([k.key.work for k in obs], work)
    if i == 0 or i == len(obs):
        ref = obs[0 if not i else -1]
        return ref.duration_ns * work / ref.key.work, ref.watts
    x, y = obs[i - 1 : i + 1]
    ratio = (work - x.key.work) / (y.key.work - x.key.work)
    return (
        x.duration_ns + (y.duration_ns - x.duration_ns) * ratio,
        x.watts + (y.watts - x.watts) * ratio,
    )


class Prices:
    """Fit sparse phase prices for the optimized arms."""

    def __init__(self, rows, budget, held):
        data = tuple(rows)
        keys = tuple(budget)
        fit = set(keys)
        if not __debug__:
            raise RuntimeError("enable Python assertions for input verification")
        assert len(fit) == len(keys)

        def families(keys):
            return {(v.role, v.group_size, v.work) for v in keys}

        assert fit and families(fit).isdisjoint(families(held))
        assert len(data) == len(fit) and {v.key for v in data} == fit
        groups = {}
        for v in data:
            k = v.key
            assert k.role in ("rollout", "actor")
            assert v.split == "fit" and v.warmup is False
            assert k.group_size > 0 and k.work > 0 and k.mhz in (0, 1350, 1500, 1650)
            assert v.duration_ns > 0 and v.per_device_mj > 0 and isfinite(v.watts)
            groups.setdefault((k.role, k.group_size, k.mhz), []).append(v)
        self.tables = {}
        self.reserve = {}
        for (op, width, hz), values in groups.items():
            obs = sorted(values, key=lambda v: v.key.work)
            # Match entire workloads to sparse Boost anchors, per phase and width.
            assert len(obs) >= 3
            assert {r.key.work for r in obs} == {r.key.work for r in groups[op, width, 0]}
            errors = []
            for i, v in enumerate(obs):
                ns, _ = interpolation(obs[:i] + obs[i + 1 :], v.key.work)
                errors.append(abs(ns / v.duration_ns - 1))
            self.reserve[op, width, hz] = median(errors)
            self.tables[op, width, hz] = tuple(obs)

    def estimate(self, role, width, hz, amount):
        if amount <= 0:
            raise ValueError("nonpositive work")
        key = (role, width, hz)
        duration, power = interpolation(self.tables[key], amount)
        assert min(duration, power) > 0 and isfinite(duration + power)
        return Estimate(ceil(duration), power, ceil(self.reserve[key] * duration))

    def menu(self, role, width):
        clocks = sorted(
            [hz for op, w, hz in self.tables if op == role and width == w and hz],
            reverse=True,
        )
        if (role, width, 0) not in self.tables:
            raise ValueError("missing phase or group width")
        return (0, *clocks)
