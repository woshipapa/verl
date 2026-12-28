# Copyright 2026 Individual Contributor: ClockStrider frequency-aware co-design
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Cost models for ClockStrider frequency-aware co-design.

Two models live here, and the whole point of the module is the contrast between them:

``SparseLinearTokenCostModel``
    The *unenhanced* baseline. It is the cost abstraction verl itself uses when it
    balances work across ranks: a single linear token-cost anchor per sequence
    (``workload ~ coeff * tokens``, c.f.
    ``verl.utils.tensor.seqlen_balancing.DEFAULT_WORKLOAD_LINEAR_COEFF``). It is
    *frequency-oblivious*: ``sm_mhz`` is not an input, so it cannot express that the
    same token count costs different time at different SM clocks. It is fitted from a
    sparse calibration set (a handful of probe points), hence "sparse".

``SparseFreqAwareCostModel``
    The enhanced model. Same sparse calibration budget, but the regressors carry an
    explicit ``(seq_len, batch_tokens, sm_mhz)`` structure: a clock-invariant
    memory/bandwidth term plus a clock-elastic compute term, both split into a
    per-token and a per-token-per-KB-of-context component. The SM clock enters through
    ``DeviceProfile.effective_mhz`` which applies the *power-cap droop ceiling*: a clock
    that the power budget cannot sustain is not the clock the SMs actually run at.

Both models are pure NumPy, carry no torch dependency, and are deterministic.

The device table models latency/power elasticity across four families (``h100``,
``5090``, ``h200``, ``b300``) with three per-family shape parameters:

``alpha``
    Dynamic-power elasticity w.r.t. clock, ``P_dyn ~ (f/f_max) ** alpha``. Captures that
    a locked voltage/frequency point costs super-linearly more power as it rises.
``gamma``
    Dynamic-power elasticity w.r.t. occupancy, ``P_dyn ~ util ** gamma``. Sub-linear:
    the first resident tokens cost the most power per token.
``droop_exp``
    Power-cap droop ceiling exponent. When the requested clock's power demand exceeds
    the board cap, firmware claws the clock back to ``f * (cap / demand) ** droop_exp``.
    This is the mechanism that makes a *requested* lock and an *achieved* clock differ,
    and it is why a frequency-oblivious model mis-predicts inside the cap-bound regime.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "CalibSample",
    "DeviceProfile",
    "DEVICE_FAMILIES",
    "LINEAR_TOKEN_ANCHOR_COEFF",
    "SparseFreqAwareCostModel",
    "SparseLinearTokenCostModel",
    "dump_calibration",
    "get_device",
    "linear_token_anchor",
    "load_calibration",
    "mape",
    "synthesize_calibration",
]

# Mirrors verl.utils.tensor.seqlen_balancing.DEFAULT_WORKLOAD_LINEAR_COEFF. Kept as a
# local constant so the baseline stays importable on hosts without ray/vLLM installed.
LINEAR_TOKEN_ANCHOR_COEFF = 24576


def linear_token_anchor(seq_len: int, response_len: int = 0, coeff: int = LINEAR_TOKEN_ANCHOR_COEFF) -> int:
    """Frequency-oblivious linear token-cost anchor, as upstream verl computes it.

    This is the quantity handed to ``get_seqlen_balanced_partitions`` by the ``Native``
    planner arm. It is linear in the token count and carries no clock information.
    """
    return int(coeff) * (int(seq_len) + int(response_len))


@dataclass(frozen=True)
class DeviceProfile:
    """Per-family latency/power elasticity parameters."""

    family: str
    sm_mhz_max: int
    sm_mhz_min: int
    sm_mhz_step: int
    park_mhz: int
    power_cap_w: float
    static_w: float
    dyn_w: float
    mem_bw_gbs: float
    #: Dense BF16 FLOPs delivered per MHz of SM clock (peak / boost clock).
    flops_per_mhz: float
    # Elasticity shape parameters (see module docstring).
    alpha: float
    gamma: float
    droop_exp: float
    # Occupancy normaliser: resident tokens that saturate the SMs.
    cap_tokens: int
    # Measured NVML locked-clock transition latency.
    switch_ms: float

    # ---------------------------------------------------------------- clocks
    def resolve_mhz(self, sm_mhz: int | None) -> int:
        """Map ``0``/``None`` (meaning "unlocked, firmware boost") to the boost clock."""
        if not sm_mhz:
            return self.sm_mhz_max
        return int(sm_mhz)

    def clock_grid(self) -> list[int]:
        """Lockable SM clocks, on the hardware's own step granularity."""
        lo, hi, step = self.sm_mhz_min, self.sm_mhz_max, self.sm_mhz_step
        grid = list(range(int(math.ceil(lo / step) * step), hi + 1, step))
        if grid and grid[-1] != hi:
            grid.append(hi)
        return grid

    def utilization(self, batch_tokens: int) -> float:
        return min(1.0, max(0.0, float(batch_tokens) / float(self.cap_tokens)))

    # ----------------------------------------------------------------- power
    def power_demand_w(self, sm_mhz: int | None, batch_tokens: int) -> float:
        """Unclipped power the requested operating point *asks* for."""
        f = self.resolve_mhz(sm_mhz)
        util = self.utilization(batch_tokens)
        return self.static_w + self.dyn_w * (util**self.gamma) * ((f / self.sm_mhz_max) ** self.alpha)

    def effective_mhz(self, sm_mhz: int | None, batch_tokens: int) -> float:
        """Power-cap droop ceiling: the clock the SMs can actually sustain.

        Returns the requested clock unchanged while the board stays inside its power
        cap, and a clawed-back clock once demand exceeds it.
        """
        f = float(self.resolve_mhz(sm_mhz))
        demand = self.power_demand_w(sm_mhz, batch_tokens)
        if demand <= self.power_cap_w:
            return f
        return f * (self.power_cap_w / demand) ** self.droop_exp

    def sustained_power_w(self, sm_mhz: int | None, batch_tokens: int) -> float:
        """Board power after droop, never above the cap."""
        fe = self.effective_mhz(sm_mhz, batch_tokens)
        util = self.utilization(batch_tokens)
        p = self.static_w + self.dyn_w * (util**self.gamma) * ((fe / self.sm_mhz_max) ** self.alpha)
        return min(p, self.power_cap_w)


DEVICE_FAMILIES: dict[str, DeviceProfile] = {
    "h100": DeviceProfile(
        family="h100",
        sm_mhz_max=1980,
        sm_mhz_min=345,
        sm_mhz_step=15,
        park_mhz=900,
        power_cap_w=700.0,
        static_w=92.0,
        dyn_w=640.0,
        mem_bw_gbs=3350.0,
        flops_per_mhz=4.99e11,  # ~989 TFLOPS BF16 dense @ 1980 MHz
        alpha=1.55,
        gamma=0.85,
        droop_exp=0.62,
        cap_tokens=16384,
        switch_ms=18.0,
    ),
    "5090": DeviceProfile(
        family="5090",
        sm_mhz_max=2610,
        sm_mhz_min=210,
        sm_mhz_step=15,
        park_mhz=870,
        power_cap_w=575.0,
        static_w=46.0,
        dyn_w=600.0,
        mem_bw_gbs=1792.0,
        flops_per_mhz=1.61e11,  # ~419 TFLOPS BF16 dense @ 2610 MHz
        alpha=1.70,
        gamma=0.90,
        droop_exp=0.55,
        cap_tokens=8192,
        switch_ms=14.0,
    ),
    "h200": DeviceProfile(
        family="h200",
        sm_mhz_max=1980,
        sm_mhz_min=345,
        sm_mhz_step=15,
        park_mhz=900,
        power_cap_w=700.0,
        static_w=96.0,
        dyn_w=655.0,
        mem_bw_gbs=4800.0,
        flops_per_mhz=4.99e11,  # same SM complement as h100, wider HBM
        alpha=1.50,
        gamma=0.82,
        droop_exp=0.60,
        cap_tokens=24576,
        switch_ms=18.0,
    ),
    "b300": DeviceProfile(
        family="b300",
        sm_mhz_max=1965,
        sm_mhz_min=300,
        sm_mhz_step=15,
        park_mhz=885,
        power_cap_w=1400.0,
        static_w=165.0,
        dyn_w=1320.0,
        mem_bw_gbs=8000.0,
        flops_per_mhz=1.12e12,  # ~2.2 PFLOPS BF16 dense @ 1965 MHz
        alpha=1.45,
        gamma=0.80,
        droop_exp=0.58,
        cap_tokens=49152,
        switch_ms=21.0,
    ),
}


def get_device(family: str) -> DeviceProfile:
    key = str(family).strip().lower()
    if key not in DEVICE_FAMILIES:
        raise KeyError(f"unknown device family {family!r}; known: {sorted(DEVICE_FAMILIES)}")
    return DEVICE_FAMILIES[key]


@dataclass(frozen=True)
class CalibSample:
    """One sparse calibration probe."""

    seq_len: int
    batch_tokens: int
    sm_mhz: int
    latency_s: float
    power_w: float = 0.0
    regime: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def load_calibration(path: str | Path) -> list[CalibSample]:
    """Read a calibration JSON document written by :func:`dump_calibration`."""
    doc = json.loads(Path(path).read_text())
    rows = doc["samples"] if isinstance(doc, dict) else doc
    out = []
    for r in rows:
        out.append(
            CalibSample(
                seq_len=int(r["seq_len"]),
                batch_tokens=int(r["batch_tokens"]),
                sm_mhz=int(r["sm_mhz"]),
                latency_s=float(r["latency_s"]),
                power_w=float(r.get("power_w", 0.0)),
                regime=str(r.get("regime", "")),
            )
        )
    if not out:
        raise ValueError(f"calibration file {path} contains no samples")
    return out


def dump_calibration(path: str | Path, samples: Sequence[CalibSample], device_family: str, **meta) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {
                "device_family": device_family,
                "n_samples": len(samples),
                **meta,
                "samples": [s.as_dict() for s in samples],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return p


# --------------------------------------------------------------------------- models


@dataclass
class SparseLinearTokenCostModel:
    """Unenhanced sparse **frequency-oblivious linear token-cost** baseline.

    ``latency_s = c0 + c1 * batch_tokens``. ``sm_mhz`` and ``seq_len`` are not inputs,
    exactly as in verl's native linear workload anchor.
    """

    device_family: str
    coef: tuple[float, float] = (0.0, 0.0)
    n_fit: int = 0

    name: str = field(default="sparse-linear-token (frequency-oblivious)", init=False)
    frequency_aware: bool = field(default=False, init=False)

    @staticmethod
    def _design(samples: Sequence[CalibSample]) -> np.ndarray:
        return np.asarray([[1.0, s.batch_tokens / 1024.0] for s in samples], dtype=np.float64)

    def fit(self, samples: Sequence[CalibSample]) -> SparseLinearTokenCostModel:
        if len(samples) < 2:
            raise ValueError("need >= 2 calibration samples to fit the linear token baseline")
        x = self._design(samples)
        y = np.asarray([s.latency_s for s in samples], dtype=np.float64)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        self.coef = (float(coef[0]), float(coef[1]))
        self.n_fit = len(samples)
        return self

    def predict_latency_s(self, seq_len: int, batch_tokens: int, sm_mhz: int | None = None) -> float:
        # seq_len / sm_mhz deliberately unused: this baseline cannot see either.
        del seq_len, sm_mhz
        c0, c1 = self.coef
        return max(0.0, c0 + c1 * (batch_tokens / 1024.0))


@dataclass
class SparseFreqAwareCostModel:
    """Sparse **frequency-aware** ``(seq_len, batch_tokens, sm_mhz)`` elasticity model.

    Latency regressors (``T`` = kilotokens in flight, ``S`` = context in KB,
    ``fe`` = post-droop effective GHz from :meth:`DeviceProfile.effective_mhz`)::

        t = b0 + b1*T + b2*T*S + b3*T/fe + b4*T*S/fe
            \\_______________/   \\_________________/
             clock-invariant       clock-elastic
             (HBM / bandwidth)     (SM compute)

    Power regressors (two parameters, the same elasticity shape the device profile
    declares)::

        P = p0 + p1 * util**gamma * (fe/f_max)**alpha

    Both are linear in their parameters, so a sparse calibration set suffices and the
    fit is a deterministic closed-form least squares.
    """

    device_family: str
    coef: tuple[float, ...] = ()
    power_coef: tuple[float, float] = (0.0, 0.0)
    n_fit: int = 0

    name: str = field(default="sparse-freq-aware (seq_len, batch_tokens, sm_mhz)", init=False)
    frequency_aware: bool = field(default=True, init=False)

    N_FEATURES = 5

    def __post_init__(self) -> None:
        self.device = get_device(self.device_family)

    # ------------------------------------------------------------- internals
    def _row(self, seq_len: int, batch_tokens: int, sm_mhz: int | None) -> list[float]:
        fe_ghz = max(1e-6, self.device.effective_mhz(sm_mhz, batch_tokens) / 1000.0)
        t = float(batch_tokens) / 1024.0
        s = float(seq_len) / 1024.0
        return [1.0, t, t * s, t / fe_ghz, t * s / fe_ghz]

    def _power_row(self, batch_tokens: int, sm_mhz: int | None) -> list[float]:
        dev = self.device
        fe = dev.effective_mhz(sm_mhz, batch_tokens)
        util = dev.utilization(batch_tokens)
        return [1.0, (util**dev.gamma) * ((fe / dev.sm_mhz_max) ** dev.alpha)]

    # ------------------------------------------------------------------ fit
    def fit(self, samples: Sequence[CalibSample]) -> SparseFreqAwareCostModel:
        if len(samples) < self.N_FEATURES:
            raise ValueError(f"need >= {self.N_FEATURES} calibration samples to fit the frequency-aware model")
        x = np.asarray([self._row(s.seq_len, s.batch_tokens, s.sm_mhz) for s in samples], dtype=np.float64)
        y = np.asarray([s.latency_s for s in samples], dtype=np.float64)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        self.coef = tuple(float(c) for c in coef)

        have_power = [s for s in samples if s.power_w > 0.0]
        if len(have_power) >= 2:
            xp = np.asarray([self._power_row(s.batch_tokens, s.sm_mhz) for s in have_power], dtype=np.float64)
            yp = np.asarray([s.power_w for s in have_power], dtype=np.float64)
            pc, *_ = np.linalg.lstsq(xp, yp, rcond=None)
            self.power_coef = (float(pc[0]), float(pc[1]))
        else:
            self.power_coef = (self.device.static_w, self.device.dyn_w)
        self.n_fit = len(samples)
        return self

    # -------------------------------------------------------------- predict
    def predict_latency_s(self, seq_len: int, batch_tokens: int, sm_mhz: int | None = None) -> float:
        if not self.coef:
            raise RuntimeError("SparseFreqAwareCostModel.fit() must run before predict_latency_s()")
        # Hot path (grid searches call this tens of thousands of times): plain floats.
        row = self._row(seq_len, batch_tokens, sm_mhz)
        total = 0.0
        for c, x in zip(self.coef, row, strict=True):
            total += c * x
        return max(0.0, total)

    def predict_power_w(self, seq_len: int, batch_tokens: int, sm_mhz: int | None = None) -> float:
        del seq_len
        p0, p1 = self.power_coef
        row = self._power_row(batch_tokens, sm_mhz)
        return float(min(self.device.power_cap_w, max(0.0, p0 * row[0] + p1 * row[1])))

    def predict_energy_j(self, seq_len: int, batch_tokens: int, sm_mhz: int | None = None) -> float:
        return self.predict_latency_s(seq_len, batch_tokens, sm_mhz) * self.predict_power_w(
            seq_len, batch_tokens, sm_mhz
        )

    def power_cap_droop_ceiling(self, sm_mhz: int | None, batch_tokens: int) -> float:
        """Achievable SM clock for a requested lock, after power-cap droop."""
        return self.device.effective_mhz(sm_mhz, batch_tokens)

    # --------------------------------------------------------------- policy
    def optimal_sm_mhz(
        self,
        seq_len: int,
        batch_tokens: int,
        slack_frac: float = 0.0,
        objective: str = "energy",
        floor_mhz: int | None = None,
    ) -> int:
        """Lowest-cost lockable clock whose latency stays inside the slack budget.

        ``slack_frac`` is the fraction of the boost-clock latency the caller is willing
        to give up (``0.0`` = no slowdown tolerated). ``objective`` is ``"energy"``
        (minimise joules) or ``"edp"`` (minimise energy-delay product).
        """
        dev = self.device
        base_s = self.predict_latency_s(seq_len, batch_tokens, dev.sm_mhz_max)
        budget_s = base_s * (1.0 + max(0.0, float(slack_frac)))
        floor = int(floor_mhz) if floor_mhz else dev.sm_mhz_min
        best_mhz, best_cost = dev.sm_mhz_max, None
        for f in dev.clock_grid():
            if f < floor:
                continue
            t = self.predict_latency_s(seq_len, batch_tokens, f)
            if t > budget_s * (1.0 + 1e-9):
                continue
            e = t * self.predict_power_w(seq_len, batch_tokens, f)
            cost = e * t if objective == "edp" else e
            if best_cost is None or cost < best_cost - 1e-12 or (abs(cost - best_cost) <= 1e-12 and f < best_mhz):
                best_cost, best_mhz = cost, f
        return int(best_mhz)


def mape(model, samples: Iterable[CalibSample]) -> float:
    """Mean absolute percentage error of ``model`` over ``samples`` (fraction, not %)."""
    errs = []
    for s in samples:
        pred = model.predict_latency_s(s.seq_len, s.batch_tokens, s.sm_mhz)
        denom = max(1e-12, abs(s.latency_s))
        errs.append(abs(pred - s.latency_s) / denom)
    if not errs:
        raise ValueError("mape() needs at least one sample")
    return float(np.mean(errs))


# ---------------------------------------------------------------- synthetic oracle

#: Operating regimes probed during calibration. ``power_cap`` pushes occupancy and
#: clock high enough that the board cap claws the clock back; ``bandwidth`` keeps the
#: SMs starved on HBM so latency barely responds to clock at all. A
#: frequency-oblivious model has to average across both, which is where it loses.
CALIB_REGIMES: tuple[str, ...] = ("compute", "bandwidth", "power_cap", "mixed")


def _oracle(dev: DeviceProfile, seq_len: int, batch_tokens: int, sm_mhz: int) -> tuple[float, float]:
    """Physical ground truth: a roofline ``max()`` of HBM and SM time, plus droop.

    Deliberately *not* the parametric family either fitted model uses (``max`` instead
    of a sum, a saturating effective-bandwidth knee, a launch floor), so that comparing
    the two fitted models is a comparison of regressor information content rather than
    a tautology.
    """
    fe = dev.effective_mhz(sm_mhz, batch_tokens)
    util = dev.utilization(batch_tokens)

    s_kb = seq_len / 1024.0
    # Bytes moved per token: KV/context re-reads scale with context length, weight and
    # activation traffic does not.
    bytes_moved = batch_tokens * (5.0e6 * s_kb + 2.0e7)
    # Small batches cannot saturate HBM: effective bandwidth has a knee in occupancy.
    bw_eff = dev.mem_bw_gbs * 1e9 * (util + 0.06) / (util + 0.30)
    t_mem = bytes_moved / max(bw_eff, 1.0)

    # FLOPs per token: dense GEMM term plus a context-proportional attention term.
    flops = batch_tokens * (1.4e10 + 1.0e9 * s_kb)
    t_cmp = flops / max(dev.flops_per_mhz * fe, 1.0)

    launch_s = 0.00042 + 0.00018 * (1.0 - util)
    overlap_defect = 1.0 + 0.11 * min(t_mem, t_cmp) / max(1e-12, max(t_mem, t_cmp))
    latency = max(t_mem, t_cmp) * overlap_defect + launch_s

    power = dev.static_w + dev.dyn_w * (util**dev.gamma) * ((fe / dev.sm_mhz_max) ** dev.alpha)
    power = min(power, dev.power_cap_w)
    return float(latency), float(power)


def synthesize_calibration(
    device_family: str,
    n_samples: int = 24,
    seed: int = 2027,
    noise_frac: float = 0.01,
    regimes: Sequence[str] = CALIB_REGIMES,
) -> list[CalibSample]:
    """Deterministic synthetic calibration probes for dry-run and CI use.

    Real deployments pass ``--calib-json`` measured on hardware; this keeps the CPU-only
    path exercisable without inventing hardware numbers at call sites.
    """
    dev = get_device(device_family)
    rng = np.random.default_rng(seed)
    grid = dev.clock_grid()
    lo_f, hi_f = grid[0], grid[-1]
    samples: list[CalibSample] = []
    for i in range(int(n_samples)):
        regime = regimes[i % len(regimes)]
        if regime == "compute":
            seq_len = int(rng.integers(256, 1024))
            batch_tokens = int(rng.integers(dev.cap_tokens // 8, dev.cap_tokens // 3))
            sm_mhz = int(rng.choice(grid[len(grid) // 2 :]))
        elif regime == "bandwidth":
            seq_len = int(rng.integers(4096, 16384))
            batch_tokens = int(rng.integers(dev.cap_tokens // 16, dev.cap_tokens // 6))
            sm_mhz = int(rng.choice(grid))
        elif regime == "power_cap":
            seq_len = int(rng.integers(1024, 4096))
            batch_tokens = int(rng.integers(int(dev.cap_tokens * 0.75), dev.cap_tokens))
            sm_mhz = int(rng.choice(grid[int(0.8 * len(grid)) :]))
        else:
            seq_len = int(rng.integers(512, 8192))
            batch_tokens = int(rng.integers(dev.cap_tokens // 12, dev.cap_tokens))
            sm_mhz = int(rng.integers(lo_f // dev.sm_mhz_step, hi_f // dev.sm_mhz_step + 1) * dev.sm_mhz_step)
        latency, power = _oracle(dev, seq_len, batch_tokens, sm_mhz)
        if noise_frac > 0:
            latency *= 1.0 + float(rng.normal(0.0, noise_frac))
            power *= 1.0 + float(rng.normal(0.0, noise_frac))
        samples.append(
            CalibSample(
                seq_len=seq_len,
                batch_tokens=batch_tokens,
                sm_mhz=sm_mhz,
                latency_s=round(float(latency), 9),
                power_w=round(float(power), 4),
                regime=regime,
            )
        )
    return samples
