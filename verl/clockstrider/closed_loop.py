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
"""Online residual-slack closed-loop clock controller.

The offline cost model picks an opening clock per phase. It is fitted from sparse
probes, so it is wrong by a few percent; the closed loop is what turns "a few percent
wrong" into "safe". It watches the *residual slack* actually left on each measured step
and does exactly two things:

``step-down``
    If a phase keeps finishing with more residual slack than the budget it was given,
    lower its locked clock by one grid step. Requires ``patience`` consecutive
    confirming observations, so a single lucky step never moves a target.

``safety veto``
    If residual slack *erodes* past the veto margin — the phase is close to, or past,
    its deadline — immediately stop stepping down and restore the phase to its opening
    clock. A veto latches: once a phase has been vetoed it is never stepped down again
    for the rest of the run.

Two properties the tests pin down:

*Warmup isolation.* Observations with ``step < warmup_steps`` are recorded for
provenance but produce **no** feedback evaluation, **no** step-down and **no** veto. The
controller's feedback state is created only once warmup ends, so warmup-step noise -
cold caches, autotuner probing, lazy CUDA module loads - cannot move a clock target and
cannot be charged to the measured window.

*Determinism.* Every decision is a pure function of the observation sequence. There is
no wall-clock read, no randomness, and no dependence on arrival order across phases.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from .cost_model import DeviceProfile, get_device

__all__ = [
    "ClosedLoopConfig",
    "ClosedLoopController",
    "Decision",
]


@dataclass(frozen=True)
class ClosedLoopConfig:
    """Controller tuning. All thresholds are fractions of the phase deadline."""

    warmup_steps: int = 5
    #: Residual slack above which a phase is considered over-provisioned.
    step_down_margin: float = 0.08
    #: Residual slack below which the safety veto fires (slack erosion).
    veto_margin: float = 0.02
    #: Consecutive confirming observations required before a step-down applies.
    patience: int = 2
    #: Clock grid steps moved per step-down.
    step_grid: int = 1
    #: Never step a phase below this fraction of the device boost clock.
    floor_frac: float = 0.45
    #: Deadline inflation over the modelled baseline latency.
    slack_budget: float = 0.05


@dataclass(frozen=True)
class Decision:
    """What the controller did for one observation."""

    step: int
    phase: str
    action: str  # "warmup" | "hold" | "step_down" | "veto"
    residual_slack: float
    target_mhz: int
    previous_mhz: int
    evaluated: bool
    reason: str = ""

    @property
    def changed(self) -> bool:
        return self.target_mhz != self.previous_mhz


@dataclass
class _PhaseState:
    opening_mhz: int
    target_mhz: int
    confirmations: int = 0
    vetoed: bool = False
    evals: int = 0


@dataclass
class ClosedLoopController:
    """Residual-slack feedback over per-phase locked SM clocks.

    ``opening_targets`` maps phase name -> locked MHz chosen offline by the cost model.
    """

    device_family: str = "h100"
    opening_targets: Mapping[str, int] = field(default_factory=dict)
    config: ClosedLoopConfig = field(default_factory=ClosedLoopConfig)

    def __post_init__(self) -> None:
        self.device: DeviceProfile = get_device(self.device_family)
        self._grid: list[int] = self.device.clock_grid()
        self._floor_mhz: int = int(self.config.floor_frac * self.device.sm_mhz_max)
        self._phases: dict[str, _PhaseState] = {}
        for phase, mhz in dict(self.opening_targets).items():
            self._phases[phase] = _PhaseState(opening_mhz=int(mhz), target_mhz=int(mhz))
        # Counters reported back to the benchmark harness.
        self.feedback_evals = 0
        self.applied_step_downs = 0
        self.applied_vetoes = 0
        self.targets_changed = 0
        self.warmup_observations = 0
        self.decisions: list[Decision] = []

    # ------------------------------------------------------------- helpers
    def _state(self, phase: str) -> _PhaseState:
        st = self._phases.get(phase)
        if st is None:
            st = _PhaseState(opening_mhz=self.device.sm_mhz_max, target_mhz=self.device.sm_mhz_max)
            self._phases[phase] = st
        return st

    def _step_down_mhz(self, current: int) -> int:
        """Next grid clock below ``current``, clamped to the controller floor."""
        grid = self._grid
        try:
            idx = grid.index(int(current))
        except ValueError:
            below = [i for i, f in enumerate(grid) if f <= current]
            idx = below[-1] if below else 0
        idx = max(0, idx - max(1, int(self.config.step_grid)))
        return max(self._floor_mhz, int(grid[idx]))

    @staticmethod
    def residual_slack(measured_s: float, deadline_s: float) -> float:
        """Fraction of the deadline still unused. Negative once the deadline is missed."""
        if deadline_s <= 0.0:
            return 0.0
        return (float(deadline_s) - float(measured_s)) / float(deadline_s)

    # ------------------------------------------------------------- observe
    def observe(self, step: int, phase: str, measured_s: float, baseline_s: float) -> Decision:
        """Feed one measured phase latency and get the resulting decision.

        ``baseline_s`` is the modelled boost-clock latency for the same work; the
        deadline is ``baseline_s * (1 + slack_budget)``.
        """
        st = self._state(phase)
        deadline_s = float(baseline_s) * (1.0 + self.config.slack_budget)
        slack = self.residual_slack(measured_s, deadline_s)
        prev = st.target_mhz

        # ---- warmup isolation: observed, recorded, but never acted upon.
        if int(step) < int(self.config.warmup_steps):
            self.warmup_observations += 1
            dec = Decision(
                step=int(step),
                phase=phase,
                action="warmup",
                residual_slack=slack,
                target_mhz=prev,
                previous_mhz=prev,
                evaluated=False,
                reason=f"step {step} < warmup_steps {self.config.warmup_steps}: feedback suppressed",
            )
            self.decisions.append(dec)
            return dec

        self.feedback_evals += 1
        st.evals += 1

        # ---- safety veto: slack has eroded, restore the opening clock and latch.
        if slack < self.config.veto_margin:
            st.confirmations = 0
            action, reason = "hold", "slack eroded but phase already vetoed and restored"
            if not st.vetoed:
                st.vetoed = True
                self.applied_vetoes += 1
                st.target_mhz = st.opening_mhz
                action = "veto"
                reason = (
                    f"residual slack {slack:.4f} < veto_margin {self.config.veto_margin}: "
                    "restored opening clock, step-downs latched off"
                )
            elif st.target_mhz != st.opening_mhz:
                st.target_mhz = st.opening_mhz
                action = "veto"
                reason = "re-restored opening clock after slack erosion"
            if st.target_mhz != prev:
                self.targets_changed += 1
            dec = Decision(
                step=int(step),
                phase=phase,
                action=action,
                residual_slack=slack,
                target_mhz=st.target_mhz,
                previous_mhz=prev,
                evaluated=True,
                reason=reason,
            )
            self.decisions.append(dec)
            return dec

        # ---- over-provisioned: accumulate confirmations, then step down once.
        if (not st.vetoed) and slack > self.config.step_down_margin:
            st.confirmations += 1
            if st.confirmations >= max(1, int(self.config.patience)):
                st.confirmations = 0
                nxt = self._step_down_mhz(st.target_mhz)
                if nxt < st.target_mhz:
                    st.target_mhz = nxt
                    self.applied_step_downs += 1
                    self.targets_changed += 1
                    dec = Decision(
                        step=int(step),
                        phase=phase,
                        action="step_down",
                        residual_slack=slack,
                        target_mhz=nxt,
                        previous_mhz=prev,
                        evaluated=True,
                        reason=f"residual slack {slack:.4f} > step_down_margin {self.config.step_down_margin}",
                    )
                    self.decisions.append(dec)
                    return dec
                reason = f"already at controller floor {self._floor_mhz} MHz"
            else:
                reason = f"{st.confirmations}/{self.config.patience} confirmations toward step-down"
        else:
            st.confirmations = 0
            reason = "vetoed, step-downs latched off" if st.vetoed else "residual slack inside the hold band"

        dec = Decision(
            step=int(step),
            phase=phase,
            action="hold",
            residual_slack=slack,
            target_mhz=st.target_mhz,
            previous_mhz=prev,
            evaluated=True,
            reason=reason,
        )
        self.decisions.append(dec)
        return dec

    # -------------------------------------------------------------- report
    def targets(self) -> dict[str, int]:
        return {phase: st.target_mhz for phase, st in self._phases.items()}

    def report(self) -> dict:
        """Counters the benchmark harness records for every closed-loop arm."""
        return {
            "feedback_evals": self.feedback_evals,
            "applied_step_downs": self.applied_step_downs,
            "applied_vetoes": self.applied_vetoes,
            "targets_changed": self.targets_changed,
            "warmup_observations": self.warmup_observations,
            "warmup_steps": int(self.config.warmup_steps),
            "floor_mhz": self._floor_mhz,
            "opening_targets": {k: int(v) for k, v in dict(self.opening_targets).items()},
            "final_targets": self.targets(),
            "vetoed_phases": sorted(p for p, st in self._phases.items() if st.vetoed),
        }
