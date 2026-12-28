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
"""ClockStrider: frequency-aware placement/clock co-design for verl RL rollouts.

Layout
------
``cost_model``
    The unenhanced sparse frequency-oblivious linear token-cost baseline and the sparse
    frequency-aware ``(seq_len, batch_tokens, sm_mhz)`` latency/power elasticity model,
    with per-family ``alpha`` / ``gamma`` / power-cap droop ceiling parameters for
    ``h100``, ``5090``, ``h200`` and ``b300``.
``async_dvfs``
    ``DeltaLatestAsyncClock`` -- a per-rank background-thread actuator with delta-only
    de-duplication and Latest-Wins single-slot overwrite, guaranteeing a ``0.0 ms``
    blocking wait on the critical path, over pluggable NVML / Unix-socket-daemon /
    dry-run backends, plus realistic continuous transition energy.
``closed_loop``
    The online residual-slack controller: deterministic, warmup-isolated step-down with
    a slack-erosion safety veto.
``planner``
    The ``Native`` / ``L1`` / ``L2`` / ``L1+L2`` / ``ClosedLoop`` arms. ``Native`` and
    ``L1`` emit zero non-zero MHz locks; the rest combine optimal per-phase clocks with
    the async actuator.
``bench_e2e``
    Turnkey CLI runner. Excludes Ray/vLLM init, communicator/weight-sync prewarm and
    warmup steps from every timed and NVML-energy window.

Importing this package pulls in NumPy only -- no torch, no ray, no vLLM -- so the cost
model, the actuator and the planner are all usable on a CPU-only host.
"""

from .async_dvfs import (
    CLOCK_SOCKET_ENV,
    ClockBackend,
    DeltaLatestAsyncClock,
    DryRunClockBackend,
    NvmlClockBackend,
    UnixSocketClockBackend,
    make_backend,
    transition_energy_j,
)
from .closed_loop import ClosedLoopConfig, ClosedLoopController, Decision
from .cost_model import (
    DEVICE_FAMILIES,
    LINEAR_TOKEN_ANCHOR_COEFF,
    CalibSample,
    DeviceProfile,
    SparseFreqAwareCostModel,
    SparseLinearTokenCostModel,
    dump_calibration,
    get_device,
    linear_token_anchor,
    load_calibration,
    mape,
    synthesize_calibration,
)
from .planner import (
    ARMS,
    PHASES,
    Plan,
    PlannerConfig,
    RankAssignment,
    build_plan,
    resolve_upstream_partitioner,
)

__all__ = [
    "ARMS",
    "CLOCK_SOCKET_ENV",
    "DEVICE_FAMILIES",
    "LINEAR_TOKEN_ANCHOR_COEFF",
    "PHASES",
    "CalibSample",
    "ClockBackend",
    "ClosedLoopConfig",
    "ClosedLoopController",
    "Decision",
    "DeltaLatestAsyncClock",
    "DeviceProfile",
    "DryRunClockBackend",
    "NvmlClockBackend",
    "Plan",
    "PlannerConfig",
    "RankAssignment",
    "SparseFreqAwareCostModel",
    "SparseLinearTokenCostModel",
    "UnixSocketClockBackend",
    "build_plan",
    "dump_calibration",
    "get_device",
    "linear_token_anchor",
    "load_calibration",
    "make_backend",
    "mape",
    "resolve_upstream_partitioner",
    "synthesize_calibration",
    "transition_energy_j",
]
