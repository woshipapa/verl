"""NVML adapter for an already authorized, exclusively owned physical H200."""

from __future__ import annotations


class H200:
    """Bind a physical device by UUID after externally verifying Boost state.

    The process owns NVML initialization and shutdown. Index is the host's
    physical NVML index, independent of rank numbering or CUDA visibility.
    """

    def __init__(
        self,
        index: int,
        expected_uuid: str,
        expected_limit_mw: int,
        expected_name: str = "NVIDIA H200",
    ) -> None:
        import pynvml as nv

        self._nv = nv
        self._handle = h = nv.nvmlDeviceGetHandleByIndex(index)
        identity = nv.nvmlDeviceGetUUID(h)
        name = nv.nvmlDeviceGetName(h)
        if isinstance(identity, bytes):
            identity = identity.decode()
        if isinstance(name, bytes):
            name = name.decode()
        if (
            not expected_uuid
            or identity != expected_uuid
            or name != expected_name
            or expected_name not in ("NVIDIA H200", "NVIDIA L20X")
            or tuple(nv.nvmlDeviceGetCudaComputeCapability(h)) != (9, 0)
        ):
            raise ValueError("expected the registered H200")
        if nv.nvmlDeviceGetPowerManagementLimit(h) != expected_limit_mw:
            raise ValueError("unexpected power limit")
        self._reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None)
        if self._reasons is None:
            self._reasons = nv.nvmlDeviceGetCurrentClocksThrottleReasons

    def apply(self, target_mhz: int) -> None:
        """Issue a hardware request on the writer thread only."""
        if type(target_mhz) is not int or target_mhz not in (0, 1650, 1500, 1350):
            raise ValueError(f"unexpected target {target_mhz!r}")
        if target_mhz:
            self._nv.nvmlDeviceSetGpuLockedClocks(self._handle, target_mhz, target_mhz)
        else:
            self._nv.nvmlDeviceResetGpuLockedClocks(self._handle)

    def energy_mj(self) -> int:
        """Read gross board energy in integer millijoules."""
        return int(self._nv.nvmlDeviceGetTotalEnergyConsumption(self._handle))

    def telemetry(self) -> tuple[int, int, int]:
        """Read instantaneous SM MHz, uncapped mW and the raw throttle mask."""
        nv, h = self._nv, self._handle
        return (
            int(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
            int(nv.nvmlDeviceGetPowerUsage(h)),
            int(self._reasons(h)),
        )
