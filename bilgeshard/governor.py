"""macOS Thermal & Memory Pressure Governor for fanless Apple Silicon Macs.

Monitors system load average and macOS VM memory pressure level without external
dependencies, dynamically adjusting layer-to-layer pause (thermal pacing) so the
MacBook Air stays cool and responsive during background inference.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from typing import Literal

CoolMode = Literal["whisper", "cool", "balanced", "perf"]

# Maps mode -> (qos_code, default_threads, base_pause_ms, max_pause_ms)
MODE_PRESETS = {
    "whisper":  (0, 2, 8, 40),  # BS_QOS_BACKGROUND (E-cores, ultra-cool)
    "cool":     (1, 4, 2, 25),  # BS_QOS_UTILITY (cool & quiet default)
    "balanced": (2, 4, 0, 10),  # BS_QOS_BALANCED
    "perf":     (3, 6, 0, 0),   # BS_QOS_FAST (benchmarking)
}


@dataclass
class SystemSnapshot:
    load_1m: float
    vm_pressure: int  # 1=normal, 2=warn, 4=critical
    recommended_pause_ms: int


class ThermalGovernor:
    """Adaptive thermal/load pacing controller for background CPU inference."""

    def __init__(self, mode: CoolMode = "cool", poll_interval_s: float = 2.0):
        if mode not in MODE_PRESETS:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {list(MODE_PRESETS)}")
        self.mode = mode
        self.qos_code, self.default_threads, self.base_pause_ms, self.max_pause_ms = MODE_PRESETS[mode]
        self.poll_interval_s = poll_interval_s
        self._last_poll = 0.0
        self._last_snapshot = SystemSnapshot(
            load_1m=0.0, vm_pressure=1, recommended_pause_ms=self.base_pause_ms
        )

    @staticmethod
    def _read_vm_pressure() -> int:
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                stderr=subprocess.DEVNULL,
                timeout=0.5,
            )
            return int(out.decode().strip())
        except Exception:
            return 1

    def poll(self, force: bool = False) -> SystemSnapshot:
        now = time.monotonic()
        if not force and (now - self._last_poll) < self.poll_interval_s:
            return self._last_snapshot

        self._last_poll = now
        try:
            load_1m = os.getloadavg()[0]
        except OSError:
            load_1m = 0.0
        vm_pressure = self._read_vm_pressure()

        pause = self.base_pause_ms
        if self.max_pause_ms > 0:
            # Back off smoothly if user is actively stressing CPU
            if load_1m > 5.0:
                pause = min(self.max_pause_ms, pause + 12)
            elif load_1m > 3.0:
                pause = min(self.max_pause_ms, pause + 4)

            # Back off strongly under macOS memory pressure
            if vm_pressure >= 4:
                pause = self.max_pause_ms
            elif vm_pressure >= 2:
                pause = min(self.max_pause_ms, max(pause + 8, 10))

        self._last_snapshot = SystemSnapshot(
            load_1m=load_1m, vm_pressure=vm_pressure, recommended_pause_ms=pause
        )
        return self._last_snapshot
