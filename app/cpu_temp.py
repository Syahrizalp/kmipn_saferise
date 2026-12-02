"""
SafeRise - Suhu CPU Raspberry Pi 5
==================================

Dibaca dari sensor internal Linux (/sys/class/thermal), tanpa wiring.
Dipakai supaya kipas juga menyala saat CPU panas (YOLO berat) walau suhu
box (DHT22) belum melewati batas. Cek manual: `vcgencmd measure_temp`.
"""

from __future__ import annotations

import math
import time
from typing import Optional

THERMAL_PATH = "/sys/class/thermal/thermal_zone0/temp"


class CpuTempSensor:
    def __init__(self, path: str = THERMAL_PATH):
        self.path = path

    def read(self) -> Optional[float]:
        try:
            with open(self.path) as f:
                return int(f.read().strip()) / 1000.0
        except (OSError, ValueError):
            return None

    def close(self) -> None:
        pass


class SimulatedCpuTemp:
    """Suhu CPU tiruan 55..75 C tiap 120 detik (untuk ENV_SIMULATION=1)."""

    def __init__(self, clock=time.monotonic, period_s: float = 120.0):
        self._clock, self._period, self._t0 = clock, period_s, clock()

    def read(self) -> Optional[float]:
        return 65.0 + 10.0 * math.sin(2 * math.pi * (self._clock() - self._t0) / self._period)

    def close(self) -> None:
        pass


if __name__ == "__main__":
    print(f"Suhu CPU: {CpuTempSensor().read()} C")
