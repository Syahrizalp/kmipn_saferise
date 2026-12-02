"""
SafeRise - Modul DHT22 (suhu & kelembapan di dalam box)
=======================================================

Wiring (BCM): VCC (+) -> 3.3V (pin 17), GND (-) -> pin 14,
              DATA/OUT -> GPIO4 (pin 7).
Versi modul 3 pin (PCB kecil) sudah ada resistor pull-up. Kalau pakai
sensor DHT22 4 pin polos, pasang resistor 10k antara DATA dan 3.3V.

Pi 5 tidak mendukung library Adafruit_DHT lama maupun RPi.GPIO; dipakai
adafruit-circuitpython-dht dengan use_pulseio=False. DHT22 dibaca lewat
timing software, jadi sesekali gagal (checksum / timeout) -- itu NORMAL.
read() mengembalikan None pada kegagalan; FanThermostat yang menghitung
kegagalan beruntun.

Tes mandiri:
    python3 app/dht22_sensor.py
"""

from __future__ import annotations

import math
import time
from typing import Optional


class DHT22Sensor:
    def __init__(self, gpio: int):
        import adafruit_dht  # lazy import
        import board

        self.gpio = gpio
        pin = getattr(board, f"D{gpio}")
        self._dht = adafruit_dht.DHT22(pin, use_pulseio=False)

    def read(self) -> Optional[tuple[float, float]]:
        """Return (suhu_C, kelembapan_%) atau None kalau gagal baca kali ini."""
        try:
            temp = self._dht.temperature
            hum = self._dht.humidity
        except RuntimeError:
            return None  # checksum / timeout: wajar, coba lagi di siklus berikutnya
        if temp is None or hum is None:
            return None
        return float(temp), float(hum)

    def close(self) -> None:
        try:
            self._dht.exit()
        except Exception:
            pass


class SimulatedDHT22:
    """Suhu tiruan naik-turun 30..46 C tiap 90 detik (untuk ENV_SIMULATION=1)."""

    def __init__(self, clock=time.monotonic, period_s: float = 90.0):
        self._clock = clock
        self._period = period_s
        self._t0 = clock()

    def read(self) -> Optional[tuple[float, float]]:
        phase = 2 * math.pi * (self._clock() - self._t0) / self._period
        return 38.0 + 8.0 * math.sin(phase), 55.0

    def close(self) -> None:
        pass


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from config.settings import DHT22_GPIO

    sensor = DHT22Sensor(DHT22_GPIO)
    print(f"DHT22 di GPIO{DHT22_GPIO}. Ctrl+C untuk berhenti.")
    try:
        while True:
            result = sensor.read()
            if result:
                print(f"suhu={result[0]:.1f} C  kelembapan={result[1]:.1f} %")
            else:
                print("gagal baca (normal sesekali; cek wiring kalau terus-menerus)")
            time.sleep(3)
    except KeyboardInterrupt:
        pass
    finally:
        sensor.close()
