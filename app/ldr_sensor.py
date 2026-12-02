"""
SafeRise - Modul LDR (sensor cahaya)
====================================

Ada DUA mode (pilih lewat LDR_MODE di config/.env):

  esp32_serial (default SafeRise final)
      LDR analog dibaca ESP32 (GPIO34, ADC 12-bit), nilainya dikirim ke Pi
      lewat kabel USB (serial, 115200). Gelap = ADC TINGGI (DARK_IS_HIGH).
      Hysteresis: gelap saat ADC >= 2300, terang saat ADC <= 2100.
      Tidak memakai pin GPIO Pi sama sekali.

  digital (lama)
      Dipakai untuk modul LDR digital (4 pin: VCC, GND, DO, AO) yang punya
komparator LM393 + potensiometer. Pi TIDAK punya ADC, jadi yang dibaca
adalah pin DO (HIGH/LOW). Ambang terang/gelap diatur dengan memutar
potensiometer biru di modul.

Wiring (BCM): VCC -> 3.3V (pin 1), GND -> pin 9, DO -> GPIO17 (pin 11).
PENTING: catu modul dengan 3.3V, BUKAN 5V. Kalau 5V, pin DO ikut keluar
5V dan bisa merusak GPIO Pi 5 (GPIO Pi tidak toleran 5V).

Tes mandiri (tampilkan nilai mentah, putar potensiometer sambil menutup
dan menyinari LDR):
    python3 app/ldr_sensor.py
"""

from __future__ import annotations

import re
import threading
import time
from typing import Callable, Optional

_INT_RE = re.compile(r"-?\d+")


def parse_adc(line: str) -> Optional[int]:
    """Ambil nilai ADC dari satu baris serial ESP32.

    Menerima "3198", "LDR: 3198", "ADC=3198", dst. (angka bulat PERTAMA di
    baris). Di luar 0..4095 atau tanpa angka -> None (baris diabaikan).
    """
    match = _INT_RE.search(line)
    if not match:
        return None
    value = int(match.group())
    return value if 0 <= value <= 4095 else None


class LDRSensor:
    def __init__(self, gpio: int, dark_level: int = 1):
        from gpiozero import DigitalInputDevice  # lazy: laptop tanpa gpiozero tetap bisa import

        self.gpio = gpio
        self.dark_level = 1 if dark_level else 0
        # pull_up=None: modul sudah menggerakkan pin secara aktif (push-pull)
        self._pin = DigitalInputDevice(gpio, pull_up=None, active_state=True)

    def raw(self) -> int:
        return int(self._pin.value)

    def is_dark(self) -> bool:
        return self.raw() == self.dark_level

    def close(self) -> None:
        self._pin.close()


class ESP32SerialLDR:
    """LDR analog via ESP32 + USB serial. Thread latar membaca terus-menerus.

    Antarmuka sama dengan LDRSensor (raw / is_dark / close), ditambah:
      adc            nilai ADC terakhir (None kalau belum ada)
      has_reading()  True kalau ada data dan belum basi (< stale_s detik)
    Kabel putus / ESP32 reset -> thread mencoba membuka ulang port otomatis.
    """

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baud: int = 115200,
        dark_on: int = 2300,
        light_off: int = 2100,
        dark_is_high: bool = True,
        stale_s: float = 5.0,
        serial_factory: Optional[Callable] = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ):
        from environment_logic import AdcDarkClassifier

        self.port, self.baud, self.stale_s = port, baud, stale_s
        self._classifier = AdcDarkClassifier(dark_on, light_off, dark_is_high)
        self._clock, self._log = clock, log
        self._lock = threading.Lock()
        self._adc: Optional[int] = None
        self._adc_at = float("-inf")
        self._stop = threading.Event()
        self._serial = None
        if serial_factory is None:
            import serial  # pyserial, lazy import

            serial_factory = lambda: serial.Serial(port, baud, timeout=1)  # noqa: E731
        self._factory = serial_factory
        self._thread = threading.Thread(target=self._run, name="ldr-serial", daemon=True)
        self._thread.start()

    # -- thread pembaca -------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._serial = self._factory()
                self._log(f"[LDR] ESP32 terhubung di {self.port} @ {self.baud}")
                while not self._stop.is_set():
                    line = self._serial.readline()
                    if not line:
                        continue
                    adc = parse_adc(line.decode("utf-8", errors="ignore"))
                    if adc is not None:
                        with self._lock:
                            self._adc, self._adc_at = adc, self._clock()
            except Exception as exc:  # SerialException, OSError, dll
                self._log(f"[LDR] serial error: {exc} -- coba lagi 2 detik")
                self._stop.wait(2.0)
            finally:
                try:
                    if self._serial:
                        self._serial.close()
                except Exception:
                    pass
                self._serial = None

    # -- antarmuka sensor -----------------------------------------------
    @property
    def adc(self) -> Optional[int]:
        with self._lock:
            return self._adc

    def has_reading(self) -> bool:
        with self._lock:
            return self._adc is not None and (self._clock() - self._adc_at) <= self.stale_s

    def raw(self) -> int:
        adc = self.adc
        return -1 if adc is None else adc

    def is_dark(self) -> bool:
        adc = self.adc
        if adc is None:
            return self._classifier.is_dark
        return self._classifier.update(adc)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)


class SimulatedLDR:
    """Siklus tiruan: 20 detik terang, 20 detik gelap (untuk ENV_SIMULATION=1)."""

    def __init__(self, clock=time.monotonic, period_s: float = 40.0):
        self._clock = clock
        self._period = period_s
        self._t0 = clock()

    def raw(self) -> int:
        return 1 if self.is_dark() else 0

    def is_dark(self) -> bool:
        return ((self._clock() - self._t0) % self._period) >= self._period / 2

    def close(self) -> None:
        pass


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from config.settings import LDR_DARK_LEVEL, LDR_GPIO

    sensor = LDRSensor(LDR_GPIO, LDR_DARK_LEVEL)
    print(f"LDR di GPIO{LDR_GPIO}, level gelap={LDR_DARK_LEVEL}. Ctrl+C untuk berhenti.")
    try:
        while True:
            print(f"raw={sensor.raw()}  ->  {'GELAP' if sensor.is_dark() else 'TERANG'}")
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        sensor.close()
