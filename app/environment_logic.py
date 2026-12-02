"""
SafeRise - Logic kontrol lingkungan (murni, tanpa hardware)
===========================================================

Dua keputusan dipisah dari driver GPIO supaya bisa dites di laptop:

  DarkDetector   : LDR gelap/terang  -> lampu fitting
  FanThermostat  : suhu DHT22        -> fan

Keduanya memakai penahan (debounce / hysteresis) supaya relay tidak
klik-klik terus dan umur relay + lampu + fan lebih panjang.
"""

from __future__ import annotations

from typing import Optional

# Rentang valid DHT22 menurut datasheet: -40..80 C. Di luar itu = data sampah.
DHT22_MIN_C = -40.0
DHT22_MAX_C = 80.0


class DarkDetector:
    """Mengubah pembacaan LDR mentah menjadi status gelap yang stabil.

    Status baru baru dipakai setelah pembacaan mentah konsisten selama
    `dark_confirm_s` (terang->gelap) atau `light_confirm_s` (gelap->terang).
    Pembacaan PERTAMA langsung dipakai, supaya saat program start lampu
    langsung sesuai kondisi nyata (tidak menunggu 10 detik).
    """

    def __init__(self, dark_confirm_s: float = 10.0, light_confirm_s: float = 10.0):
        self.dark_confirm_s = dark_confirm_s
        self.light_confirm_s = light_confirm_s
        self.is_dark: Optional[bool] = None
        self._candidate: Optional[bool] = None
        self._candidate_since = 0.0

    def update(self, raw_is_dark: bool, now: float) -> bool:
        raw_is_dark = bool(raw_is_dark)
        if self.is_dark is None:
            self.is_dark = raw_is_dark
            return self.is_dark

        if raw_is_dark == self.is_dark:
            self._candidate = None  # kembali ke status lama -> batalkan perubahan
            return self.is_dark

        if self._candidate != raw_is_dark:
            self._candidate = raw_is_dark
            self._candidate_since = now

        needed = self.dark_confirm_s if raw_is_dark else self.light_confirm_s
        if now - self._candidate_since >= needed:
            self.is_dark = raw_is_dark
            self._candidate = None
        return self.is_dark


class AdcDarkClassifier:
    """Hysteresis untuk LDR analog (nilai ADC 0..4095 dari ESP32).

    - ADC >= dark_on    -> GELAP
    - ADC <= light_off  -> TERANG
    - di antaranya      -> pertahankan status terakhir (tidak berkedip)

    dark_is_high=False untuk rangkaian yang nilai ADC-nya NAIK saat terang:
    nilai dibalik (adc_max - adc) lalu dipakai dengan ambang yang sama.
    """

    ADC_MAX = 4095

    def __init__(self, dark_on: int = 2300, light_off: int = 2100, dark_is_high: bool = True):
        if light_off >= dark_on:
            raise ValueError("light_off harus lebih kecil dari dark_on")
        self.dark_on = dark_on
        self.light_off = light_off
        self.dark_is_high = dark_is_high
        self.is_dark = False

    def update(self, adc: int) -> bool:
        value = adc if self.dark_is_high else self.ADC_MAX - adc
        if value >= self.dark_on:
            self.is_dark = True
        elif value <= self.light_off:
            self.is_dark = False
        return self.is_dark


class FanThermostat:
    """Thermostat on/off dengan hysteresis dan fail-safe sensor.

    - suhu >= on_c                  -> fan ON
    - suhu <= on_c - hysteresis_c   -> fan OFF
    - di antaranya                  -> pertahankan status terakhir
    - sensor gagal `max_failures` kali beruntun -> fan ON (fail-safe),
      kecuali `fail_safe_on=False`
    """

    def __init__(
        self,
        on_c: float = 40.0,
        hysteresis_c: float = 3.0,
        max_failures: int = 5,
        fail_safe_on: bool = True,
    ):
        if hysteresis_c < 0:
            raise ValueError("hysteresis_c tidak boleh negatif")
        self.on_c = on_c
        self.off_c = on_c - hysteresis_c
        self.max_failures = max_failures
        self.fail_safe_on = fail_safe_on
        self.fan_on = False
        self.failures = 0
        self.last_temp_c: Optional[float] = None

    @property
    def sensor_ok(self) -> bool:
        return self.failures < self.max_failures

    def update(self, temp_c: Optional[float]) -> bool:
        valid = temp_c is not None and DHT22_MIN_C <= temp_c <= DHT22_MAX_C
        if not valid:
            self.failures += 1
            if self.fail_safe_on and not self.sensor_ok:
                self.fan_on = True
            return self.fan_on

        self.failures = 0
        self.last_temp_c = float(temp_c)
        if temp_c >= self.on_c:
            self.fan_on = True
        elif temp_c <= self.off_c:
            self.fan_on = False
        return self.fan_on
