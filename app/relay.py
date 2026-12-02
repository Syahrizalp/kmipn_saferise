"""
SafeRise - Modul Relay (saklar lampu fitting & fan)
===================================================

Modul relay 4 channel 5V (hanya CH1 dan CH2 dipakai). Sisi kontrol:
    VCC -> rail +5V adaptor, GND -> rail GND (disatukan dengan pin 6 Pi),
    IN1 -> GPIO17 (pin 11)  = lampu fitting
    IN2 -> GPIO18 (pin 12)  = fan   (IN3/IN4 dibiarkan kosong)
Sisi beban (terminal sekrup): COM / NO / NC. Pakai COM + NO supaya beban
MATI saat relay tidak aktif (aman kalau Pi mati / program crash).

Jumper trigger LOW (default) = aktif-LOW (pin LOW = relay ON); diatur lewat
RELAY_ACTIVE_LOW. gpiozero menangani polaritas ini dan menjamin relay
OFF sejak awal (tidak ada kedipan saat program start).

Tes mandiri (relay klik bergantian, lalu keduanya OFF):
    python3 app/relay.py
"""

from __future__ import annotations

import time


class Relay:
    def __init__(self, gpio: int, name: str, active_low: bool = True):
        from gpiozero import OutputDevice  # lazy import

        self.gpio = gpio
        self.name = name
        self._dev = OutputDevice(gpio, active_high=not active_low, initial_value=False)

    @property
    def is_on(self) -> bool:
        return bool(self._dev.value)

    def on(self) -> None:
        self._dev.on()

    def off(self) -> None:
        self._dev.off()

    def set(self, state: bool) -> None:
        self.on() if state else self.off()

    def close(self) -> None:
        self.off()
        self._dev.close()


class SimulatedRelay:
    def __init__(self, name: str):
        self.name = name
        self._state = False

    @property
    def is_on(self) -> bool:
        return self._state

    def on(self) -> None:
        self._state = True

    def off(self) -> None:
        self._state = False

    def set(self, state: bool) -> None:
        self._state = bool(state)

    def close(self) -> None:
        self._state = False


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from config.settings import RELAY_ACTIVE_LOW, RELAY_FAN_GPIO, RELAY_LAMP_GPIO

    # JANGAN sambungkan beban AC saat tes pertama; cukup dengar bunyi klik.
    lamp = Relay(RELAY_LAMP_GPIO, "lampu", RELAY_ACTIVE_LOW)
    fan = Relay(RELAY_FAN_GPIO, "fan", RELAY_ACTIVE_LOW)
    try:
        for relay in (lamp, fan, lamp, fan):
            relay.on()
            print(f"{relay.name}: ON")
            time.sleep(1.5)
            relay.off()
            print(f"{relay.name}: OFF")
            time.sleep(1.0)
    finally:
        lamp.close()
        fan.close()
