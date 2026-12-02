"""
SafeRise - Environment Controller (Raspberry Pi 5)
==================================================

Menjalankan tiga modul sekaligus:
  - LDR    : gelap  -> relay lampu fitting ON, terang -> OFF
  - DHT22  : suhu box >= FAN_TEMP_ON_C (45 C) ATAU suhu CPU Pi >= 65 C
             -> relay fan ON; fan OFF setelah keduanya turun melewati hysteresis
  - Relay  : eksekutor untuk lampu dan fan

Proses ini TERPISAH dari pi_camera_alarm_agent.py (stream kamera + DFPlayer),
jadi kalau salah satu crash, yang lain tetap jalan.

Cara pakai:
    python3 app/environment_controller.py            # hardware asli di Pi 5
    ENV_SIMULATION=1 python3 app/environment_controller.py   # tanpa hardware
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from datetime import datetime, timezone
from typing import Callable, Optional

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.settings import (  # noqa: E402
    CAMERA_ID,
    CPU_TEMP_ENABLED,
    CPU_TEMP_HYSTERESIS_C,
    CPU_TEMP_ON_C,
    DHT22_GPIO,
    DHT22_MAX_CONSECUTIVE_FAILURES,
    DHT22_READ_INTERVAL,
    ENV_LOOP_INTERVAL,
    ENV_MQTT_PUBLISH,
    ENV_PUBLISH_INTERVAL,
    ENV_SIMULATION,
    RUN_DIR,
    ENV_STATUS_INTERVAL,
    ENV_TOPIC,
    FAN_ON_WHEN_SENSOR_FAILS,
    FAN_TEMP_HYSTERESIS_C,
    FAN_TEMP_ON_C,
    LDR_DARK_CONFIRM_SECONDS,
    LDR_DARK_LEVEL,
    LDR_ADC_DARK_ON,
    LDR_ADC_LIGHT_OFF,
    LDR_DARK_IS_HIGH,
    LDR_GPIO,
    LDR_MODE,
    LDR_SERIAL_BAUD,
    LDR_SERIAL_PORT,
    LDR_STALE_SECONDS,
    LDR_LIGHT_CONFIRM_SECONDS,
    MQTT_HOST,
    MQTT_PASSWORD,
    MQTT_PORT,
    MQTT_TLS_ENABLED,
    MQTT_USERNAME,
    RELAY_ACTIVE_LOW,
    RELAY_FAN_GPIO,
    RELAY_LAMP_GPIO,
)
from environment_logic import DarkDetector, FanThermostat  # noqa: E402
from runtime_state import write_json_atomic  # noqa: E402


class EnvironmentController:
    """Satu siklus = baca sensor -> putuskan -> gerakkan relay (hanya jika berubah)."""

    def __init__(
        self,
        ldr,
        dht,
        lamp,
        fan,
        dark_detector: DarkDetector,
        thermostat: FanThermostat,
        cpu=None,
        cpu_thermostat: Optional[FanThermostat] = None,
        dht_interval_s: float = 3.0,
        publish: Optional[Callable[[dict], None]] = None,
        publish_interval_s: float = 10.0,
        status_interval_s: float = 0.0,
        state_writer: Optional[Callable[[dict], None]] = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
    ):
        self.ldr, self.dht, self.lamp, self.fan = ldr, dht, lamp, fan
        self.dark_detector = dark_detector
        self.thermostat = thermostat
        self.cpu = cpu
        self.cpu_thermostat = cpu_thermostat
        self.dht_interval_s = dht_interval_s
        self.publish = publish
        self.publish_interval_s = publish_interval_s
        self._clock = clock
        self._log = log
        self.status_interval_s = status_interval_s
        self.state_writer = state_writer
        self._next_status = float("-inf")
        self._next_dht = float("-inf")  # baca DHT di siklus pertama
        self._next_publish = float("-inf")
        self.humidity: Optional[float] = None
        self._ldr_stale_logged = False
        self._last_published_io = None

    def step(self) -> dict:
        now = self._clock()

        # --- LDR -> lampu ---
        # Sensor serial (ESP32) bisa belum/tidak mengirim data: status lampu
        # DITAHAN, bukan dianggap "terang" (supaya tidak salah mematikan lampu).
        ldr_fresh = getattr(self.ldr, "has_reading", lambda: True)()
        if ldr_fresh:
            self._ldr_stale_logged = False
            is_dark = self.dark_detector.update(self.ldr.is_dark(), now)
            if is_dark != self.lamp.is_on:
                self.lamp.set(is_dark)
                adc = getattr(self.ldr, "adc", None)
                shown = f", ADC {adc}" if adc is not None else ""
                self._log(f"[LAMPU] {'ON (gelap)' if is_dark else 'OFF (terang)'}{shown}")
        else:
            is_dark = bool(self.dark_detector.is_dark)
            if not self._ldr_stale_logged:
                self._ldr_stale_logged = True
                self._log("[LDR] belum ada data dari ESP32 -- status lampu ditahan")

        # --- DHT22 -> fan ---
        if now >= self._next_dht:
            self._next_dht = now + self.dht_interval_s
            reading = self.dht.read()
            temp = reading[0] if reading else None
            if reading:
                self.humidity = reading[1]
            box_fan = self.thermostat.update(temp)
            cpu_c = self.cpu.read() if self.cpu else None
            cpu_fan = self.cpu_thermostat.update(cpu_c) if self.cpu_thermostat else False
            fan_on = box_fan or cpu_fan
            if temp is None:
                self._log(
                    f"[DHT22] gagal baca ({self.thermostat.failures}/"
                    f"{self.thermostat.max_failures})"
                )
            if fan_on != self.fan.is_on:
                self.fan.set(fan_on)
                shown = f"box {temp:.1f} C" if temp is not None else "sensor box gagal"
                if cpu_c is not None:
                    shown += f", CPU {cpu_c:.1f} C"
                self._log(f"[FAN] {'ON' if fan_on else 'OFF'} ({shown})")

        state = {
            "camera_id": CAMERA_ID,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "temperature_c": self.thermostat.last_temp_c,
            "cpu_temp_c": self.cpu_thermostat.last_temp_c if self.cpu_thermostat else None,
            "humidity_pct": self.humidity,
            "ldr_adc": getattr(self.ldr, "adc", None) if ldr_fresh else None,
            "is_dark": bool(is_dark),
            "lamp_on": self.lamp.is_on,
            "fan_on": self.fan.is_on,
            "temp_sensor_ok": self.thermostat.sensor_ok,
        }
        if self.status_interval_s > 0 and now >= self._next_status:
            self._next_status = now + self.status_interval_s
            self._log(self._status_line(state))
        io_now = (self.lamp.is_on, self.fan.is_on)
        if self.publish and (io_now != self._last_published_io or now >= self._next_publish):
            # Kirim segera saat lampu/fan berubah (status di aplikasi cepat
            # berubah), selain itu berkala sebagai penyegar.
            self._next_publish = now + self.publish_interval_s
            self._last_published_io = io_now
            self.publish(state)
        if self.state_writer:
            try:
                self.state_writer(state)  # untuk web admin; tidak boleh mengganggu kontrol
            except Exception as exc:  # noqa: BLE001
                self._log(f"[STATE] gagal menulis status: {exc}")
        return state

    @staticmethod
    def _status_line(state: dict) -> str:
        def num(value, fmt):
            return format(value, fmt) if value is not None else "-"

        parts = [
            f"Suhu: {num(state['temperature_c'], '.1f')} C",
            f"RH: {num(state['humidity_pct'], '.1f')}%",
            f"LDR: {state['ldr_adc'] if state['ldr_adc'] is not None else '-'}",
            f"Fan: {'MENYALA' if state['fan_on'] else 'MATI'}",
            f"Lampu: {'MENYALA' if state['lamp_on'] else 'MATI'}",
        ]
        if state.get("cpu_temp_c") is not None:
            parts.insert(2, f"CPU: {state['cpu_temp_c']:.1f} C")
        if not state["temp_sensor_ok"]:
            parts.append("DHT22: GAGAL")
        return " | ".join(parts)

    def shutdown(self) -> None:
        for device in (self.lamp, self.fan):
            device.close()
        for device in (self.ldr, self.dht, self.cpu):
            if device:
                device.close()


def _make_mqtt_publisher():
    import paho.mqtt.client as mqtt

    client_id = f"saferise_env_{CAMERA_ID}"
    try:  # paho-mqtt 2.x
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION1, client_id=client_id, protocol=mqtt.MQTTv311)
    except AttributeError:  # paho-mqtt 1.x
        client = mqtt.Client(client_id=client_id, protocol=mqtt.MQTTv311)
    if MQTT_USERNAME:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)
    if MQTT_TLS_ENABLED:
        client.tls_set()
    client.connect_async(MQTT_HOST, MQTT_PORT, keepalive=30)
    client.loop_start()  # auto-reconnect; publish saat offline dibuang, tidak menghalangi kontrol

    def publish(state: dict) -> None:
        client.publish(ENV_TOPIC, json.dumps(state), qos=0, retain=True)

    def close() -> None:
        client.loop_stop()
        client.disconnect()

    return publish, close


def build_controller(publish=None) -> EnvironmentController:
    if ENV_SIMULATION:
        from cpu_temp import SimulatedCpuTemp
        from dht22_sensor import SimulatedDHT22
        from ldr_sensor import SimulatedLDR
        from relay import SimulatedRelay

        print("[ENV] MODE SIMULASI: sensor & relay tiruan, tidak menyentuh GPIO")
        ldr, dht = SimulatedLDR(), SimulatedDHT22()
        lamp, fan = SimulatedRelay("lampu"), SimulatedRelay("fan")
        cpu = SimulatedCpuTemp() if CPU_TEMP_ENABLED else None
    else:
        from cpu_temp import CpuTempSensor
        from dht22_sensor import DHT22Sensor
        from ldr_sensor import LDRSensor
        from relay import Relay

        # Relay dibuat PERTAMA dan dipastikan OFF; kalau sensor gagal init,
        # error muncul jelas tanpa meninggalkan relay dalam keadaan ON.
        lamp = Relay(RELAY_LAMP_GPIO, "lampu", RELAY_ACTIVE_LOW)
        fan = Relay(RELAY_FAN_GPIO, "fan", RELAY_ACTIVE_LOW)
        if LDR_MODE == "esp32_serial":
            from ldr_sensor import ESP32SerialLDR

            ldr = ESP32SerialLDR(
                LDR_SERIAL_PORT,
                LDR_SERIAL_BAUD,
                dark_on=LDR_ADC_DARK_ON,
                light_off=LDR_ADC_LIGHT_OFF,
                dark_is_high=LDR_DARK_IS_HIGH,
                stale_s=LDR_STALE_SECONDS,
            )
        elif LDR_MODE == "digital":
            if LDR_GPIO in (RELAY_LAMP_GPIO, RELAY_FAN_GPIO):
                raise ValueError(f"LDR_GPIO={LDR_GPIO} bentrok dengan pin relay")
            ldr = LDRSensor(LDR_GPIO, LDR_DARK_LEVEL)
        else:
            raise ValueError(f"LDR_MODE tidak dikenal: {LDR_MODE!r} (esp32_serial | digital)")
        dht = DHT22Sensor(DHT22_GPIO)
        cpu = CpuTempSensor() if CPU_TEMP_ENABLED else None

    return EnvironmentController(
        ldr=ldr,
        dht=dht,
        lamp=lamp,
        fan=fan,
        dark_detector=DarkDetector(LDR_DARK_CONFIRM_SECONDS, LDR_LIGHT_CONFIRM_SECONDS),
        thermostat=FanThermostat(
            on_c=FAN_TEMP_ON_C,
            hysteresis_c=FAN_TEMP_HYSTERESIS_C,
            max_failures=DHT22_MAX_CONSECUTIVE_FAILURES,
            fail_safe_on=FAN_ON_WHEN_SENSOR_FAILS,
        ),
        cpu=cpu,
        cpu_thermostat=(
            FanThermostat(CPU_TEMP_ON_C, CPU_TEMP_HYSTERESIS_C, max_failures=10**9, fail_safe_on=False)
            if cpu
            else None
        ),
        dht_interval_s=DHT22_READ_INTERVAL,
        publish=publish,
        publish_interval_s=ENV_PUBLISH_INTERVAL,
        status_interval_s=ENV_STATUS_INTERVAL,
        state_writer=lambda state: write_json_atomic(
            os.path.join(RUN_DIR, "environment.json"),
            {
                **state,
                "ldr_port": getattr(ldr, "port_in_use", None),
                "ldr_mode": LDR_MODE,
                "simulation": bool(ENV_SIMULATION),
            },
        ),
    )


def main() -> None:
    stop = {"flag": False}

    def request_stop(signum, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)  # systemctl stop

    publish, close_mqtt = (None, lambda: None)
    if ENV_MQTT_PUBLISH:
        publish, close_mqtt = _make_mqtt_publisher()
        print(f"[MQTT] publish status ke {ENV_TOPIC}")

    controller = build_controller(publish)
    print(
        f"[ENV] berjalan | LDR: {LDR_MODE}"
        + (f" (gelap >= {LDR_ADC_DARK_ON}, terang <= {LDR_ADC_LIGHT_OFF})" if LDR_MODE == "esp32_serial" else "")
        + f" | relay lampu GPIO{RELAY_LAMP_GPIO}, fan GPIO{RELAY_FAN_GPIO}"
        + f" | fan ON: box >= {FAN_TEMP_ON_C:.1f} C"
        + (f" atau CPU >= {CPU_TEMP_ON_C:.1f} C" if CPU_TEMP_ENABLED else "")
        + f" (OFF: box <= {FAN_TEMP_ON_C - FAN_TEMP_HYSTERESIS_C:.1f} C) | lampu ON saat gelap"
    )
    try:
        while not stop["flag"]:
            controller.step()
            time.sleep(ENV_LOOP_INTERVAL)
    finally:
        print("[ENV] berhenti, semua relay dimatikan")
        controller.shutdown()
        close_mqtt()


if __name__ == "__main__":
    main()
