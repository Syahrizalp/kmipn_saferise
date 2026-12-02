import os
import sys
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_DIR = os.path.join(PROJECT_ROOT, "app")
for path in (PROJECT_ROOT, APP_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from environment_controller import EnvironmentController  # noqa: E402
from environment_logic import AdcDarkClassifier, DarkDetector, FanThermostat  # noqa: E402
from net_info import advertised_host  # noqa: E402
from ldr_sensor import ESP32SerialLDR, parse_adc, resolve_serial_port  # noqa: E402
from relay import SimulatedRelay  # noqa: E402


class DarkDetectorTests(unittest.TestCase):
    def test_first_reading_is_applied_immediately(self):
        self.assertTrue(DarkDetector().update(True, now=0))
        self.assertFalse(DarkDetector().update(False, now=0))

    def test_change_needs_confirmation_time(self):
        d = DarkDetector(dark_confirm_s=10, light_confirm_s=10)
        d.update(False, 0)                      # terang
        self.assertFalse(d.update(True, 1))     # mulai gelap
        self.assertFalse(d.update(True, 10))    # baru 9 detik
        self.assertTrue(d.update(True, 11))     # 10 detik -> sah gelap

    def test_brief_shadow_is_ignored(self):
        d = DarkDetector(dark_confirm_s=10, light_confirm_s=10)
        d.update(False, 0)
        d.update(True, 1)
        d.update(False, 5)                      # terang lagi -> batal
        self.assertFalse(d.update(True, 12))    # hitung ulang dari 12, bukan dari 1
        self.assertFalse(d.update(True, 21))
        self.assertTrue(d.update(True, 22))

    def test_dark_to_light(self):
        d = DarkDetector(dark_confirm_s=2, light_confirm_s=5)
        d.update(True, 0)
        d.update(False, 1)
        self.assertTrue(d.update(False, 5))
        self.assertFalse(d.update(False, 6))


class FanThermostatTests(unittest.TestCase):
    def test_on_at_limit_off_below_hysteresis(self):
        t = FanThermostat(on_c=40, hysteresis_c=3)
        self.assertFalse(t.update(39.9))
        self.assertTrue(t.update(40.0))
        self.assertTrue(t.update(38.0))   # zona hysteresis: tetap ON
        self.assertTrue(t.update(37.1))
        self.assertFalse(t.update(37.0))  # <= 37 -> OFF
        self.assertFalse(t.update(39.0))  # zona hysteresis: tetap OFF

    def test_single_failure_keeps_state(self):
        t = FanThermostat(on_c=40, hysteresis_c=3, max_failures=3)
        t.update(41)
        self.assertTrue(t.update(None))
        t2 = FanThermostat(on_c=40, hysteresis_c=3, max_failures=3)
        self.assertFalse(t2.update(None))

    def test_consecutive_failures_trigger_failsafe(self):
        t = FanThermostat(on_c=40, hysteresis_c=3, max_failures=3)
        t.update(30)
        t.update(None)
        t.update(None)
        self.assertFalse(t.fan_on)
        self.assertTrue(t.update(None))
        self.assertFalse(t.sensor_ok)
        t.update(30)                       # sensor pulih -> normal lagi
        self.assertFalse(t.fan_on)
        self.assertTrue(t.sensor_ok)

    def test_failsafe_can_be_disabled(self):
        t = FanThermostat(max_failures=2, fail_safe_on=False)
        for _ in range(5):
            t.update(None)
        self.assertFalse(t.fan_on)

    def test_out_of_range_reading_is_a_failure(self):
        t = FanThermostat(on_c=40, hysteresis_c=3, max_failures=1)
        self.assertTrue(t.update(150.0))
        self.assertIsNone(t.last_temp_c)


class FakeLDR:
    def __init__(self):
        self.dark = False

    def is_dark(self):
        return self.dark

    def close(self):
        pass


class FakeDHT:
    def __init__(self):
        self.value = (30.0, 50.0)

    def read(self):
        return self.value

    def close(self):
        pass


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.t = [0.0]
        self.ldr, self.dht = FakeLDR(), FakeDHT()
        self.lamp, self.fan = SimulatedRelay("lampu"), SimulatedRelay("fan")
        self.logs, self.published = [], []
        self.c = EnvironmentController(
            self.ldr, self.dht, self.lamp, self.fan,
            DarkDetector(5, 5), FanThermostat(40, 3, 3),
            dht_interval_s=3, publish=self.published.append, publish_interval_s=10,
            clock=lambda: self.t[0], log=self.logs.append,
        )

    def tick(self, seconds):
        self.t[0] += seconds
        return self.c.step()

    def test_day_to_night_cycle_controls_lamp_only(self):
        self.assertFalse(self.c.step()["lamp_on"])
        self.ldr.dark = True
        self.tick(1)
        self.assertFalse(self.lamp.is_on)          # belum 5 detik
        self.tick(5)
        self.assertTrue(self.lamp.is_on)
        self.assertFalse(self.fan.is_on)
        self.ldr.dark = False
        self.tick(1)
        self.tick(5)
        self.assertFalse(self.lamp.is_on)

    def test_overheat_cycle_controls_fan_only(self):
        self.c.step()
        self.dht.value = (42.0, 60.0)
        self.tick(3)
        self.assertTrue(self.fan.is_on)
        self.assertFalse(self.lamp.is_on)
        self.dht.value = (38.0, 60.0)
        self.tick(3)
        self.assertTrue(self.fan.is_on)            # masih di zona hysteresis
        self.dht.value = (36.0, 60.0)
        self.tick(3)
        self.assertFalse(self.fan.is_on)

    def test_dht_is_read_at_interval_not_every_tick(self):
        calls = []
        self.dht.read = lambda: calls.append(1) or (30.0, 50.0)
        self.c.step()
        self.tick(1)
        self.tick(1)
        self.assertEqual(len(calls), 1)
        self.tick(1)
        self.assertEqual(len(calls), 2)

    def test_relay_log_only_on_change(self):
        self.ldr.dark = True
        self.c.step()
        for _ in range(5):
            self.tick(1)
        self.assertEqual(sum("[LAMPU]" in m for m in self.logs), 1)

    def test_state_payload_and_publish_interval(self):
        state = self.c.step()
        for key in ("temperature_c", "humidity_pct", "is_dark", "lamp_on", "fan_on", "temp_sensor_ok"):
            self.assertIn(key, state)
        self.assertEqual(len(self.published), 1)
        self.tick(5)
        self.assertEqual(len(self.published), 1)
        self.tick(5)
        self.assertEqual(len(self.published), 2)

    def test_cpu_hot_turns_fan_on_even_if_box_is_cool(self):
        cpu = type("C", (), {"v": 50.0, "read": lambda self: self.v, "close": lambda self: None})()
        c = EnvironmentController(
            self.ldr, self.dht, self.lamp, self.fan, DarkDetector(5, 5), FanThermostat(45, 3, 3),
            cpu=cpu, cpu_thermostat=FanThermostat(65, 5, 10**9, False),
            dht_interval_s=3, clock=lambda: self.t[0], log=self.logs.append,
        )
        c.step()
        self.assertFalse(self.fan.is_on)
        cpu.v = 66.0
        self.t[0] += 3
        self.assertEqual(c.step()["cpu_temp_c"], 66.0)
        self.assertTrue(self.fan.is_on)
        cpu.v = 62.0                                # zona hysteresis
        self.t[0] += 3
        c.step()
        self.assertTrue(self.fan.is_on)
        cpu.v = 60.0
        self.t[0] += 3
        c.step()
        self.assertFalse(self.fan.is_on)

    def test_sensor_dead_turns_fan_on_failsafe(self):
        self.c.step()
        self.dht.value = None
        for _ in range(3):
            self.tick(3)
        self.assertTrue(self.fan.is_on)
        self.assertFalse(self.c.step()["temp_sensor_ok"])


class AdcAndSerialTests(unittest.TestCase):
    def test_parse_adc(self):
        self.assertEqual(parse_adc("3198\n"), 3198)
        self.assertEqual(parse_adc("LDR: 1200"), 1200)
        self.assertIsNone(parse_adc("halo"))
        self.assertIsNone(parse_adc("99999"))

    def test_hysteresis_dark_is_high(self):
        c = AdcDarkClassifier(2300, 2100, True)
        self.assertFalse(c.update(1200))
        self.assertFalse(c.update(2299))   # belum cukup gelap
        self.assertTrue(c.update(2300))
        self.assertTrue(c.update(2199))    # zona hysteresis: tetap gelap
        self.assertFalse(c.update(2100))
        self.assertFalse(c.update(2250))   # zona hysteresis: tetap terang

    def test_serial_reader_and_stale(self):
        import threading

        t = [0.0]
        done = threading.Event()

        class FakeSerial:
            lines = [b"1200\n", b"garbage\n", b"3198\n"]

            def readline(self):
                if self.lines:
                    return self.lines.pop(0)
                done.set()
                import time as _t
                _t.sleep(0.01)
                return b""

            def close(self):
                pass

        ldr = ESP32SerialLDR(serial_factory=FakeSerial, clock=lambda: t[0], stale_s=5, log=lambda m: None)
        self.assertTrue(done.wait(2))
        self.assertEqual(ldr.adc, 3198)
        self.assertTrue(ldr.has_reading())
        self.assertTrue(ldr.is_dark())
        t[0] = 10.0
        self.assertFalse(ldr.has_reading())   # data basi
        ldr.close()

    def test_controller_holds_lamp_when_ldr_has_no_data(self):
        class NoDataLDR(FakeLDR):
            adc = None

            def has_reading(self):
                return False

        t = [0.0]
        lamp, fan = SimulatedRelay("lampu"), SimulatedRelay("fan")
        lamp.on()
        c = EnvironmentController(
            NoDataLDR(), FakeDHT(), lamp, fan, DarkDetector(5, 5), FanThermostat(40, 3, 3),
            clock=lambda: t[0], log=lambda m: None,
        )
        c.step()
        self.assertTrue(lamp.is_on)            # tidak dimatikan sendiri

    def test_status_line_printed_at_interval(self):
        t = [0.0]
        logs = []
        c = EnvironmentController(
            FakeLDR(), FakeDHT(), SimulatedRelay("lampu"), SimulatedRelay("fan"),
            DarkDetector(5, 5), FanThermostat(40, 3, 3),
            dht_interval_s=3, status_interval_s=5, clock=lambda: t[0], log=logs.append,
        )
        c.step()
        t[0] = 2
        c.step()
        t[0] = 5
        c.step()
        lines = [m for m in logs if m.startswith("Suhu:")]
        self.assertEqual(len(lines), 2)
        self.assertIn("Fan: MATI", lines[0])
        self.assertIn("Lampu: MATI", lines[0])

    def test_publish_on_change_and_periodically(self):
        t = [0.0]
        sent = []
        ldr, dht = FakeLDR(), FakeDHT()
        c = EnvironmentController(
            ldr, dht, SimulatedRelay("lampu"), SimulatedRelay("fan"),
            DarkDetector(0, 0), FanThermostat(40, 3, 3),
            dht_interval_s=0, publish=sent.append, publish_interval_s=100,
            clock=lambda: t[0], log=lambda m: None,
        )
        c.step()                      # pertama: terkirim
        t[0] = 1
        c.step()                      # tidak ada perubahan: tidak terkirim
        self.assertEqual(len(sent), 1)
        ldr.dark = True
        t[0] = 2
        c.step()                      # lampu berubah: langsung terkirim
        self.assertEqual(len(sent), 2)
        self.assertTrue(sent[-1]["lamp_on"])
        t[0] = 120
        c.step()                      # penyegar berkala
        self.assertEqual(len(sent), 3)

    def test_dht22_rejects_glitch_readings(self):
        from dht22_sensor import DHT22Sensor

        sensor = DHT22Sensor.__new__(DHT22Sensor)
        sensor._last_temp, sensor._outliers = None, 0
        self.assertTrue(sensor._plausible(34.4, 63.5))
        self.assertFalse(sensor._plausible(0.0, 0.0))     # ngawur
        self.assertFalse(sensor._plausible(0.0, 40.0))    # lonjakan 34 C
        self.assertFalse(sensor._plausible(120.0, 50.0))  # di luar rentang
        self.assertTrue(sensor._plausible(34.0, 63.0))    # kembali normal
        for _ in range(2):                                # perubahan nyata bertahan
            self.assertFalse(sensor._plausible(20.0, 60.0))
        self.assertTrue(sensor._plausible(20.0, 60.0))

    def test_stale_ldr_not_reported(self):
        class StaleLDR(FakeLDR):
            adc = 3749

            def has_reading(self):
                return False

        c = EnvironmentController(
            StaleLDR(), FakeDHT(), SimulatedRelay("lampu"), SimulatedRelay("fan"),
            DarkDetector(5, 5), FanThermostat(40, 3, 3), clock=lambda: 0.0, log=lambda m: None,
        )
        self.assertIsNone(c.step()["ldr_adc"])

    def test_serial_port_follows_renumbering(self):
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            usb1 = os.path.join(d, "ttyUSB1")
            open(usb1, "w").close()
            pats = (os.path.join(d, "ttyUSB*"),)
            missing = os.path.join(d, "ttyUSB0")
            self.assertEqual(resolve_serial_port(missing, pats), usb1)   # ttyUSB0 -> ttyUSB1
            self.assertEqual(resolve_serial_port("auto", pats), usb1)
            self.assertEqual(resolve_serial_port(usb1, pats), usb1)      # port ada: dipakai
            self.assertEqual(resolve_serial_port(missing, (os.path.join(d, "x*"),)), missing)

    def test_advertised_host_override_and_fallback(self):
        self.assertEqual(advertised_host("", lan_ip=lambda: "10.1.2.3"), "10.1.2.3")
        self.assertEqual(advertised_host("  ", lan_ip=lambda: "10.1.2.3"), "10.1.2.3")
        self.assertEqual(advertised_host("100.64.0.9", lan_ip=lambda: "10.1.2.3"), "100.64.0.9")

    def test_four_final_scenarios_are_independent(self):
        ldr = ESP32SerialLDR.__new__(ESP32SerialLDR)   # tanpa thread/serial
        cls = AdcDarkClassifier(2300, 2100, True)
        thermo = FanThermostat(30, 2)
        cases = [(26, 1200, False, False), (26, 3198, False, True),
                 (32, 1200, True, False), (32, 3198, True, True)]
        for temp, adc, fan_exp, lamp_exp in cases:
            cls.update(1200)
            thermo.update(26)
            self.assertEqual(thermo.update(temp), fan_exp)
            self.assertEqual(cls.update(adc), lamp_exp)


if __name__ == "__main__":
    unittest.main()
