"""Uji integrasi publisher deteksi (lite) + web admin, dengan kamera/YOLO/MQTT TIRUAN.

Menjalankan main() asli dari app/pi_publisher_yolo_lite.py selama ~10 detik dan
memeriksa: capture_raw, zona hasil kalibrasi (zone.json) berlaku tanpa restart,
mode tes DANGER (tanpa kirim MQTT), dan status detection.json.
Dilewati otomatis kalau numpy/cv2 tidak tersedia.
"""
import json
import os
import sys
import tempfile
import time
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP = os.path.join(ROOT, "app")

try:
    import cv2
    import numpy as np
    HAVE_DEPS = True
except Exception:  # pragma: no cover
    HAVE_DEPS = False

ZONE_ENV = [[234, 338], [332, 330], [422, 318], [514, 300], [562, 294], [632, 288], [638, 462], [634, 476], [596, 478], [248, 478], [232, 364], [228, 350]]
FAR_ZONE = [[10, 10], [100, 10], [100, 100], [10, 100]]


class _W:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Vec:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return self.v


class _Boxes:
    cls = [0]
    conf = [0.9]
    xyxy = [_Vec([350.0, 250.0, 450.0, 410.0])]

    def __len__(self):
        return 1


class _Result:
    def __init__(self):
        xy = np.zeros((17, 2), dtype=np.float32)
        xy[:, 0] = 400.0
        xy[:, 1] = np.linspace(260, 400, 17)
        xy[15] = [390.0, 400.0]   # pergelangan kaki kiri  (di dalam zona .env)
        xy[16] = [410.0, 400.0]   # pergelangan kaki kanan
        self.boxes = _Boxes()
        self.keypoints = types.SimpleNamespace(xy=[_W(xy)], conf=[_W(np.full(17, 0.9, dtype=np.float32))])


class _Model:
    def predict(self, frame, **kwargs):
        return [_Result()]


@unittest.skipUnless(HAVE_DEPS, "numpy/cv2 tidak tersedia")
class PublisherHarness(unittest.TestCase):
    def test_admin_flow_end_to_end(self):
        tmp = tempfile.mkdtemp()
        env = {
            "RUN_DIR": os.path.join(tmp, "run"), "ZONE_FILE": os.path.join(tmp, "zone.json"),
            "FRAME_WIDTH": "640", "FRAME_HEIGHT": "480", "MJPEG_ENABLED": "0", "AUDIO_ENABLED": "0",
            "MQTT_PASSWORD": "x", "MOTION_GATING_ENABLED": "0", "PROCESS_EVERY_N_FRAMES": "1",
            "DANGER_CONSECUTIVE_FRAMES": "3", "DANGER_ZONE_POINTS": json.dumps(ZONE_ENV),
            "SHOW_PREVIEW": "0", "CAMERA_BACKEND": "picamera2",
        }
        for key, value in env.items():
            os.environ[key] = value

        published = []

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            def publish(self, topic, payload=None, *a, **k):
                published.append((time.time(), topic, payload))

            def is_connected(self):
                return True

            def __getattr__(self, name):
                return lambda *a, **k: None

        paho = types.ModuleType("paho")
        paho_mqtt = types.ModuleType("paho.mqtt")
        client_mod = types.ModuleType("paho.mqtt.client")
        client_mod.Client, client_mod.MQTTv311 = FakeClient, 4
        client_mod.CallbackAPIVersion = types.SimpleNamespace(VERSION1=1)
        paho.mqtt, paho_mqtt.client = paho_mqtt, client_mod
        ultra = types.ModuleType("ultralytics")
        ultra.YOLO = lambda *a, **k: _Model()
        try:
            import serial  # noqa: F401
        except ImportError:
            fake_serial = types.ModuleType("serial")
            fake_serial.Serial, fake_serial.SerialException = object, Exception
            sys.modules["serial"] = fake_serial
        for name, mod in (("paho", paho), ("paho.mqtt", paho_mqtt), ("paho.mqtt.client", client_mod), ("ultralytics", ultra)):
            sys.modules[name] = mod
        for path in (APP, ROOT):
            if path not in sys.path:
                sys.path.insert(0, path)
        for mod_name in [m for m in list(sys.modules) if m in ("config.settings", "pi_publisher_yolo_lite")]:
            del sys.modules[mod_name]

        import pi_publisher_yolo_lite as lite
        from runtime_state import CommandInbox, ZoneStore, read_json

        inbox = CommandInbox(os.path.join(env["RUN_DIR"], "commands"))
        zones = ZoneStore(env["ZONE_FILE"], 640, 480)
        det_path = os.path.join(env["RUN_DIR"], "detection.json")
        snaps = []
        start = [None]
        done = set()
        pub_count = {}

        class FakeCam:
            def read(self):
                if start[0] is None:
                    start[0] = time.time()
                t = time.time() - start[0]
                time.sleep(0.03)
                step = lambda name, at: (name not in done and t >= at and not done.add(name))
                if step("capture", 0.3):
                    inbox.send({"type": "capture_raw"})
                if step("zone_far", 2.0):
                    zones.save(FAR_ZONE)
                if step("test_on", 4.5):
                    pub_count["before"] = sum(1 for _, _, p in published if '"DANGER"' in str(p))
                    inbox.send({"type": "test_status", "status": "DANGER", "duration": 3, "mqtt": False, "audio": False})
                if step("test_check", 6.5):
                    pub_count["during"] = sum(1 for _, _, p in published if '"DANGER"' in str(p))
                if step("audio", 6.8):
                    inbox.send({"type": "audio", "action": "play", "track": 1})
                if step("zone_reset", 7.2):
                    zones.clear()
                if int(t * 4) % 2 == 0:
                    det = read_json(det_path)
                    if det:
                        snaps.append((t, det))
                if t >= 9.5:
                    raise KeyboardInterrupt
                return True, np.full((480, 640, 3), 90, dtype=np.uint8)

            def release(self):
                pass

        lite.get_camera_capture = lambda: FakeCam()
        lite.load_model = lambda: _Model()
        lite.main()

        # 1) capture_raw menghasilkan gambar bersih 640x480
        raw = cv2.imread(os.path.join(env["RUN_DIR"], "raw.jpg"))
        self.assertIsNotNone(raw)
        self.assertEqual(raw.shape[:2], (480, 640))

        # 2) fase awal: zona .env, orang di zona -> DANGER, terkirim ke MQTT (palsu)
        early = [d for t, d in snaps if t < 1.9]
        self.assertTrue(any(d["status"] == "DANGER" and d["zone_source"] == ".env" for d in early), early[-1:] )
        self.assertTrue(any("DANGER" in str(p) for _, _, p in published))

        # 3) zona hasil kalibrasi berlaku tanpa restart; orang di luar zona -> NORMAL
        mid = [d for t, d in snaps if 3.5 < t < 4.4]
        self.assertTrue(mid and all(d["zone_source"] == "zone.json" and d["status"] == "NORMAL" for d in mid), mid[-1:])
        self.assertEqual(mid[-1]["zone_points"], FAR_ZONE)

        # 4) mode tes: status DANGER ditampilkan, TANPA kirim DANGER ke MQTT
        testing = [d for t, d in snaps if 5.6 < t < 6.3]
        self.assertTrue(testing and all(d["status"] == "DANGER" and d["test"]["status"] == "DANGER" for d in testing), testing[-1:])
        self.assertEqual(pub_count["before"], pub_count["during"])

        # 5) setelah tes berakhir status kembali asli; perintah audio terjawab; zona kembali ke .env
        late = snaps[-1][1]
        self.assertIsNone(late["test"])
        self.assertEqual(late["zone_source"], ".env")
        self.assertTrue(late["last_command"]["ok"], late["last_command"])
        self.assertEqual(late["last_command"]["type"], "audio")
        self.assertEqual(late["frame_width"], 640)
        self.assertTrue(late["mqtt_connected"])


if __name__ == "__main__":
    unittest.main()
