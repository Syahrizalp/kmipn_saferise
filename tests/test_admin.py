import base64
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for p in (os.path.join(ROOT, "app"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from admin_server import AdminConfig, make_server  # noqa: E402
from runtime_state import CommandInbox, TestOverride, ZoneStore, read_json, validate_zone, write_json_atomic  # noqa: E402

GOOD_ZONE = [[50, 300], [590, 300], [590, 460], [50, 460]]


class RuntimeStateTests(unittest.TestCase):
    def test_json_atomic_roundtrip_and_inbox(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "x.json")
        write_json_atomic(path, {"a": 1})
        self.assertEqual(read_json(path), {"a": 1})
        self.assertIsNone(read_json(os.path.join(d, "none.json")))
        inbox = CommandInbox(os.path.join(d, "cmds"))
        self.assertEqual(inbox.poll(), [])
        c1 = inbox.send({"type": "a"})
        c2 = inbox.send({"type": "b"})
        got = inbox.poll()
        self.assertEqual([g["type"] for g in got], ["a", "b"])
        self.assertEqual([g["id"] for g in got], [c1, c2])
        self.assertEqual(inbox.poll(), [])  # sudah dihapus

    def test_validate_zone_rules(self):
        self.assertEqual(validate_zone(GOOD_ZONE, 640, 480), GOOD_ZONE)
        for bad in (
            [[0, 0], [10, 10]],                                   # < 3 titik
            [[0, 0], [700, 0], [700, 100]],                       # di luar frame
            [[0, 0], [1, 0], [1, 1]],                             # luas terlalu kecil
            [[0, 0], [100, 100], [100, 0], [0, 100]],             # bersilangan (bow-tie)
            [["a", 1], [2, 3], [4, 5]],                           # format salah
            "bukan list",
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                validate_zone(bad, 640, 480)

    def test_zone_store_save_poll_clear_and_size_mismatch(self):
        d = tempfile.mkdtemp()
        path = os.path.join(d, "zone.json")
        store = ZoneStore(path, 640, 480)
        self.assertIsNone(store.poll())
        store.save(GOOD_ZONE)
        change = store.poll()
        self.assertEqual(change, {"points": GOOD_ZONE, "error": None})
        self.assertIsNone(store.poll())  # tidak berubah lagi
        store.clear()
        self.assertEqual(store.poll(), {"points": None, "error": None})
        # ukuran frame berbeda -> ditolak dengan pesan jelas
        ZoneStore(path, 640, 480).save(GOOD_ZONE)
        other = ZoneStore(path, 1280, 768)
        with self.assertRaises(ValueError) as ctx:      # pemuatan awal (saat publisher start)
            other.load()
        self.assertIn("640x480", str(ctx.exception))
        ZoneStore(path, 640, 480).save([[60, 300], [590, 300], [590, 460], [60, 460]])
        change = other.poll()                            # perubahan saat berjalan
        self.assertIsNone(change["points"])
        self.assertIn("640x480", change["error"])

    def test_override_expiry(self):
        o = TestOverride()
        o.start("danger", 10, True, False, now=100.0)
        self.assertTrue(o.active(105.0))
        self.assertEqual(o.snapshot(105.0)["status"], "DANGER")
        self.assertFalse(o.active(111.0))
        self.assertIsNone(o.snapshot(111.0))
        with self.assertRaises(ValueError):
            o.start("BOGUS", 10, False, False, now=0)
        o.start("NORMAL", 9999, False, False, now=0)
        self.assertEqual(o.until, TestOverride.MAX_S)


class AdminServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.cfg = AdminConfig(
            host="127.0.0.1", port=0, user="admin", password="rahasia-kuat-123",
            run_dir=os.path.join(cls.tmp, "run"), zone_file=os.path.join(cls.tmp, "zone.json"),
            frame_width=640, frame_height=480, mjpeg_port=8080, camera_id="CAM05", capture_timeout=1.5,
        )
        cls.server = make_server(cls.cfg)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.inbox = CommandInbox(os.path.join(cls.cfg.run_dir, "commands"))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def req(self, method, path, body=None, auth=True, xrw=True, password=None):
        headers = {}
        if auth:
            token = base64.b64encode(f"admin:{password or self.cfg.password}".encode()).decode()
            headers["Authorization"] = "Basic " + token
        if xrw:
            headers["X-Requested-With"] = "saferise-admin"
        data = json.dumps(body).encode() if body is not None else (b"{}" if method == "POST" else None)
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=10) as resp:
                return resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as err:
            return err.code, err.read(), err.headers

    def test_auth_required_and_wrong_password(self):
        self.assertEqual(self.req("GET", "/api/state", auth=False)[0], 401)
        self.assertEqual(self.req("GET", "/api/state", password="salah-salah")[0], 401)
        self.assertEqual(self.req("GET", "/api/state")[0], 200)

    def test_ui_served(self):
        code, body, headers = self.req("GET", "/")
        self.assertEqual(code, 200)
        self.assertIn(b"SafeRise Admin", body)
        self.assertIn("text/html", headers["Content-Type"])

    def test_state_merges_files(self):
        write_json_atomic(self.cfg.env_file, {"temperature_c": 31.2, "lamp_on": True})
        write_json_atomic(self.cfg.detection_file, {"status": "NORMAL", "fps": 9.5})
        state = json.loads(self.req("GET", "/api/state")[1])
        self.assertEqual(state["env"]["temperature_c"], 31.2)
        self.assertEqual(state["detection"]["fps"], 9.5)
        self.assertLess(state["env_age_s"], 5)
        self.assertEqual(state["config"]["frame_width"], 640)
        self.assertIn("cpu_temp_c", state["system"])

    def test_post_needs_csrf_header(self):
        self.assertEqual(self.req("POST", "/api/test/clear", xrw=False)[0], 403)

    def test_zone_save_validation_and_reset(self):
        code, body, _ = self.req("POST", "/api/zone", {"points": GOOD_ZONE, "frame_width": 640, "frame_height": 480})
        self.assertEqual(code, 200, body)
        self.assertEqual(read_json(self.cfg.zone_file)["points"], GOOD_ZONE)
        code, body, _ = self.req("POST", "/api/zone", {"points": GOOD_ZONE, "frame_width": 1280, "frame_height": 768})
        self.assertEqual(code, 400)
        self.assertIn("FRAME_WIDTH", json.loads(body)["error"])
        code, _, _ = self.req("POST", "/api/zone", {"points": [[0, 0], [100, 100], [100, 0], [0, 100]], "frame_width": 640, "frame_height": 480})
        self.assertEqual(code, 400)
        self.assertEqual(json.loads(self.req("GET", "/api/zone")[1])["saved"]["points"], GOOD_ZONE)
        self.assertEqual(self.req("POST", "/api/zone/reset")[0], 200)
        self.assertFalse(os.path.exists(self.cfg.zone_file))

    def test_commands_are_queued(self):
        self.inbox.poll()
        self.assertEqual(self.req("POST", "/api/test", {"status": "danger", "duration": 20, "mqtt": False, "audio": True})[0], 200)
        self.assertEqual(self.req("POST", "/api/test", {"status": "BOGUS"})[0], 400)
        self.assertEqual(self.req("POST", "/api/audio", {"action": "play", "track": 2})[0], 200)
        self.assertEqual(self.req("POST", "/api/audio", {"action": "play", "track": 500})[0], 400)
        self.assertEqual(self.req("POST", "/api/test/clear")[0], 200)
        cmds = self.inbox.poll()
        self.assertEqual([c["type"] for c in cmds], ["test_status", "audio", "clear_test"])
        self.assertEqual(cmds[0]["status"], "DANGER")
        self.assertTrue(cmds[0]["audio"] and not cmds[0]["mqtt"])

    def test_capture_timeout_and_success(self):
        code, body, _ = self.req("POST", "/api/capture")
        self.assertEqual(code, 504)
        self.assertIn("Publisher", json.loads(body)["error"])

        stop = threading.Event()

        def fake_publisher():
            while not stop.is_set():
                for cmd in self.inbox.poll():
                    if cmd.get("type") == "capture_raw":
                        with open(self.cfg.raw_file, "wb") as fh:
                            fh.write(b"\xff\xd8fakejpeg\xff\xd9")
                time.sleep(0.05)

        thread = threading.Thread(target=fake_publisher, daemon=True)
        thread.start()
        try:
            code, body, headers = self.req("POST", "/api/capture")
        finally:
            stop.set()
            thread.join(timeout=2)
        self.assertEqual(code, 200)
        self.assertEqual(headers["Content-Type"], "image/jpeg")
        self.assertTrue(body.startswith(b"\xff\xd8"))

    def test_logs_unit_whitelist(self):
        self.assertEqual(self.req("GET", "/api/logs?unit=ssh")[0], 400)
        self.assertEqual(self.req("GET", "/api/logs?unit=saferise-env")[0], 200)


if __name__ == "__main__":
    unittest.main()
