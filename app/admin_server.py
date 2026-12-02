"""
SafeRise - Web Admin (Raspberry Pi)
===================================

Halaman web untuk admin:
  - Ringkasan  : status deteksi, sensor (DHT22, LDR), lampu/fan, sistem, live view
  - Kalibrasi  : gambar zona bahaya langsung di atas gambar kamera
  - Tes        : simulasi status DANGER/NORMAL, tes audio DFPlayer
  - Log        : output service (journalctl)

Hanya memakai pustaka standar Python (tanpa Flask) supaya ringan. Admin TIDAK
membuka kamera: ia membaca status dari file yang ditulis proses lain dan
mengirim perintah lewat file (lihat runtime_state.py).

Jalankan:
    ADMIN_PASSWORD=isi_password_kuat python3 app/admin_server.py
lalu buka  http://<ip-pi>:8090  (login: ADMIN_USER / ADMIN_PASSWORD).

KEAMANAN: login memakai HTTP Basic di HTTP biasa. Pakai hanya di jaringan
tepercaya atau lewat Tailscale; JANGAN dibuka ke internet.
"""
from __future__ import annotations

import base64
import hmac
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(APP_DIR, ".."))
for _p in (APP_DIR, PROJECT_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from net_info import get_lan_ip  # noqa: E402
from runtime_state import CommandInbox, ZoneStore, file_age_s, read_json  # noqa: E402

LOG_UNITS = ("saferise-env", "saferise-admin", "saferise-detect")
MAX_BODY = 64 * 1024


@dataclass
class AdminConfig:
    host: str
    port: int
    user: str
    password: str
    run_dir: str
    zone_file: str
    frame_width: int
    frame_height: int
    mjpeg_port: int
    camera_id: str
    audio_enabled: bool = False
    capture_timeout: float = 4.0

    @property
    def env_file(self) -> str:
        return os.path.join(self.run_dir, "environment.json")

    @property
    def detection_file(self) -> str:
        return os.path.join(self.run_dir, "detection.json")

    @property
    def raw_file(self) -> str:
        return os.path.join(self.run_dir, "raw.jpg")


# ----------------------------------------------------------------------
# Informasi sistem
# ----------------------------------------------------------------------
_service_cache: dict = {}
_service_lock = threading.Lock()


def service_state(unit: str) -> str:
    now = time.time()
    with _service_lock:
        cached = _service_cache.get(unit)
        if cached and now - cached[0] < 5:
            return cached[1]
    try:
        out = subprocess.run(
            ["systemctl", "is-active", unit], capture_output=True, text=True, timeout=2
        ).stdout.strip() or "unknown"
    except Exception:
        out = "unknown"
    with _service_lock:
        _service_cache[unit] = (now, out)
    return out


def system_info() -> dict:
    info: dict = {}
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as fh:
            info["cpu_temp_c"] = round(int(fh.read().strip()) / 1000, 1)
    except Exception:
        info["cpu_temp_c"] = None
    try:
        info["load"] = [round(v, 2) for v in os.getloadavg()]
    except Exception:
        info["load"] = None
    try:
        mem = {}
        with open("/proc/meminfo") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    mem[key] = int(rest.split()[0]) / 1024
        info["mem_total_mb"] = round(mem["MemTotal"])
        info["mem_used_mb"] = round(mem["MemTotal"] - mem["MemAvailable"])
    except Exception:
        info["mem_total_mb"] = info["mem_used_mb"] = None
    try:
        usage = shutil.disk_usage("/")
        info["disk_total_gb"] = round(usage.total / 1e9, 1)
        info["disk_free_gb"] = round(usage.free / 1e9, 2)
    except Exception:
        info["disk_total_gb"] = info["disk_free_gb"] = None
    try:
        with open("/proc/uptime") as fh:
            info["uptime_s"] = int(float(fh.read().split()[0]))
    except Exception:
        info["uptime_s"] = None
    try:
        info["hostname"] = socket.gethostname()
        info["ip"] = get_lan_ip()
    except Exception:
        info["hostname"] = info["ip"] = None
    return info


def build_state(cfg: AdminConfig) -> dict:
    return {
        "now": time.time(),
        "config": {
            "camera_id": cfg.camera_id,
            "frame_width": cfg.frame_width,
            "frame_height": cfg.frame_height,
            "mjpeg_port": cfg.mjpeg_port,
            "audio_enabled": cfg.audio_enabled,
        },
        "env": read_json(cfg.env_file),
        "env_age_s": file_age_s(cfg.env_file),
        "detection": read_json(cfg.detection_file),
        "detection_age_s": file_age_s(cfg.detection_file),
        "system": system_info(),
        "services": {"saferise-env": service_state("saferise-env")},
    }


# ----------------------------------------------------------------------
# HTTP handler
# ----------------------------------------------------------------------
class AdminHandler(BaseHTTPRequestHandler):
    server_version = "SafeRiseAdmin/1.0"
    cfg: AdminConfig
    ui_path: str
    inbox: CommandInbox
    zones: ZoneStore

    def log_message(self, fmt, *args):  # log ringkas
        sys.stderr.write("[ADMIN] %s %s\n" % (self.address_string(), fmt % args))

    # -- util -----------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, default=str).encode("utf-8"))

    def _authorized(self) -> bool:
        header = self.headers.get("Authorization", "")
        if not header.startswith("Basic "):
            return False
        try:
            user, _, password = base64.b64decode(header[6:]).decode("utf-8").partition(":")
        except Exception:
            return False
        ok_user = hmac.compare_digest(user.encode(), self.cfg.user.encode())
        ok_pass = hmac.compare_digest(password.encode(), self.cfg.password.encode())
        return ok_user and ok_pass

    def _deny(self) -> None:
        time.sleep(1.0)  # perlambat tebak password
        self._send(
            401,
            b'{"error":"login diperlukan"}',
            headers={"WWW-Authenticate": 'Basic realm="SafeRise Admin", charset="UTF-8"'},
        )

    def _body_json(self) -> Optional[dict]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if length <= 0 or length > MAX_BODY:
            return {} if length == 0 else None
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    # -- GET ------------------------------------------------------------
    def do_GET(self):
        if not self._authorized():
            return self._deny()
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            try:
                with open(self.ui_path, "rb") as fh:
                    return self._send(200, fh.read(), "text/html; charset=utf-8")
            except OSError:
                return self._json(500, {"error": "admin_ui.html tidak ditemukan"})
        if url.path == "/api/state":
            return self._json(200, build_state(self.cfg))
        if url.path == "/api/zone":
            detection = read_json(self.cfg.detection_file) or {}
            return self._json(
                200,
                {
                    "saved": read_json(self.cfg.zone_file),
                    "active": detection.get("zone_points"),
                    "source": detection.get("zone_source"),
                    "zone_error": detection.get("zone_error"),
                    "frame": {"width": self.cfg.frame_width, "height": self.cfg.frame_height},
                },
            )
        if url.path == "/api/logs":
            return self._logs(parse_qs(url.query))
        return self._json(404, {"error": "tidak ditemukan"})

    def _logs(self, query: dict) -> None:
        unit = (query.get("unit") or ["saferise-env"])[0]
        if unit not in LOG_UNITS:
            return self._json(400, {"error": "unit tidak diizinkan"})
        try:
            lines = max(10, min(300, int((query.get("n") or ["80"])[0])))
        except ValueError:
            lines = 80
        try:
            res = subprocess.run(
                ["journalctl", "-u", unit, "-n", str(lines), "--no-pager", "-o", "short-iso"],
                capture_output=True, text=True, timeout=6,
            )
            text = res.stdout.strip()
            if res.returncode != 0 or not text:
                text = (res.stderr.strip() or "Tidak ada log. Jika user ini belum boleh membaca jurnal: "
                        "sudo usermod -aG systemd-journal $USER lalu login ulang.")
            return self._json(200, {"unit": unit, "text": text})
        except Exception as exc:
            return self._json(200, {"unit": unit, "text": f"journalctl tidak tersedia: {exc}"})

    # -- POST -----------------------------------------------------------
    def do_POST(self):
        if not self._authorized():
            return self._deny()
        if self.headers.get("X-Requested-With") != "saferise-admin":
            return self._json(403, {"error": "header X-Requested-With wajib"})
        path = urlparse(self.path).path
        body = self._body_json()
        if body is None:
            return self._json(400, {"error": "JSON tidak valid"})

        if path == "/api/capture":
            return self._capture()
        if path == "/api/zone":
            try:
                fw, fh = body.get("frame_width"), body.get("frame_height")
                if (fw, fh) != (self.cfg.frame_width, self.cfg.frame_height):
                    raise ValueError(
                        f"ukuran gambar {fw}x{fh} tidak sama dengan FRAME_WIDTH/FRAME_HEIGHT "
                        f"({self.cfg.frame_width}x{self.cfg.frame_height}) di .env"
                    )
                points = self.zones.save(body.get("points"))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, {"ok": True, "points": points})
        if path == "/api/zone/reset":
            self.zones.clear()
            return self._json(200, {"ok": True})
        if path == "/api/test":
            status = str(body.get("status", "")).upper()
            if status not in ("DANGER", "NORMAL"):
                return self._json(400, {"error": "status harus DANGER atau NORMAL"})
            try:
                duration = float(body.get("duration", 15))
            except (TypeError, ValueError):
                return self._json(400, {"error": "durasi harus angka"})
            cid = self.inbox.send({
                "type": "test_status", "status": status, "duration": duration,
                "mqtt": bool(body.get("mqtt")), "audio": bool(body.get("audio")),
            })
            return self._json(200, {"ok": True, "command_id": cid})
        if path == "/api/test/clear":
            return self._json(200, {"ok": True, "command_id": self.inbox.send({"type": "clear_test"})})
        if path == "/api/audio":
            action = str(body.get("action", ""))
            try:
                track = int(body.get("track", 1))
            except (TypeError, ValueError):
                return self._json(400, {"error": "track harus angka"})
            if action not in ("play", "stop") or not (1 <= track <= 99):
                return self._json(400, {"error": "action play/stop dan track 1-99"})
            cid = self.inbox.send({"type": "audio", "action": action, "track": track})
            return self._json(200, {"ok": True, "command_id": cid})
        return self._json(404, {"error": "tidak ditemukan"})

    def _capture(self) -> None:
        raw = self.cfg.raw_file
        started = time.time()
        self.inbox.send({"type": "capture_raw"})
        deadline = started + self.cfg.capture_timeout
        while time.time() < deadline:
            try:
                if os.path.getmtime(raw) >= started:
                    with open(raw, "rb") as fh:
                        return self._send(200, fh.read(), "image/jpeg")
            except OSError:
                pass
            time.sleep(0.1)
        self._json(504, {"error": "Publisher deteksi tidak merespons. Pastikan pi_publisher_yolo_lite.py sedang berjalan."})


def make_server(cfg: AdminConfig, ui_path: Optional[str] = None) -> ThreadingHTTPServer:
    handler = type(
        "BoundAdminHandler",
        (AdminHandler,),
        {
            "cfg": cfg,
            "ui_path": ui_path or os.path.join(APP_DIR, "admin_ui.html"),
            "inbox": CommandInbox(os.path.join(cfg.run_dir, "commands")),
            "zones": ZoneStore(cfg.zone_file, cfg.frame_width, cfg.frame_height),
        },
    )
    server = ThreadingHTTPServer((cfg.host, cfg.port), handler)
    server.daemon_threads = True
    return server


def main() -> None:
    from config.settings import (
        ADMIN_HOST, ADMIN_PASSWORD, ADMIN_PORT, ADMIN_USER, AUDIO_ENABLED, CAMERA_ID,
        FRAME_HEIGHT, FRAME_WIDTH, MJPEG_PORT, RUN_DIR, ZONE_FILE,
    )

    if len(ADMIN_PASSWORD) < 8:
        print("[ADMIN] ADMIN_PASSWORD belum diisi atau kurang dari 8 karakter di config/.env.")
        print("        Isi dulu (password kuat), lalu jalankan lagi. Admin tidak mau jalan tanpa password.")
        sys.exit(1)

    cfg = AdminConfig(
        host=ADMIN_HOST, port=ADMIN_PORT, user=ADMIN_USER, password=ADMIN_PASSWORD,
        run_dir=RUN_DIR, zone_file=ZONE_FILE, frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT,
        mjpeg_port=MJPEG_PORT, camera_id=CAMERA_ID, audio_enabled=AUDIO_ENABLED,
    )
    server = make_server(cfg)
    print(f"[ADMIN] berjalan di http://{get_lan_ip()}:{cfg.port}  (user: {cfg.user})")
    print("[ADMIN] Hanya untuk jaringan tepercaya / Tailscale. Tekan Ctrl+C untuk berhenti.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
