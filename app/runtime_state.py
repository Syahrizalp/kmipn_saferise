"""Berbagi status & perintah antar proses SafeRise lewat file (stdlib saja).

Proses SafeRise berjalan terpisah (environment_controller, publisher deteksi,
web admin). Agar tidak saling mengganggu, mereka bertukar data lewat file di
RUN_DIR:

  environment.json   <- ditulis environment_controller (suhu, LDR, lampu, fan)
  detection.json     <- ditulis publisher deteksi (status, FPS, zona, dst.)
  commands/*.json    <- perintah dari web admin, dibaca & dihapus publisher
  raw.jpg            <- frame mentah (tanpa gambar overlay) untuk kalibrasi zona

Semua penulisan atomik (tulis file sementara lalu rename), jadi pembaca tidak
pernah melihat file setengah jadi.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

MAX_ZONE_POINTS = 50
MIN_ZONE_AREA = 100.0  # piksel persegi


def write_json_atomic(path: str, data: Any) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, default=str)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def read_json(path: str) -> Optional[Any]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def file_age_s(path: str) -> Optional[float]:
    try:
        return max(0.0, time.time() - os.path.getmtime(path))
    except OSError:
        return None


class CommandInbox:
    """Antrean perintah berbasis file: admin mengirim, publisher mengambil."""

    def __init__(self, directory: str):
        self.directory = directory

    def send(self, command: dict) -> str:
        cid = f"{time.time_ns()}-{uuid.uuid4().hex[:6]}"
        payload = dict(command)
        payload["id"] = cid
        write_json_atomic(os.path.join(self.directory, cid + ".json"), payload)
        return cid

    def poll(self, limit: int = 20) -> List[dict]:
        try:
            names = sorted(
                n for n in os.listdir(self.directory) if n.endswith(".json") and not n.startswith(".")
            )[:limit]
        except OSError:
            return []
        commands = []
        for name in names:
            path = os.path.join(self.directory, name)
            data = read_json(path)
            try:
                os.unlink(path)
            except OSError:
                pass
            if isinstance(data, dict):
                commands.append(data)
        return commands


# ----------------------------------------------------------------------
# Zona bahaya
# ----------------------------------------------------------------------
def _orient(a, b, c) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(p1, p2, p3, p4) -> bool:
    d1, d2 = _orient(p3, p4, p1), _orient(p3, p4, p2)
    d3, d4 = _orient(p1, p2, p3), _orient(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def validate_zone(points, width: int, height: int) -> List[List[int]]:
    """Validasi polygon zona; mengembalikan titik bulat atau raise ValueError."""
    if not isinstance(points, (list, tuple)) or not (3 <= len(points) <= MAX_ZONE_POINTS):
        raise ValueError(f"zona harus berisi 3 sampai {MAX_ZONE_POINTS} titik")
    clean: List[List[int]] = []
    for p in points:
        ok = (
            isinstance(p, (list, tuple))
            and len(p) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p)
        )
        if not ok:
            raise ValueError("format titik salah (harus [x, y])")
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x <= width - 1 and 0 <= y <= height - 1):
            raise ValueError(f"titik ({x},{y}) di luar frame {width}x{height}")
        clean.append([x, y])
    n = len(clean)
    area = abs(sum(clean[i][0] * clean[(i + 1) % n][1] - clean[(i + 1) % n][0] * clean[i][1] for i in range(n))) / 2
    if area < MIN_ZONE_AREA:
        raise ValueError("luas zona terlalu kecil")
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue  # sisi bersebelahan
            if _segments_cross(clean[i], clean[(i + 1) % n], clean[j], clean[(j + 1) % n]):
                raise ValueError("garis zona saling bersilangan")
    return clean


class ZoneStore:
    """Zona hasil kalibrasi (zone.json). Publisher memantau perubahannya."""

    def __init__(self, path: str, width: int, height: int):
        self.path, self.width, self.height = path, width, height
        self._seen = self._stamp()

    def _stamp(self):
        try:
            st = os.stat(self.path)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def load(self) -> Optional[List[List[int]]]:
        data = read_json(self.path)
        if not isinstance(data, dict):
            return None
        fw, fh = data.get("frame_width"), data.get("frame_height")
        if (fw, fh) != (self.width, self.height):
            raise ValueError(f"zona dikalibrasi untuk {fw}x{fh}, frame sekarang {self.width}x{self.height}")
        return validate_zone(data.get("points"), self.width, self.height)

    def save(self, points) -> List[List[int]]:
        clean = validate_zone(points, self.width, self.height)
        write_json_atomic(
            self.path,
            {
                "points": clean,
                "frame_width": self.width,
                "frame_height": self.height,
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        )
        return clean

    def clear(self) -> None:
        try:
            os.unlink(self.path)
        except OSError:
            pass

    def poll(self) -> Optional[dict]:
        """None kalau tidak ada perubahan; selain itu {"points": list|None, "error": str|None}.
        points=None berarti file dihapus/tidak valid -> pakai zona dari .env."""
        stamp = self._stamp()
        if stamp == self._seen:
            return None
        self._seen = stamp
        if stamp is None:
            return {"points": None, "error": None}
        try:
            return {"points": self.load(), "error": None}
        except ValueError as exc:
            return {"points": None, "error": str(exc)}


class TestOverride:
    """Status uji sementara (mis. DANGER) yang otomatis berakhir."""

    __test__ = False  # bukan kelas tes untuk pytest
    MIN_S, MAX_S = 3.0, 120.0

    def __init__(self):
        self.status: Optional[str] = None
        self.until = 0.0
        self.mqtt = False
        self.audio = False

    def start(self, status: str, duration: float, mqtt: bool, audio: bool, now: float) -> None:
        status = str(status).upper()
        if status not in ("DANGER", "NORMAL"):
            raise ValueError("status uji harus DANGER atau NORMAL")
        duration = max(self.MIN_S, min(self.MAX_S, float(duration)))
        self.status, self.until = status, now + duration
        self.mqtt, self.audio = bool(mqtt), bool(audio)

    def clear(self) -> None:
        self.status = None

    def active(self, now: float) -> bool:
        if self.status and now < self.until:
            return True
        self.status = None
        return False

    def snapshot(self, now: float) -> Optional[dict]:
        if not self.active(now):
            return None
        return {
            "status": self.status,
            "remaining_s": round(self.until - now, 1),
            "mqtt": self.mqtt,
            "audio": self.audio,
        }
