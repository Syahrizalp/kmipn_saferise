"""Alamat yang diumumkan ke aplikasi mobile (live view).

Aplikasi membuat URL  http://<host>:8080/stream  dari field "ip" pada topik
saferise/camera/{id}/connection. Host bisa IP LAN (otomatis) atau nama/IP tetap
yang Anda tentukan lewat ADVERTISE_HOST (mis. IP Tailscale).
"""
from __future__ import annotations

import socket


def get_lan_ip() -> str:
    """IP LAN perangkat ini (bukan 127.0.0.1) tanpa mengirim data keluar."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def advertised_host(override: str = "", lan_ip=get_lan_ip) -> str:
    """ADVERTISE_HOST kalau diisi, jika tidak IP LAN saat ini."""
    override = (override or "").strip()
    return override if override else lan_ip()
