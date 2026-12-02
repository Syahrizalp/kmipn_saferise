"""
Diagnosis DFPlayer Mini: menanyakan langsung ke modul dan menjelaskan hasilnya.

Jalankan SETELAH menghentikan program deteksi (supaya port serial tidak dipakai
dua program):
    sudo systemctl stop saferise-detect        # kalau dijalankan sebagai service
    python3 scripts/check_dfplayer.py --port /dev/serial0
    python3 scripts/check_dfplayer.py --port /dev/ttyAMA0   # kalau serial0 tidak ada

Kode perintah mengikuti datasheet DFPlayer Mini (0x3F init, 0x40 error, 0x41 ACK,
0x43 volume, 0x47 jumlah file TF). Belum diuji dengan perangkat keras asli oleh
penulis skrip: kalau ada klon DFPlayer yang tidak membalas query, skrip tetap
memutar track uji sehingga Anda bisa mendengarnya.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))

import serial  # noqa: E402

from dfplayer import (  # noqa: E402
    CMD_PLAY_TRACK, CMD_RESET, CMD_SET_VOLUME, build_packet, parse_frames,
)

ERRORS = {
    0x01: "modul sibuk / kartu SD belum terbaca",
    0x02: "modul sedang sleep",
    0x03: "kesalahan penerimaan serial",
    0x04: "checksum salah",
    0x05: "nomor track di luar jumlah file di SD",
    0x06: "file tidak ditemukan",
    0x08: "gagal membaca kartu SD",
    0x09: "masuk mode sleep",
}


def collect(ser, seconds):
    end = time.time() + seconds
    data = b""
    while time.time() < end:
        data += ser.read(64)
    return parse_frames(data)


def ask(ser, cmd, p1=0, p2=0, feedback=0, wait=0.8):
    ser.reset_input_buffer()
    ser.write(build_packet(cmd, p1, p2, feedback))
    return collect(ser, wait)


def main():
    ap = argparse.ArgumentParser(description="Diagnosis DFPlayer Mini")
    ap.add_argument("--port", default="/dev/serial0")
    ap.add_argument("--track", type=int, default=1)
    ap.add_argument("--volume", type=int, default=20)
    args = ap.parse_args()

    print(f"[1] Membuka port {args.port} @ 9600 ...")
    try:
        ser = serial.Serial(args.port, 9600, timeout=0.2)
    except Exception as exc:
        print(f"    GAGAL: {exc}")
        print("    -> Cek: ls -l /dev/serial0 /dev/ttyAMA0 | UART aktif? (sudo raspi-config nonint do_serial_hw 0)")
        print("            console serial mati? (sudo raspi-config nonint do_serial_cons 1) | user ada di grup dialout? (groups)")
        sys.exit(1)
    print("    port terbuka")

    print("[2] Reset modul dan menunggu laporan inisialisasi (maks 4 dtk) ...")
    ser.reset_input_buffer()
    ser.write(build_packet(CMD_RESET))
    frames = collect(ser, 4.0)
    answered = bool(frames)
    sd_online = None
    for fr in frames:
        if fr["cmd"] == 0x3F:
            sd_online = bool(fr["param2"] & 0x02)
    print(f"    frame diterima: {len(frames)}" + (f" | kartu SD terdeteksi: {sd_online}" if sd_online is not None else ""))

    print("[3] Query volume dan jumlah file ...")
    vol = [f for f in ask(ser, 0x43) if f["cmd"] == 0x43]
    files = [f for f in ask(ser, 0x47) if f["cmd"] == 0x47]
    answered = answered or bool(vol) or bool(files)
    n_files = (files[0]["param1"] << 8 | files[0]["param2"]) if files else None
    print(f"    volume: {vol[0]['param2'] if vol else 'tidak menjawab'} | jumlah file di SD: {n_files if n_files is not None else 'tidak menjawab'}")

    print(f"[4] Set volume {args.volume} lalu putar track {args.track} (dengarkan speaker) ...")
    ask(ser, CMD_SET_VOLUME, 0, max(0, min(30, args.volume)), wait=0.3)
    reply = ask(ser, CMD_PLAY_TRACK, 0, args.track & 0xFF, feedback=1, wait=1.0)
    errors = [f for f in reply if f["cmd"] == 0x40]
    acks = [f for f in reply if f["cmd"] == 0x41]
    if errors:
        print(f"    DFPlayer melaporkan ERROR: {ERRORS.get(errors[0]['param2'], hex(errors[0]['param2']))}")
    elif acks:
        print("    DFPlayer menerima perintah putar (ACK)")
    else:
        print("    tidak ada ACK/error")
    time.sleep(4)
    ser.close()

    print("\n=== KESIMPULAN ===")
    if not answered:
        print("DFPlayer TIDAK MENJAWAB sama sekali. Periksa: (a) kabel TX/RX tidak tertukar:")
        print("  DFPlayer RX <- Pi TX GPIO14 (pin 8, lewat resistor 1k) ; DFPlayer TX -> Pi RX GPIO15 (pin 10)")
        print("  (b) GND Pi dan DFPlayer menyatu, VCC DFPlayer 5V (c) port benar (coba --port /dev/ttyAMA0)")
        print("  (d) klon DFPlayer tertentu tidak membalas query: kalau saat langkah 4 terdengar suara, abaikan pesan ini")
    elif sd_online is False or n_files in (0, None) and not acks:
        print("DFPlayer menjawab, tapi KARTU SD bermasalah: format FAT32, kapasitas <= 32 GB, file MP3 di root,")
        print("  salin SATU PER SATU berurutan (0001.mp3, 0002.mp3 ...).")
    elif errors:
        print("DFPlayer menjawab tapi menolak memutar: lihat pesan ERROR di langkah 4 (nomor track / file / kartu).")
    else:
        print("Komunikasi dengan DFPlayer BERHASIL. Kalau tetap tidak ada suara, masalahnya di KELUARAN AUDIO:")
        print("  - Pakai SPK_1/SPK_2 + speaker 3 W, atau DAC_L/DAC_R + penguat/speaker aktif")
        print("  - Naikkan volume (--volume 25), cek GND audio menyatu, dan catu 5V cukup kuat")


if __name__ == "__main__":
    main()
