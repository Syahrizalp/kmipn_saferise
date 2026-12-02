# Wiring Environment Controller - Raspberry Pi 5

Gambar rangkaian: [`wiring_raspberry_pi5.png`](wiring_raspberry_pi5.png)\n\n> **Catatan:** gambar PNG/SVG masih versi lama (LDR digital di GPIO17, relay GPIO27/22). Yang berlaku adalah tabel di bawah.

Kolom **Pin fisik** = nomor di header 40-pin. Kolom **GPIO** = nomor BCM yang dipakai kode
(bisa diubah di `config/.env`).

## Tabel pin ringkas

| Modul | Pin modul | Sambungan | GPIO (BCM) | Keterangan |
|---|---|---|---|---|
| LDR | (ke ESP32) | ESP32 GPIO34 (ADC) | | LDR dibaca ESP32, bukan Pi |
| ESP32 | USB | Port USB Pi 5 | | serial `/dev/ttyUSB0`, 115200 (`LDR_SERIAL_PORT`) |
| DHT22 | VCC (+) | Pin 17 (3V3) | | |
| DHT22 | GND (-) | Pin 14 | | |
| DHT22 | DATA | Pin 7 | GPIO4 | `DHT22_GPIO` |
| Relay 4CH | VCC | rail +5V adaptor | | koil relay |
| Relay 4CH | GND | rail GND (satu dengan pin 6 Pi) | | |
| Relay 4CH | IN1 | Pin 11 | GPIO17 | CH1 = lampu, `RELAY_LAMP_GPIO` |
| Relay 4CH | IN2 | Pin 12 | GPIO18 | CH2 = kipas, `RELAY_FAN_GPIO` |
| Relay 4CH | IN3, IN4 | - | - | tidak dipakai |

Tidak bentrok dengan DFPlayer Mini (GPIO14/15 = pin 8/10) maupun I2C (GPIO2/3).
Suhu CPU Pi dibaca dari sensor internal, tanpa wiring.

## Rail di PCB lubang
Buat tiga jalur terpisah: **3V3** (dari pin 1, untuk LDR dan DHT22), **+5V adaptor**
(relay, kipas, lampu, DFPlayer), dan **GND** (adaptor, relay, DFPlayer, LDR, DHT22, serta pin 6 Pi).
Jalur +5V dan GND memakai kabel AWG 22. Jangan pernah menyambung rail 3V3 dan 5V.

## 1. LDR (ESP32 via USB) -> lampu
- LDR terhubung ke ESP32 GPIO34; ESP32 mengirim nilai ADC (0-4095) tiap baris lewat USB serial.
- Kalibrasi: terang 1200, gelap 3198 (gelap = ADC tinggi). Lampu ON saat ADC >= 2300, OFF saat ADC <= 2100.
- Jika data ESP32 berhenti > `LDR_STALE_SECONDS`, status lampu ditahan (tidak dimatikan).
- Agar bisa membuka port: `sudo usermod -aG dialout $USER` lalu login ulang.

### (Arsip) Modul LDR digital
- Pi tidak punya ADC, jadi dipakai modul LDR digital (LM393) dan dibaca lewat pin **DO**.
- Putar trimpot sampai LED DO berubah di batas terang/gelap yang diinginkan.
- Gelap -> relay CH1 ON (lampu menyala); terang -> OFF. Perubahan baru sah setelah stabil
  **10 menit** (`LDR_*_CONFIRM_SECONDS=600`). **Demo:** set 20 di `.env`.
- Jika lampu menyala di siang hari, set `LDR_DARK_LEVEL=0`. Arahkan LDR menjauh dari lampu.
- Tes: `python3 app/ldr_sensor.py`

## 2. Modul DHT22 + suhu CPU -> kipas
- Kipas ON jika **suhu box >= 30 C** (OFF di <= 28 C) **atau suhu CPU Pi >= 65 C** (OFF di <= 60 C).
  Hysteresis mencegah relay klik-klik di sekitar batas.
- Gagal baca DHT22 sesekali itu normal. Gagal 5x beruntun -> kipas ON sebagai fail-safe.
- **Demo:** set `FAN_TEMP_ON_C=32`, lalu hangatkan sensor dengan tangan.
- Tes: `python3 app/dht22_sensor.py` dan `python3 app/cpu_temp.py`

## 3. Modul Relay 4 channel
- Sisi kontrol: VCC dari rail +5V adaptor, GND ke rail GND, IN1 ke GPIO17, IN2 ke GPIO18.
  Biarkan jumper JD-VCC-VCC terpasang. Jumper trigger di **LOW** (`RELAY_ACTIVE_LOW=1`);
  jika di HIGH set 0.
- Sisi beban: pakai **COM + NO**. CH1: +5V -> COM1, NO1 -> lampu (+), lampu (-) ke rail GND.
  CH2: +5V -> COM2, NO2 -> kipas (+), kipas (-) ke rail GND.
- Lampu, kipas, relay, dan DFPlayer ditenagai adaptor 5V/3A. Raspberry Pi 5 memakai adaptor
  resmi 27W sendiri; hanya GND yang disatukan.
- Tes tanpa beban dulu: `python3 app/relay.py` (dengarkan bunyi klik).
- Kalau nanti lampu diganti 220V AC: hanya kabel FASE yang lewat COM-NO, matikan MCB saat merangkai,
  pisahkan jalur AC dari kabel sinyal, dan beri penutup terminal.

## Instalasi di Pi 5
```bash
sudo apt install -y python3-dev swig libgpiod2 liblgpio-dev
python3 -m venv .venv --system-site-packages && source .venv/bin/activate
pip install -r requirements/requirements-pi5.txt
cp config/.env.example config/.env      # sesuaikan jika perlu
python3 app/environment_controller.py
```
Coba tanpa hardware: `ENV_SIMULATION=1 python3 app/environment_controller.py`.

## Jalan otomatis saat boot (systemd)
Salin `docs/saferise-env.service` ke `/etc/systemd/system/` (sesuaikan `User` dan path), lalu:
```bash
sudo systemctl daemon-reload && sudo systemctl enable --now saferise-env
journalctl -u saferise-env -f
```
