# Web Admin SafeRise

Halaman admin di Raspberry Pi untuk: melihat semua output (deteksi, DHT22, LDR,
lampu/fan, sistem), kalibrasi zona bahaya, tes status DANGER, dan tes audio.

## Menjalankan
1. Isi `ADMIN_PASSWORD` (min 8 karakter) di `config/.env`.
2. Jalankan program deteksi:  `python app/pi_publisher_yolo_lite.py`
3. Jalankan admin (hanya pustaka standar Python):  `python app/admin_server.py`
4. Buka `http://<ip-pi>:8090`, login `ADMIN_USER` / `ADMIN_PASSWORD`.
5. Agar jalan otomatis: salin `docs/saferise-admin.service` ke
   `/etc/systemd/system/`, lalu `sudo systemctl enable --now saferise-admin`.

## Cara kerja
Admin TIDAK membuka kamera. Proses-proses saling bertukar data lewat file di `run/`:
- `environment.json` (ditulis environment_controller), `detection.json` (publisher deteksi)
- `commands/*.json` perintah dari admin, `raw.jpg` frame mentah untuk kalibrasi
Zona hasil kalibrasi disimpan di `config/zone.json` dan MENGALAHKAN
`DANGER_ZONE_POINTS` di `.env` (tombol "Pakai zona .env" menghapusnya).
Zona hanya berlaku bila ukuran gambar sama dengan `FRAME_WIDTH/FRAME_HEIGHT`.

## Keamanan
- Login memakai HTTP Basic di HTTP biasa: pakai di jaringan tepercaya atau Tailscale.
- Jangan membuka port 8090 ke internet.
- Tes DANGER dengan opsi "Kirim ke MQTT" dapat memicu notifikasi ke pengguna aplikasi.
