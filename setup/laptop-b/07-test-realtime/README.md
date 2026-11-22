# Step 7 - Tes realtime (OBS + MediaMTX + script live)

Tes ini yang paling penting sebelum hari H - dan satu-satunya
bagian yang BELUM pernah teruji (tes di VM cuma pakai file lokal).
Lakukan di laptop, dengan dua laptop satu WiFi yang sama.

## Urutan nyala (WAJIB urut)

**1. MediaMTX di laptop B (step 4 sudah disiapkan):**

```powershell
cd "C:\Users\<nama-user>\pbl-ayam\mediamtx"
docker compose up -d
docker ps
```

Pastikan container `mediamtx` jalan.

**2. OBS streaming di laptop A:**

- Settings > Stream > Service: **Custom**
- Server: `rtmp://<IP laptop B>:1935/live`
  (ganti `<IP laptop B>` dengan IPv4 laptop B - cari dengan
  `ipconfig` di laptop B, misal `192.168.1.5`)
- Stream Key: `live`
- Settings > Output: resolusi 1280x720, bitrate 1500-2500 Kbps,
  Keyframe Interval 2 detik
- Source: Media Source > pilih file klip (misal
  `Demo-091-30detik.mp4`) > centang **Loop**
- Klik **Start Streaming**. Cek tidak ada error koneksi.

**3. Script live di laptop B:**

Di PowerShell, posisi di root repo:

```powershell
cd "C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system"
.\.venv-live\Scripts\python.exe backend/integration/live_demo.py --detector-weights best_final.pth --rtdetr-repo RT-DETR\rtdetrv2_pytorch
```

## Stage 3 di tes realtime

- Default: script otomatis mencari checkpoint Stage 3, urutannya:
  argumen `--stage3-checkpoint` > env `STAGE3_CHECKPOINT` >
  `backend/stage3_anomaly/models/stage3_lstm_ae.pt` di repo.
- Kalau checkpoint ada di tempat lain, tunjuk langsung:

```powershell
.\.venv-live\Scripts\python.exe backend/integration/live_demo.py --detector-weights best_final.pth --rtdetr-repo RT-DETR\rtdetrv2_pytorch --stage3-checkpoint D:\pbl\stage3_lstm_ae.pt
```

- Matikan Stage 3 paksa (demo cuma label perilaku):

```powershell
.\.venv-live\Scripts\python.exe backend/integration/live_demo.py --detector-weights best_final.pth --rtdetr-repo RT-DETR\rtdetrv2_pytorch --no-stage3
```

- Kalau checkpoint tidak ketemu, demo tetap jalan tanpa Stage 3,
  dengan peringatan di terminal. Bukan error.

## Ciri berhasil

- Jendela **"PBL Ayam - LIVE demo"** muncul di laptop B:
  video + kotak tiap ayam + label perilaku.
- Kalau Stage 3 aktif dan track sudah punya 30 detik data, muncul
  baris ke-2 di bawah label, misal `SEHAT (PROV)` hijau atau
  `DICURIGAI - LETHARGY (PROV)` kuning.
- Terminal menampilkan status tiap ~10 detik, plus ringkasan
  Stage 3 di akhir (`sehat X dicurigai Y sakit Z [PROV]`).
- Video berlabel tersimpan di `live_demo_output.mp4`.
- Kotak listrik / feeder / drinker TIDAK berlabel.

Berhenti: tekan **q** di jendela live, atau **Ctrl+C** di terminal.

## Kalau ada masalah

- **OBS tidak connect** - cek MediaMTX jalan (`docker ps` di
  laptop B), cek IP laptop B benar, cek firewall laptop B
  mengizinkan port 1935, cek dua laptop satu WiFi.
- **Script error "tidak bisa membuka sumber"** - MediaMTX belum
  jalan atau OBS belum streaming. Cek urutan nyala di atas.
- **Jendela live tidak muncul** - jalankan dengan `--no-display`,
  lalu lihat `live_demo_output.mp4` saja.
- **Gambar patah-patah / lambat** - normal di CPU (diharapkan
  ~1 frame/detik). Hemat CPU:
  `--detect-every 10 --classify-interval 4`.
- **Status kesehatan tidak muncul-muncul** - butuh 30 detik data
  per track dulu. Tunggu.
