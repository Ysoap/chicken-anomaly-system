# Demo LIVE di Laptop — PBL Ayam

Demo 25 menit, BUKAN realtime beneran. Laptop jalanin semuanya:
OBS kirim video → MediaMTX → script live → jendela berlabel.
Lag beberapa detik masih oke — yang penting jalan dan labelnya benar.

> Status 22 Nov: jalur proses (deteksi + tracking + klasifikasi +
> tampil + rekam) SUDAH teruji di VM pakai file video lokal.
> Jalur RTSP (OBS → MediaMTX → script) BELUM teruji — wajib dites
> di laptop sebelum hari H (langkah 5 di bawah).

## 1. Syarat laptop

| Butuh | Keterangan |
|---|---|
| OS | Windows 10/11, macOS, atau Linux (panduan ini pakai perintah umum; sesuaikan) |
| Python | 3.10+ (disarankan 3.11/3.12). Cek: `python --version` |
| Docker | Buat MediaMTX. Kalau tidak ada Docker, lihat "Tanpa Docker" di bawah |
| OBS Studio | Gratis, https://obsproject.com — buat kirim video ke MediaMTX |
| CPU | Minimal 4 core. Makin banyak core makin cepat (demo di CPU, tanpa GPU) |
| RAM | Minimal 8 GB |
| Disk | ~2 GB kosong (repo + model + video output) |

## 2. Install (sekali saja)

```bash
# 1. Clone repo (kalau belum ada) + tarik model VideoMAE (Git LFS)
git clone https://github.com/Ysoap/chicken-anomaly-system
cd chicken-anomaly-system
git checkout stage2/behavior-setup
git lfs pull   # butuh git-lfs terinstall

# 2. Salin 2 file yang TIDAK ada di repo (dari VM / Drive):
#    - best_final.pth  (bobot ChickenDet, ~322 MB)
#    - folder RT-DETR/rtdetrv2_pytorch  (implementasi resmi RT-DETRv2)
#    Letakkan di:
#      ~/workspace/pbl-ayam-obs-rtsp/best_final.pth
#      ~/workspace/pbl-ayam-obs-rtsp/RT-DETR/rtdetrv2_pytorch
#    ATAU di mana saja, lalu tunjuk lewat argumen/env (lihat langkah 4).

# 3. Buat venv + install dependency (CPU saja)
python -m venv .venv-live
# Windows: .venv-live\Scripts\activate
# macOS/Linux: source .venv-live/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers opencv-python supervision numpy
```

## 3. Nyalakan MediaMTX

Di folder `~/workspace/pbl-ayam-obs-rtsp/` (ada `docker-compose.yml` +
`mediamtx.yml` di sana):

```bash
docker compose up -d
```

Cek: `docker ps` — container `mediamtx` harus jalan. MediaMTX
menerima RTMP di port **1935** dan menerbitkan ulang sebagai RTSP di
port **8554**.

**Tanpa Docker:** unduh binary MediaMTX dari
https://github.com/bluenviron/mediamtx/releases, jalankan
`./mediamtx` di folder yang sama (file `mediamtx.yml` sudah ada).

## 4. Jalanin script live

```bash
# (venv masih aktif; posisi di root repo)
python backend/integration/live_demo.py
```

Itu saja — defaultnya sudah benar buat laptop:
sumber `rtsp://127.0.0.1:8554/live`, model fine-tune v2 dari repo,
video output `live_demo_output.mp4` di folder saat ini.

Opsi yang sering dipakai:

```bash
# File video lokal (tes tanpa OBS/MediaMTX):
python backend/integration/live_demo.py --source video.mp4 \
    --no-display --out /tmp/demo.mp4 --max-frames 120

# Path model tidak di tempat default:
python backend/integration/live_demo.py \
    --detector-weights D:/pbl/best_final.pth \
    --rtdetr-repo D:/pbl/RT-DETR/rtdetrv2_pytorch

# Atau lewat env (tanpa argumen panjang):
set CHICKENDET_WEIGHTS=D:/pbl/best_final.pth        # Windows
export CHICKENDET_WEIGHTS=/home/user/pbl/best_final.pth  # Linux/macOS

# Hemat CPU (deteksi lebih jarang, klasifikasi lebih jarang):
python backend/integration/live_demo.py \
    --detect-every 10 --classify-interval 4 --track-reclassify-s 10

# Lihat semua opsi:
python backend/integration/live_demo.py --help
```

## 5. Setting OBS (kirim video ke MediaMTX)

1. OBS → Settings → Stream → Service: **Custom**
2. Server: `rtmp://127.0.0.1:1935/live` — Stream Key: `live`
3. Settings → Output → Video Bitrate 1500–2500 Kbps,
   resolusi output 1280×720, Keyframe Interval 2 detik
4. Source → Media Source → pilih file klip → centang **Loop**
   (pakai klip pendek, mis. 1–2 menit, supaya 25 menit demo tinggal loop)
5. Klik **Start Streaming**, lalu jalankan script live (langkah 4).

Urutan nyala yang benar: **MediaMTX dulu → OBS streaming → script live**.

## 6. Apa yang diharapkan di layar

- Jendela **"PBL Ayam — LIVE demo"**: video + kotak tiap ayam.
- Kotak **hijau** = INGESTIVE (makan/minum), **oranye** = ACTIVE
  (gerak), **biru** = RESTING (istirahat), **putih** = belum ada label
  / benda statis.
- Teks di atas kotak: `ID <n> <LABEL> <confidence>` (mis. `ID 3 INGESTIVE 0.95`).
- Di terminal, tiap ~10 detik muncul status:
  `[  120 dtk] baca 30.0 fps | proses 0.9 fps | track aktif 8 | klip 12 | label {'RESTING': 7, 'INGESTIVE': 5}`
- Label tiap track diperbarui tiap beberapa detik (label lama tetap
  tampil di antaranya) — ini normal, bukan error.
- Video berlabel tersimpan di `live_demo_output.mp4` (buat diputar ulang
  / bukti kalau jendela live bermasalah).
- Berhenti: tekan **q** di jendela live, atau **Ctrl+C** di terminal.

## 7. Troubleshooting

| Gejala | Penyebab / solusi |
|---|---|
| `ERROR: tidak bisa membuka sumber` | MediaMTX belum jalan (`docker ps`) atau OBS belum streaming. Cek urutan langkah 5. |
| `ERROR: bobot ChickenDet tidak ditemukan` | `best_final.pth` belum disalin — lihat langkah 2, atau pakai `--detector-weights`. |
| `ERROR: repo RT-DETRv2 tidak ditemukan` | Folder `RT-DETR/rtdetrv2_pytorch` belum disalin, atau pakai `--rtdetr-repo`. |
| Jendela live tidak muncul | Laptop headless / tanpa DISPLAY: jalankan dengan `--no-display`, lihat `live_demo_output.mp4` saja. |
| Gambar patah-patah / lambat banget | Normal di CPU — terukur di VM: 0,24 frame/detik proses (laptop 4+ core diharapkan ~1 frame/detik). Naikkan `--detect-every 10` dan `--classify-interval 4`. Jangan turunkan resolusi OBS di bawah 720p (model dilatih di 720p). |
| Label lama tidak berubah | Klasifikasi memang dijeda (`--track-reclassify-s`, default 5 dtk) supaya CPU tidak penuh. Tunggu beberapa detik. |
| `Stream putus, coba sambung lagi` | OBS berhenti / MediaMTX restart. Script mencoba sambung ulang 5x; kalau gagal, cek OBS lalu jalankan ulang script. |
| ID ayam gonta-ganti | Tracking di frame rate rendah memang begitu (oklusi + ayam mirip). Bukan error fatal buat demo. |
| Semua label INGESTIVE | Diketahui: model fine-tune over-prediksi INGESTIVE di video baru (precision 12,87% di video 075). Sampaikan jujur saat demo, jangan klaim akurasi. |

## 8. Yang TIDAK dilakukan demo ini

- Bukan monitoring 24/7 (laptop harus nyala, CPU lambat).
- Tidak ada Stage 3 (sehat/dicurigai/sakit) — demo berhenti di label
  perilaku (INGESTIVE / ACTIVE / RESTING).
- Tidak ada Firebase / Telegram / aplikasi Kotlin di demo ini.
- Label = prediksi model, bisa salah (lihat tabel troubleshooting).
