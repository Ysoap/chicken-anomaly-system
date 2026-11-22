# Setup Laptop B - Demo Live PBL Ayam

Laptop B adalah laptop yang jalanin AI + MediaMTX di demo live
2 Des (25 menit, bukan realtime beneran). Laptop A cuma jalanin
OBS (kirim video). Dua-duanya harus satu WiFi yang sama.

## Laptop B yang dipakai

- Windows (Atlas Playbook), device "YuiNoona"
- AMD Ryzen 5 PRO 5650U, 6 core / 12 thread
- RAM 8 GB (pas-pasan - tutup aplikasi lain saat demo)
- SSD 238 GB (sisa ~29 GB, cukup - demo butuh ~2 GB)

Syarat minimal: 4 core, RAM 8 GB, disk kosong ~2 GB.

## Urutan step (jalanin satu-satu, jangan lompat)

| Step | Folder | Isi |
|---|---|---|
| 1 | `01-install-apps/` | Install Git, Python 3.11, Docker Desktop, OBS Studio, ffmpeg, VS Code (winget) |
| 2 | `02-clone-repo/` | Clone repo (sparse) + model VideoMAE (Git LFS) + clone RT-DETR |
| 3 | `03-download-models/` | Download manual: `best_final.pth` (WAJIB) + checkpoint Stage 3 (disarankan) |
| 4 | `04-mediamtx/` | File MediaMTX + cara nyalain (`docker compose up -d`) |
| 5 | `05-venv/` | Bikin venv `.venv-live` + install dependency |
| 6 | `06-test-offline/` | Tes pakai video lokal (tanpa OBS/MediaMTX) |
| 7 | `07-test-realtime/` | Tes realtime: MediaMTX > OBS streaming > script live |

Tiap folder punya `README.md` sendiri (penjelasan singkat) dan
script `.ps1` sendiri kalau ada. Semua script aman diulang - yang
sudah selesai akan dilewati.

## Cara dapat file-file ini

Folder ini adanya di cabang `setup/laptop-b-demo` (bukan di cabang
`stage2/behavior-setup`). Dua cara:

- **Lihat / download dari GitHub:** buka repo, ganti cabang ke
  `setup/laptop-b-demo`, lalu download file `.ps1` yang dibutuhin
  (tombol Download di tiap file).
- **Clone cabang ini di laptop B:**

```powershell
git clone --branch setup/laptop-b-demo https://github.com/Ysoap/chicken-anomaly-system
```

  Isi repo hasil clone ini SAMA dengan `stage2/behavior-setup`
  (cabang ini dibuat dari sana) plus folder `setup/laptop-b/`.
  Tapi step 2 tetap checkout `stage2/behavior-setup` sesudah
  clone, seperti yang ditulis di script-nya.

## Cara jalanin script .ps1

- Klik kanan file `.ps1` > "Run with PowerShell" (pilih
  "Run as administrator" kalau ada).
- Atau di PowerShell sebagai Administrator:

```powershell
powershell -ExecutionPolicy Bypass -File .\nama-script.ps1
```

## Checklist verifikasi (sesudah step 1-5)

Centang kalau filenya ada di laptop B:

- [ ] Repo + `live_demo.py`:
  `pbl-ayam\chicken-anomaly-system\backend\integration\live_demo.py`
- [ ] Model VideoMAE fine-tune:
  `...\backend\stage2_behavior\models_finetune\model.safetensors`
- [ ] Config VideoMAE:
  `...\backend\stage2_behavior\models_finetune\config.json`
- [ ] `best_final.pth` (ChickenDet, 322 MB):
  `pbl-ayam\chicken-anomaly-system\best_final.pth`
- [ ] Folder Stage 3:
  `...\backend\stage3_anomaly\` (harus ada - perbaikan step 2)
- [ ] Checkpoint Stage 3 (opsional):
  `...\backend\stage3_anomaly\models\stage3_lstm_ae.pt`
- [ ] RT-DETR config:
  `...\RT-DETR\rtdetrv2_pytorch\configs\rtdetrv2\rtdetrv2_r18vd_120e_coco.yml`
- [ ] `docker-compose.yml` + `mediamtx.yml`:
  `pbl-ayam\mediamtx\`
- [ ] venv python:
  `...\chicken-anomaly-system\.venv-live\Scripts\python.exe`
- [ ] IP laptop B sudah dicatat (dari `ipconfig`, buat setting OBS
  di laptop A)

## Troubleshooting singkat

- **Muncul pertanyaan Execution Policy** - tekan `Y` lalu Enter.
  Ini Windows minta izin buat jalanin script, aman.
- **File download ke-block** - klik kanan file `.ps1` >
  Properties > centang "Unblock" > OK, lalu jalanin lagi.
- **Path ada spasi (misal `ELITEBOOK 845 G8`)** - bungkus path
  dengan tanda petik, misal:
  `cd "C:\Users\ELITEBOOK 845 G8\Documents\A"`.
- **Docker Desktop gagal jalan (AtlasOS)** - kalau Docker Desktop
  tetap tidak mau jalan, pakai binary MediaMTX tanpa Docker
  (lihat README step 4).
- **`best_final.pth` wajib download manual** - file ini TIDAK
  bisa di-download otomatis, dan demo tidak bisa jalan tanpa
  file ini (lihat step 3).
- **Jendela PowerShell ketutup sendiri** - itu karena script
  dijalankan lewat "Run with PowerShell". Biar pesannya kelihatan,
  buka PowerShell manual sebagai Administrator, lalu jalankan
  script dari sana (jendela tidak akan ketutup sendiri).
- **Script .ps1 error parse "Unexpected token"** - pastikan file
  yang dipakai adalah versi di cabang ini (sudah pure ASCII).
  Jangan copy-paste dari chat kalau ada karakter aneh yang ikut.

## Catatan jujur

- Demo bukan realtime beneran (CPU, diharapkan ~1 fps di laptop
  6 core). Lag beberapa detik masih oke.
- Label = prediksi model, bisa salah (over-prediksi INGESTIVE
  diketahui).
- Status Stage 3 (sehat/dicurigai/sakit) masih PROVISIONAL -
  ambangnya belum teruji di ayam sakit beneran.
- Panduan lengkap demo ada di `LIVE-DEMO-LAPTOP.md` (root repo).
- Script monolitik lama (`Setup-Demo-LaptopB.ps1`) digantikan
  folder ini. Isi perintahnya sama, cuma dipecah per step supaya
  gampang diikuti dan gampang diperbaiki kalau satu step gagal.
