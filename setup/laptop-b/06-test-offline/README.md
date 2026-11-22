# Step 6 - Tes offline (video lokal)

Sebelum coba yang realtime, tes dulu pakai file video lokal. Tes ini
tidak butuh OBS atau MediaMTX - cuma butuh repo, model, dan venv
(step 2, 3, 5 sudah selesai).

## Perintah

Di PowerShell, posisi di root repo:

```powershell
cd "C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system"
.\.venv-live\Scripts\python.exe backend/integration/live_demo.py --source video.mp4 --detector-weights best_final.pth --rtdetr-repo RT-DETR\rtdetrv2_pytorch --no-display --out demo.mp4 --max-frames 120
```

Ganti `video.mp4` dengan file video kamu, misal klip demo
`Demo-091-30detik.mp4` (30 detik, video 091 top-view). `--max-frames
120` artinya cuma proses 120 frame (12 detik video @10 fps) - cukup
buat bukti jalan.

## Ciri berhasil

- Terminal menampilkan status proses tiap ~10 detik, misal jumlah
  track aktif dan jumlah klip.
- Sesudah selesai, file `demo.mp4` tersimpan di root repo dan bisa
  diputar: video + kotak tiap ayam + label
  (INGESTIVE hijau / ACTIVE oranye / RESTING biru).
- Kalau checkpoint Stage 3 sudah ada (step 3), terminal juga
  menampilkan status kesehatan per track (SEHAT / DICURIGAI /
  SAKIT, PROVISIONAL) sesudah 30 detik data.

## Kecepatan

Demo jalan di CPU - di laptop 6 core diharapkan sekitar 1 frame
per detik. 120 frame berarti sekitar 2 menit. Ini normal, bukan
error. Jangan tutup PowerShell di tengah jalan.

## Kalau ada masalah

- **"bobot ChickenDet tidak ditemukan"** - `best_final.pth` belum
  ada di root repo. Ulangi step 3.
- **"repo RT-DETRv2 tidak ditemukan"** - folder `RT-DETR` belum
  ada di root repo. Ulangi step 2.
- **"Stage 3 NONAKTIF: checkpoint tidak ditemukan"** - bukan error.
  Demo tetap jalan tanpa Stage 3. Kalau mau Stage 3 aktif,
  download checkpoint-nya (step 3).
- **Error import (torch / transformers / cv2 tidak ketemu)** -
  venv belum terinstall benar. Ulangi step 5.
- **Video output kosong / hitam** - cek file video sumbernya bisa
  diputar normal atau tidak, lalu coba video lain.
- **Semua label INGESTIVE** - diketahui: model fine-tune
  over-prediksi INGESTIVE di video baru. Sampaikan jujur saat
  demo, jangan klaim akurasi.

Kalau tes offline ini berhasil, lanjut ke step 7 (tes realtime).
