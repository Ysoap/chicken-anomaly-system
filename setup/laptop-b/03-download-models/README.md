# Step 3 - Download model (manual)

Step ini TANPA script - download manual dari Google Drive lewat
browser, lalu simpan ke tempat yang benar. Dua file ini TIDAK ada
di repo (bobot model tidak masuk repo), jadi harus di-download
sendiri.

## 1. best_final.pth - WAJIB

Bobot ChickenDet (detektor ayam), ukuran 322 MB.

- Download dari:
  https://drive.google.com/file/d/11YiXJ5E0NOiKoJNyUFxztWgOhkCrUpyZ/view
- Simpan sebagai (root repo, ganti `<nama-user>` dengan nama user
  Windows kamu):

```text
C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system\best_final.pth
```

- Cek ukurannya sesudah download: **322.403.181 byte**.
  Kalau beda jauh, download ulang (file corrupt / belum selesai).

Tanpa file ini demo TIDAK bisa jalan - script akan error
"bobot ChickenDet tidak ditemukan".

## 2. stage3_lstm_ae.pt - opsional, tapi disarankan

Checkpoint Stage 3 (LSTM-AE v2, otak keputusan sehat/dicurigai/
sakit), ukuran 230 KB.

- Download `stage3_lstm_ae_v2.pt` dari:
  https://drive.google.com/file/d/13v2b1DUgWGBafx373EvEfscTAExzqK-o/view
- Rename jadi `stage3_lstm_ae.pt`, lalu simpan di:

```text
C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system\backend\stage3_anomaly\models\stage3_lstm_ae.pt
```

  (Folder `models/` sudah ada di repo, isinya file `.gitkeep`.)
- Cek ukurannya sesudah download: **230.853 byte**.
- Cek md5 (opsional, di PowerShell):
  `(Get-FileHash .\stage3_lstm_ae.pt -Algorithm MD5).Hash`
  harus `AF398C6D9B9311A9433A8C7868D27384`.

Tanpa file ini demo TETAP jalan, cuma label perilaku saja
(INGESTIVE / ACTIVE / RESTING) tanpa status kesehatan. Status
Stage 3 itu PROVISIONAL - lihat `LIVE-DEMO-LAPTOP.md` bagian 6.

## Model ketiga (sudah otomatis)

Model VideoMAE fine-tune v2 (`model.safetensors`, 87,5 MB) sudah
ke-download di step 2 lewat `git lfs pull`. Tidak perlu
download manual lagi.

## Ringkasan 3 model

| Model | File | Ukuran | Cara dapat |
|---|---|---|---|
| ChickenDet (mata) | `best_final.pth` | 322 MB | Drive, manual (step ini) |
| VideoMAE fine-tune v2 (otak) | `models_finetune/model.safetensors` | 87,5 MB | Git LFS, step 2 |
| LSTM-AE v2 (otak keputusan) | `stage3_lstm_ae.pt` | 230 KB | Drive, manual (step ini) |
