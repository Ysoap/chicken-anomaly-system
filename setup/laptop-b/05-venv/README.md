# Step 5 - venv + dependency

Jalanin `setup-venv.ps1` (file di folder ini). Isinya: bikin virtual
environment `.venv-live` di root repo, lalu install torch (CPU),
transformers, opencv-python, supervision, dan numpy.

## Cara jalanin

- Klik kanan `setup-venv.ps1` > "Run with PowerShell" (pilih
  "Run as administrator" kalau ada).
- Atau di PowerShell sebagai Administrator:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-venv.ps1
```

## Yang terjadi

- venv dibuat di
  `C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system\.venv-live\`
- `pip install torch` pakai versi CPU (tanpa GPU) - file-nya besar,
  download-nya agak lama.
- Setelah itu `pip install transformers opencv-python supervision
  numpy`.

Total waktu: beberapa menit, tergantung internet. Biarin jalan
sampai muncul "Step 5 selesai".

## Kalau ada masalah

- **"venv gagal dibuat"** - cek Python 3.11 terinstall dan ada di
  PATH (step 1). Coba manual dari root repo:
  `py -3.11 -m venv .venv-live` atau `python -m venv .venv-live`.
- **pip install gagal (koneksi putus)** - jalanin script ini lagi;
  pip akan melanjutkan package yang belum selesai.
- **Python yang kepakai bukan 3.11** - script ini memakai `py -3.11`
  kalau ada. Kalau cuma ada `python` (versi lain), install
  Python 3.11 dulu (step 1).
