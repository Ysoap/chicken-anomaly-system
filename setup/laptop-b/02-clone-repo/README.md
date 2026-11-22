# Step 2 - Clone repo

Jalanin `clone-repo.ps1` (file di folder ini). Isinya: bikin folder
kerja `pbl-ayam` di user profile, clone repo secara sparse (cuma
folder yang diperluin), tarik model VideoMAE lewat Git LFS, dan
clone RT-DETR.

## Cara jalanin

- Klik kanan `clone-repo.ps1` > "Run with PowerShell" (pilih
  "Run as administrator" kalau ada).
- Atau di PowerShell sebagai Administrator:

```powershell
powershell -ExecutionPolicy Bypass -File .\clone-repo.ps1
```

## Hasil yang diharapkan

Folder kerja (ganti `<nama-user>` dengan nama user Windows kamu):

- `C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system\` - repo,
  branch `stage2/behavior-setup`
- `C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system\backend\stage2_behavior\models_finetune\model.safetensors`
  (87,5 MB) - model VideoMAE fine-tune v2
- `C:\Users\<nama-user>\pbl-ayam\chicken-anomaly-system\RT-DETR\`
  - kode detektor RT-DETRv2
- `C:\Users\<nama-user>\pbl-ayam\mediamtx\` - folder kosong dulu,
  diisi file MediaMTX di step 4

## Perbaikan di step ini

Sparse-checkout lama cuma ngambil 3 folder (`backend/integration`,
`backend/stage1_detection`, `backend/stage2_behavior`), jadi folder
`backend/stage3_anomaly` ketinggalan. Script ini menambahkan baris:

```powershell
git sparse-checkout add backend/stage3_anomaly
```

Kalau kamu sudah pernah clone pakai script lama, jalanin script ini
lagi - baris itu akan menambahkan folder Stage 3 ke clone yang
sudah ada, tanpa perlu clone ulang.

## Kalau ada masalah

- **`git` tidak ketemu** - ulangi step 1 dulu, atau tutup
  PowerShell lalu buka lagi sebagai Administrator.
- **Clone gagal (koneksi putus)** - jalanin script ini lagi, git
  akan melanjutkan dari yang sudah ter-download.
- **`git lfs pull` gagal** - cek `git lfs install` sudah jalan
  (step 1), lalu coba manual dari root repo:
  `git lfs pull --include "backend/stage2_behavior/models_finetune/*"`.
