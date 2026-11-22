# clone-repo.ps1
# Step 2 - Siapkan folder kerja, clone repo (sparse), tarik model VideoMAE, clone RT-DETR.
# (Isi perintah sama dengan script setup monolitik lama, cuma dipisah per step,
#  plus satu perbaikan: folder Stage 3 ikut di-sparse-checkout.)
#
# Cara jalanin:
#   Klik kanan file ini > "Run with PowerShell" (pilih "Run as administrator" kalau ada).
#   Atau di PowerShell sebagai Administrator:
#      powershell -ExecutionPolicy Bypass -File .\clone-repo.ps1
# Aman diulang - yang sudah ada akan dilewati (kecuali git lfs pull, yang akan dicek ulang).

$ErrorActionPreference = "Continue"
$BASE  = Join-Path $env:USERPROFILE "pbl-ayam"
$REPO  = Join-Path $BASE "chicken-anomaly-system"
$MEDIA = Join-Path $BASE "mediamtx"

function Info($m) { Write-Host "[INFO] $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "[OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "[PERHATIAN] $m" -ForegroundColor Yellow }

Write-Host ""
Write-Host "=== Step 2 - Clone repo (Laptop B) ===" -ForegroundColor Cyan
Write-Host "Folder kerja: $BASE"
Write-Host ""

# Folder kerja
New-Item -ItemType Directory -Force -Path $BASE, $MEDIA | Out-Null

# Clone repo (sparse: cuma folder yang diperluin)
$env:GIT_LFS_SKIP_SMUDGE = "1"
if (-not (Test-Path $REPO)) {
    Info "Clone repo (sparse) ..."
    git clone --filter=blob:none --sparse https://github.com/Ysoap/chicken-anomaly-system $REPO
}
Set-Location $REPO
git sparse-checkout set backend/integration backend/stage1_detection backend/stage2_behavior
# PERBAIKAN: folder Stage 3 ketinggalan di sparse-checkout lama - tambahkan di sini.
# Tanpa baris ini, backend/stage3_anomaly tidak ikut ke-download dan Stage 3 tidak bisa jalan.
git sparse-checkout add backend/stage3_anomaly
git checkout stage2/behavior-setup
Info "Download model VideoMAE fine-tune v2 (87,5 MB) ..."
git lfs pull --include "backend/stage2_behavior/models_finetune/*"
Write-Host ""

# RT-DETR (cuma 1,2 MB isinya)
if (-not (Test-Path (Join-Path $REPO "RT-DETR"))) {
    Info "Clone RT-DETR ..."
    git clone --depth 1 https://github.com/lyuwenyu/RT-DETR.git (Join-Path $REPO "RT-DETR")
} else {
    Ok "Folder RT-DETR sudah ada."
}
Write-Host ""
Write-Host "=== Step 2 selesai. Lanjut ke step 3 (03-download-models). ===" -ForegroundColor Cyan
Read-Host "Tekan Enter untuk menutup"
