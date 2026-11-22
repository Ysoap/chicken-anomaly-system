# setup-venv.ps1
# Step 5 - Buat venv .venv-live + install dependency (torch CPU + transformers
# + opencv + supervision + numpy). Agak lama, biarin jalan sampai selesai.
# (Isi perintah sama dengan script setup monolitik lama, cuma dipisah per step.)
#
# Cara jalanin:
#   Klik kanan file ini > "Run with PowerShell" (pilih "Run as administrator" kalau ada).
#   Atau di PowerShell sebagai Administrator:
#      powershell -ExecutionPolicy Bypass -File .\setup-venv.ps1
# Aman diulang - venv yang sudah ada tidak dibuat ulang, pip akan mengecek
# package yang sudah terinstall.

$ErrorActionPreference = "Continue"
$BASE  = Join-Path $env:USERPROFILE "pbl-ayam"
$REPO  = Join-Path $BASE "chicken-anomaly-system"

function Info($m) { Write-Host "[INFO] $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "[OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "[PERHATIAN] $m" -ForegroundColor Yellow }

Write-Host ""
Write-Host "=== Step 5 - venv + dependency (Laptop B) ===" -ForegroundColor Cyan
Write-Host "Repo: $REPO"
Write-Host ""

$VENV_DIR = Join-Path $REPO ".venv-live"
$VENV_PY  = Join-Path $VENV_DIR "Scripts\python.exe"
if (-not (Test-Path $VENV_PY)) {
    Info "Buat venv ..."
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3.11 -m venv $VENV_DIR }
    else { python -m venv $VENV_DIR }
}
if (Test-Path $VENV_PY) {
    Info "Install dependency (torch CPU + transformers + opencv + supervision + numpy, agak lama) ..."
    & $VENV_PY -m pip install --upgrade pip
    & $VENV_PY -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    & $VENV_PY -m pip install transformers opencv-python supervision numpy
} else {
    Warn "venv gagal dibuat - cek apakah Python 3.11 terinstall dan ada di PATH, lalu jalankan script ini lagi."
}
Write-Host ""
Write-Host "=== Step 5 selesai. Lanjut ke step 6 (06-test-offline). ===" -ForegroundColor Cyan
Read-Host "Tekan Enter untuk menutup"
