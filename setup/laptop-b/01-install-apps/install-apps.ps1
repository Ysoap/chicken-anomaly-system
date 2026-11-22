# install-apps.ps1
# Step 1 - Install aplikasi buat laptop B (AI + MediaMTX).
# Install lewat winget: Git, Python 3.11, Docker Desktop, OBS Studio,
# ffmpeg, VS Code. Lalu refresh PATH dan aktifkan git-lfs.
# (Isi perintah sama dengan script setup monolitik lama, cuma dipisah per step.)
#
# Cara jalanin:
#   Klik kanan file ini > "Run with PowerShell" (pilih "Run as administrator" kalau ada).
#   Atau di PowerShell sebagai Administrator:
#      powershell -ExecutionPolicy Bypass -File .\install-apps.ps1
# Aman diulang - aplikasi yang sudah terinstall akan dilewati.

$ErrorActionPreference = "Continue"

function Info($m) { Write-Host "[INFO] $m" -ForegroundColor Cyan }
function Ok($m)   { Write-Host "[OK] $m" -ForegroundColor Green }
function Warn($m) { Write-Host "[PERHATIAN] $m" -ForegroundColor Yellow }

Write-Host ""
Write-Host "=== Step 1 - Install aplikasi (Laptop B) ===" -ForegroundColor Cyan
Write-Host ""

# Cek admin
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    Warn "Sebaiknya jalankan sebagai Administrator (klik kanan > Run as administrator)."
    Warn "Tanpa admin, sebagian install bisa gagal. Lanjut dulu, nanti ketahuan."
    Write-Host ""
}

# winget
if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
    Warn "winget tidak ketemu. Install 'App Installer' dari Microsoft Store dulu, lalu jalankan script ini lagi."
    Read-Host "Tekan Enter untuk keluar"
    exit 1
}

function Ensure-App($id, $name) {
    $found = winget list --id $id -e 2>$null | Select-String -SimpleMatch $id -Quiet
    if ($found) { Ok "$name sudah terinstall."; return }
    Info "Install $name ..."
    winget install --id $id -e --silent --accept-source-agreements --accept-package-agreements
    if ($LASTEXITCODE -eq 0) { Ok "$name terinstall." }
    else { Warn "Install $name gagal (kode $LASTEXITCODE). Install manual dari website-nya." }
}

Ensure-App "Git.Git" "Git"
Ensure-App "Python.Python.3.11" "Python 3.11"
Ensure-App "Docker.DockerDesktop" "Docker Desktop"
Ensure-App "OBSProject.OBSStudio" "OBS Studio"
Ensure-App "Gyan.FFmpeg" "ffmpeg"
Ensure-App "Microsoft.VisualStudioCode" "VS Code"

# Refresh PATH supaya git/python langsung bisa dipakai di sesi ini
$env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
git lfs install 2>$null | Out-Null
Write-Host ""
Write-Host "=== Step 1 selesai. Lanjut ke step 2 (02-clone-repo). ===" -ForegroundColor Cyan
Read-Host "Tekan Enter untuk menutup"
