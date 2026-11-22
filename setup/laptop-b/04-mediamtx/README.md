# Step 4 - MediaMTX

MediaMTX adalah perantara video: OBS (laptop A) kirim video lewat
RTMP ke MediaMTX, MediaMTX menerbitkan ulang sebagai RTSP, lalu
script live di laptop B menarik RTSP itu. MediaMTX jalan di Docker.

## Siapkan file

Salin 2 file di folder ini (`docker-compose.yml` dan `mediamtx.yml`)
ke folder MediaMTX di laptop B:

```text
C:\Users\<nama-user>\pbl-ayam\mediamtx\
```

(Folder itu sudah dibuat di step 2.)

## Nyalakan Docker Desktop dulu

1. Buka Docker Desktop, tunggu statusnya **Running** (bisa 1-2 menit
   habis laptop nyala).
2. Cek di PowerShell:

```powershell
docker ps
```

   Kalau tidak error, Docker sudah jalan. Kalau error, Docker
   Desktop belum jalan - nyalakan dulu, tunggu, lalu coba lagi.

## Nyalakan MediaMTX

Di PowerShell, posisi di folder MediaMTX:

```powershell
cd "C:\Users\<nama-user>\pbl-ayam\mediamtx"
docker compose up -d
docker ps
```

Cek: container bernama `mediamtx` harus muncul di daftar dan
statusnya jalan. MediaMTX menerima RTMP di port **1935** dan
menerbitkan ulang sebagai RTSP di port **8554**.

Berhentikan (kalau perlu):

```powershell
docker compose down
```

## Kalau ada masalah

- **Docker Desktop tidak jalan (AtlasOS)** - laptop B pakai
  Windows Atlas Playbook. Docker Desktop di Atlas biasanya jalan,
  tapi kalau tetap gagal: pakai binary MediaMTX tanpa Docker.
  Unduh dari https://github.com/bluenviron/mediamtx/releases,
  jalankan `mediamtx.exe` di folder yang sama (file `mediamtx.yml`
  sudah ada di situ).
- **WSL2 belum ter-install** - buka PowerShell sebagai
  Administrator, ketik `wsl --install`, restart laptop.
- **Port sudah dipakai** - cek apakah ada MediaMTX lain yang
  sudah jalan (`docker ps`), matikan dulu dengan
  `docker compose down`.
- **Firewall minta izin port 1935** - izinkan. OBS di laptop A
  butuh port ini buat kirim video ke laptop B.
