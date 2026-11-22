# Step 1 - Install aplikasi

Jalanin `install-apps.ps1` (file di folder ini). Isinya: install Git,
Python 3.11, Docker Desktop, OBS Studio, ffmpeg, dan VS Code lewat
winget, lalu refresh PATH dan aktifkan `git lfs install`.

## Cara jalanin

- Klik kanan `install-apps.ps1` > "Run with PowerShell" (pilih
  "Run as administrator" kalau ada).
- Atau buka PowerShell sebagai Administrator, lalu:

```powershell
powershell -ExecutionPolicy Bypass -File .\install-apps.ps1
```

## Yang diinstall

| Aplikasi | Buat apa |
|---|---|
| Git | Clone repo (step 2) |
| Python 3.11 | Jalanin script AI (step 5-7) |
| Docker Desktop | Jalanin MediaMTX (step 4) |
| OBS Studio | Cadangan / jaga-jaga (OBS utama ada di laptop A) |
| ffmpeg | Potong / convert video (opsional) |
| VS Code | Buka dan jalanin kode (opsional) |

## Kalau ada masalah

- **"winget tidak ketemu"** - install 'App Installer' dari
  Microsoft Store dulu, lalu jalankan script ini lagi.
- **Muncul pertanyaan Execution Policy** - tekan `Y` lalu Enter.
  Ini Windows minta izin buat jalanin script, aman.
- **File ke-block (muncul "Unblock" di Properties)** - klik kanan
  file `.ps1` > Properties > centang "Unblock" > OK, lalu jalanin lagi.
- **Aplikasi gagal install (kode error)** - install manual dari
  website resminya, lalu jalankan script ini lagi (yang sudah
  terinstall akan dilewati).
- **Habis install, `git` / `python` tidak ketemu di PowerShell** -
  tutup PowerShell, buka lagi sebagai Administrator, lalu lanjut
  ke step 2.
