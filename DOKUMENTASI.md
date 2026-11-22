# DOKUMENTASI — Sistem Monitoring Kesehatan Ayam (PBL Semester 5)

> Dokumen ini buat mahasiswa semester 5 yang baru kenal AI. Bahasa santai,
> kalimat pendek. Kalau ada istilah asing, dijelaskan saat pertama muncul.
> Semua angka di sini angka jujur dari hasil uji beneran — bukan target,
> bukan harapan.

## Analogi yang dipakai di dokumen ini

Supaya gampang diingat, tiap bagian sistem diibaratkan bagian tubuh.
Analogi ini dipakai konsisten di seluruh dokumen:

| Analogi | Yang di proyek | Kerjanya |
|---|---|---|
| **Mata** | ChickenDet (Stage 1) | Nemuin ayam di tiap gambar |
| **Ingatan** | ByteTrack | Nginget ayam yang sama antar frame, biar ID-nya nggak ganti-ganti |
| **Otak** | VideoMAE (Stage 2) | Nebak perilaku ayam dari potongan video |
| **Isi otak** | File bobot (`best.pth`, `model.safetensors`) | Pengetahuan hasil latihan |
| **Tangan** | Script `.py` | Yang ngejalanin mata + otak |
| **Sekolah** | `train.py` + Colab | Tempat otak dilatih |
| **Kunci jawaban** | GT (ground truth) | Label benar yang dicatat manusia, buat nilai ujian model |
| **Seberapa yakin** | Confidence (0–1) | Seberapa yakin model sama tebakannya. 1,00 = sangat yakin. Yakin belum tentu benar. |

Istilah lain yang sering muncul:

- **Klip** — potongan video pendek: 16 frame (±1,6 detik) dari satu ayam. Satu klip = satu tebakan perilaku.
- **Track / ID** — jejak satu ayam di video, dikasih satu nomor ID.
- **Fine-tune** — latihan lanjutan: model yang sudah jadi dilatih lagi pakai data baru supaya lebih cocok.
- **Epoch** — satu putaran latihan penuh: model baca semua data latih dari awal sampai akhir, sekali. 10 epoch = dibaca 10 kali.
- **Checkpoint** — simpanan model di tengah/setelah latihan (file bobot).
- **Stride** — lompatan antar klip saat inference. Stride 8 = klip baru diambil tiap 8 frame.
- **Margin** — pembesaran kotak saat motong gambar ayam. Margin 1,3 = kotaknya dibesarin 1,3×.
- **Akurasi** — nilai ujian model: dari 100 tebakan, berapa yang benar.
- **Recall** — dari semua kejadian beneran, berapa % yang berhasil ketemu model.
- **Precision** — dari semua tebakan model, berapa % yang beneran benar.
- **FP (false positive)** — salah deteksi: benda dikira ayam (mis. kotak listrik, drinker).
- **IoU** — seberapa tumpang tindih dua kotak (prediksi vs kunci jawaban). 1 = pas banget, 0 = nggak nyambung.

## 1. Sistem ini apa?

Sistem ini memantau kesehatan ayam dari **perilaku** ayam di video.
Ayam yang sehat dan ayam yang sakit itu perilakunya beda: ayam sakit
lebih banyak diam, jarang makan/minum, jarang bergerak.

Tujuan akhirnya: tiap ayam dikasih status **sehat**, **dicurigai sakit**,
atau **sakit**. Status itu nanti tampil di aplikasi HP dan ada notifikasi
kalau ada yang aneh.

### Tiga stage (tiga tahap)

| Stage | Nama | Kerjaan | Analogi |
|---|---|---|---|
| 1 | Deteksi + tracking | Nemuin ayam di tiap frame video, terus ngikutin tiap ayam (kasih ID) | Mata + ingatan |
| 2 | Klasifikasi perilaku | Nebak tiap ayam lagi ngapain: makan/minum, bergerak, atau istirahat | Otak |
| 3 | Deteksi anomali | Dari pola perilaku dari waktu ke waktu, mutusin ayam itu sehat / dicurigai / sakit | Otak pengambil keputusan |

Stage 1, 2, dan 3 sudah jadi dan sudah diuji. Stage 3 (LSTM-AE v2,
ditulis Ysoap/Ellen) sudah di-merge ke branch ini (commit `574a626`)
dan sudah disambungin ke demo live (`live_demo.py`) — lihat bagian 6.4.

### Tiga kelas perilaku

Model Stage 2 hanya kenal 3 kelas:

| Kelas | Artinya | Contoh |
|---|---|---|
| **INGESTIVE** | Lagi makan/minum | Makan, minum, matuk lantai, mengais litter |
| **ACTIVE** | Lagi bergerak | Jalan, lari, kepakin sayap |
| **RESTING** | Lagi istirahat/diam | Istirahat, berdiri, bersih-bersih bulu, mandi debu |

Ada kelas keempat, **AGONISTIC** (berantem/agresif), tapi **tidak ada
datanya** — 0 klip di dataset. Jadi model tidak pernah belajar kelas itu.
Jangan kaget kalau tidak pernah muncul.

### Alur pipeline lengkap

```
Video (1080p, 25/30 fps)
  → ffmpeg: jadi 1280x720, 10 fps
  → Stage 1 (track_video.py): ChickenDet + ByteTrack
      → tracks.json (kotak + ID tiap ayam per frame)
  → Filter track statis: buang benda diam (kotak listrik, drinker)
      → tracks.filtered.json
  → Stage 2 (infer_video_batched.py): VideoMAE fine-tune v2
      → track_predictions.json (label + confidence tiap klip)
  → render_annotated_video.py
      → VIDEO BERLABEL (kotak + ID + label + confidence)
  → (opsional) compare_gt.py: bandingkan ke kunci jawaban → akurasi
  → Stage 3 (live_demo.py, opsional): LSTM-AE + aturan diagnosis
      → sehat / dicurigai / sakit (PROVISIONAL — lihat bagian 6.4)
```

Aturan baca hasil: **label di video = prediksi model, bukan kebenaran.**
Kalau videonya tidak punya kunci jawaban (GT), yang bisa dibaca cuma
distribusi prediksi (berapa % makan / gerak / istirahat *menurut model*).

## 2. Model — ada 3

Ketiga model ini arsitekturnya dari peneliti lain (bukan buatan tim),
tapi **bobotnya hasil latihan tim sendiri** pakai data ayam.

| # | Model | Stage | Dibuat dari | Latihan | File | Ukuran |
|---|---|---|---|---|---|---|
| 1 | **ChickenDet** | 1 | RT-DETRv2-S (arsitektur deteksi real-time dari Baidu) | 50 epoch, dataset ChickenDet | `best_final.pth` — di Drive + `~/workspace/pbl-ayam-obs-rtsp/best_final.pth`, **TIDAK di GitHub** | 322.403.181 byte (±322 MB) |
| 2 | **VideoMAE Stage 2** | 2 | VideoMAE-Small (ViT-Small, ±22 juta parameter, dari HuggingFace `MCG-NJU/videomae-small-finetuned-kinetics`) | 10 epoch, LR 5e-5, dataset ChickenAct | `backend/stage2_behavior/models/model.safetensors` (di GitHub via LFS) | 87.546.468 byte (±87,5 MB) |
| 3 | **VideoMAE fine-tune v2** | 2 | **Dari model 2** (dilanjutin latihannya) | 4 epoch, LR 1e-5, klip Big Broiler | `backend/stage2_behavior/models_finetune/model.safetensors` (di GitHub via LFS) | 87.546.468 byte (±87,5 MB) |

### Bedanya model 2 dan model 3 apa?

Arsitekturnya identik, ukurannya sama, kelasnya sama (3 kelas).
Bedanya cuma **riwayat latihan**:

- Model 2 belajar dari **ChickenAct** — klip rapi, satu ayam per klip,
  kondisi bersih. Hasilnya di video kandang asli: hampir semua dibilang
  istirahat, ayam makan cuma ketemu 13%.
- Model 3 adalah model 2 yang **magang di kandang beneran** — dilatih
  lagi pakai klip video Big Broiler (kandang asli, ayam berkerumun,
  kamera miring). Hasilnya di video 091 top-view: ayam makan ketemu 94%.

Efek samping model 3: sekarang malah keseringan bilang "lagi makan"
di video baru (di video 075, dari 101 tebakan makan cuma 13 yang benar).
Makanya model 2 tetap disimpan, buat pembanding.

## 3. Dataset — ada 3

| Dataset | Isi | Dipakai buat apa | Ukuran |
|---|---|---|---|
| **ChickenDet** (ChickenVerse, Zenodo 20672799) | 6.539 gambar, 153.764 kotak ayam. Split train 5.222 / val 1.067 / test 250 gambar. | Latih ChickenDet (Stage 1) — ngajarin mata nemuin ayam | `ChickenDet.zip` 3.974.629.604 byte (±4 GB) |
| **ChickenAct** (Zenodo 20672799) | 15.250 klip video ayam, 15 kelas asli. Dipakai 14.990 klip. Split train 11.094 / val 1.799 / test 2.097 (seed 42). | Latih VideoMAE Stage 2 — ngajarin otak nebak perilaku | `ChickenAct.zip` 1.974.664.090 byte (±2 GB) |
| **Big Broiler Dataset** (UGent, Belgia, lisensi AGPL-3.0) | Video kandang 10 menit + kunci jawaban (GT) per frame. Video 091 = kamera atas, 080/075 = kamera miring. | Fine-tune v2 (klip dari 091 paruh-1, 080, 067, 057, 060, 064) + uji video (091, 080, 075) | Video per file ±180–590 MB |

Catatan penting soal ChickenAct: 15 kelas di dokumen awal (whitepaper)
**tidak sama** dengan isi zip aslinya. Yang ada di zip: feeding,
drinking, litter_pecking, litter_scratching, walking, running,
wing_flapping, resting, preening, stretching, standing, dust_bathing,
head_scratching, body_shaking, pooping. Yang ada di whitepaper tapi
tidak ada di data: sitting, fighting, pecking_other, distress. Karena
itu kelas AGONISTIC tidak punya data latih sama sekali.

## 4. Hasil — angka jujur

Semua angka di bawah ini dari hasil uji beneran. Angka video 091/080/075
sudah saya verifikasi ulang dari file `gt_comparison.json` di repo.
Angka kandang sesi 1 dari file `track_predictions_filtered.json`.

### Stage 1 — ChickenDet (deteksi ayam)

| Metrik | Angka |
|---|---|
| AP validasi | **0,9261** (AP50 0,9876) |
| AP test (250 gambar) | **0,8306** (AP50 0,9674, AP75 0,8925) |
| AP objek kecil | 0,4541 — ini yang paling lemah |
| AP objek sedang / besar | 0,8355 / 0,9083 |

Target di dokumen awal: AP > 0,85. Test set (0,8306) masih di bawah
target. Jujur saja.

### Stage 2 — VideoMAE (klasifikasi perilaku, klip ChickenAct)

| Metrik | Angka |
|---|---|
| Akurasi validasi | **92,94%** |
| Akurasi test (2.097 klip) | **91,99%** (1.929/2.097) |
| Per kelas test | ACTIVE 95,07% / INGESTIVE 91,84% / RESTING 91,10% |
| Error terbesar | INGESTIVE ↔ RESTING tertukar (125 dari 168 error) |

### Fine-tune v2 (klip Big Broiler, test set klip)

| Metrik | Angka |
|---|---|
| Akurasi validasi | **92,90%** |
| Test 091 paruh-2 (1.011 klip) | **90,50%** (dari baseline 61,83% — naik 28,67 poin) |
| Test-075 (208 klip) | **67,31%** |
| Recall INGESTIVE di test 091 | 13,11% → **93,94%** |
| Recall ACTIVE di test 091 | 7,86% → 34,92% (masih lemah) |

### Uji video penuh (video 10 menit, dibanding kunci jawaban)

| Video | Akurasi | Catatan jujur |
|---|---|---|
| **091 top-view** (fine-tune) | **87,11%** (4.259/4.889 klip) | Angka jujur paruh-2: **86,31%** (paruh-1 dipakai training, jadi terkontaminasi). INGESTIVE→RESTING runtuh dari 86,57% jadi 4,07%. |
| **080 miring** (fine-tune) | **75,81%** (1.072/1.414 klip) | **TERKONTAMINASI data latih** — klip 080 dipakai training fine-tune, jadi angka ini bukan bukti perbaikan. Yang bisa dibaca: model bergeser dari "hampir semua RESTING" jadi "keseringan INGESTIVE/ACTIVE". |
| **075 miring** (fine-tune) | **62,84%** (301/479 klip) | **Held-out** (tidak pernah dilatih) — ini ukuran generalisasi yang valid. Tapi coverage cuma 7,0% dan INGESTIVE GT cuma 14 klip, jadi angkanya berisik. Precision INGESTIVE cuma 12,87%: model memprediksi makan 101×, cuma 13 yang benar. |

Kesimpulan yang jujur: **fine-tune hanya terbukti di top-view.**
Generalisasi ke sudut miring video baru masih lemah.

### Uji video kandang sesi 1 (video asli, Blitar, 21 Nov)

Video ini **tidak punya kunci jawaban (GT)**, jadi angkanya **bukan
akurasi** — hanya distribusi prediksi model:

| Angle | Klip | INGESTIVE | ACTIVE | RESTING |
|---|---|---|---|---|
| Top-view (6,4 menit, 78 track) | 5.939 | 60,0% | 14,3% | 25,7% |
| Side-view (6,5 menit, 348 track) | 17.254 | 61,3% | 12,8% | 25,9% |

**60–61% INGESTIVE TIDAK BOLEH dibaca "ayam makan 60% waktu".**
Over-prediksi INGESTIVE berlanjut di kedua angle (ayam berbaring
berlabel INGESTIVE 1,00 terlihat langsung). Yang bisa disimpulkan:
pipeline jalan end-to-end di video kandang asli 2 kamera. Yang tidak
bisa: seberapa akurat model di kandang ini. Kalibrasi wajib sebelum
Stage 3.

### Masalah terbesar yang masih ada

1. **ACTIVE lemah** — recall cuma 34,92% di test 091, padahal val 85,85%.
   Butuh data ACTIVE lebih banyak, bukan tambah epoch.
2. **Over-prediksi INGESTIVE di video baru** — precision 10,26% (klip
   test-075) / 12,87% (video 075).
3. **AP objek kecil Stage 1 lemah** (0,4541) — ayam kecil/jauh sering
   kelewat atau salah.

## 5. Setiap file code — 49 file `.py`

Repo ini punya **49 file `.py`** yang ter-track di Git (dulu 40,
tambah 9 dari merge Stage 3 v2, commit `574a626`). Semuanya
didokumentasikan di bawah ini, dikelompokkan per folder. Tiap file:
1–3 kalimat — file ini ngapain, masukannya apa, keluarannya apa,
stage berapa.

Catatan: 9 file di antaranya masih **kosong (TODO)** — cuma satu baris
komentar. Itu ditulis apa adanya, jangan dikira sudah jadi.

### 5.1 `backend/stage1_detection/` — Stage 1 (mata + ingatan)

**1. `track_video.py` — Tangan utama Stage 1.**
Jalanin ChickenDet di tiap frame video + ByteTrack buat ngikutin tiap
ayam. Masukan: file video (720p 10 fps) + bobot `best_final.pth`.
Keluaran: `tracks.json` (kotak + ID tiap ayam per frame) dan
`tracks.filtered.json` (sesudah buang benda diam). Baca video secara
streaming (hemat RAM), simpan checkpoint tiap N frame supaya bisa
dilanjutkan kalau putus (`--resume-from`), threshold deteksi 0,6.

**2. `filter_static_tracks.py` — Tangan yang buang benda diam.**
Detektor kadang ngira kotak listrik/drinker itu ayam. Tapi benda mati
tidak pernah bergerak, ayam asli selalu berpindah walau diam. Aturan:
kalau rentang gerak pusat kotak < 10 px sepanjang hidup track, buang.
Masukan: `tracks.json`. Keluaran: `tracks.filtered.json` (+ bisa
memfilter file prediksi juga). Bukti di 091: 24 track dibuang, tidak
satu pun ayam asli terbuang. Jalan otomatis di akhir `track_video.py`.

**3. `inference.py` — TODO, masih kosong.**
Cuma satu baris komentar: "RT-DETR inference". Belum ada isi.
Deteksi beneran dijalankan lewat `track_video.py`.

**4. `train.py` — TODO, masih kosong.**
Cuma satu baris komentar: "RT-DETR training script". Training Stage 1
yang sebenarnya jalan lewat notebook Colab, bukan file ini.

### 5.2 `backend/stage2_behavior/` — Stage 2 (otak)

**5. `train.py` — Sekolah Stage 2.**
Latih VideoMAE-Small di ChickenAct. Masukan: manifest frame
(`frames_manifest.json`) + folder frame JPEG. Keluaran: model hasil
latihan di folder `models/` (10 epoch, LR 5e-5, batch 16, seed 42,
jumlah kelas diturunkan dari manifest — sekarang 3). Jalan utama:
notebook Colab, yang memanggil script ini + sync checkpoint ke Drive
tiap 120 detik. Ada perbaikan supaya tahan transformers 5.x (masalah
`warmup_ratio`).

**6. `videomae_utils.py` — Perkakas bersama Stage 2.**
Isinya konstanta (16 frame per klip, ukuran 224×224), preprocessing
klip (resize + center crop + normalisasi ImageNet), `load_model`
(dari HuggingFace atau folder lokal), dan `predict_clip`. Dipakai
oleh `train.py`, `inference.py`, dan tes. Checkpoint awal:
`MCG-NJU/videomae-small-finetuned-kinetics` (ViT-Small ±22 juta
parameter) — yang `videomae-small` polos tidak ada di HuggingFace.

**7. `inference.py` — Tangan klasifikasi versi pertama.**
Klasifikasi perilaku per track pakai VideoMAE. Masukan: video +
`tracks.json` + checkpoint. Keluaran: `track_predictions.json`
(label + confidence per klip). Kelemahan: memuat SEMUA frame video ke
RAM sekaligus (±16 GB buat video 6.000 frame) — tidak muat di VM.
Buat video panjang, pakai `infer_video_batched.py`. Ada mode `--clip`
(klasifikasi satu file klip) dan peringatan kalau checkpoint masih
pretrained Kinetics (labelnya tidak ada artinya).

**8. `infer_video_batched.py` — Tangan klasifikasi versi streaming.**
Kerjaannya sama seperti `inference.py`, tapi hemat memori: video dibaca
frame demi frame (buffer putar 16 frame terakhir), klip dibangun saat
jendelanya lengkap, diklasifikasi per batch 8 klip. Masukan: video +
`tracks.json` + checkpoint. Keluaran: `track_predictions.json` +
`clip_results.jsonl` (satu baris per klip) + file state buat `--resume`
(lanjut kalau putus). Stride 8, margin 1,3 — sama seperti `clip_builder`.

**9. `clip_builder.py` — Tukang potong klip.**
Bikin klip 16 frame dari tracklet Stage 1. Masukan: `tracks.json` +
video. Keluaran: klip bentuk [16, 3, 224, 224] — tiap frame di-crop
persegi di sekitar kotak ayam (margin 1,3) lalu di-resize 224×224.
Ada deteksi skala koordinat otomatis (kotak di `tracks.json` kadang
dalam koordinat frame asli yang lebih besar dari video yang dibuka).
Dipakai oleh `inference.py`. Training tidak memakai file ini (training
baca klip ChickenAct langsung).

**10. `render_annotated_video.py` — Tangan yang menggambar video berlabel.**
Masukan: video + `tracks.json` + `track_predictions.json`. Keluaran:
video mp4 berlabel — tiap ayam dikotakin (warna beda per kelas) +
tulisan "ID n · LABEL confidence". Label per frame diambil dari klip
yang jendelanya mencakup frame itu (mayoritas kalau tumpang tindih);
kalau tidak ada klip, dipakai label mayoritas track. Ada opsi label
warisan (`--inherited`, kotak magenta, tanpa confidence, display-only).

**11. `compare_gt.py` — Guru pemeriksa (nilai ujian).**
Bandingkan prediksi pipeline vs kunci jawaban (GT) Big Broiler.
Masukan: tracks + prediksi + CSV GT. Keluaran: `gt_comparison.json`
+ `.md` (akurasi, confusion matrix, recall/precision per kelas).
Langkahnya: petakan 23 aksi GT ke 3 kelas kita, verifikasi dulu
penyelarasan frame (bukan ditebak — dicek lewat jarak pusat kotak,
median 8,9 px di offset 0), lalu cocokkan klip lewat IoU kotak
(bukan lewat ID, karena ID prediksi dan ID GT beda).

**12. `analyze_gt_halves.py` — Nilai ujian per paruh video 091.**
Hitung metrik GT terpisah untuk paruh-1 vs paruh-2 video 091. Paruh-1
dipakai sebagai training fine-tune (terkontaminasi), paruh-2 tidak
pernah dilatih (angka jujur). Masukan: tracks + prediksi + CSV GT.
Keluaran: `gt_halves.json`. Memakai fungsi yang sama dari
`compare_gt.py`. 9 klip yang mengangkangi batas (start 2992)
dikeluarkan dari kedua paruh.

**13. `analyze_bigbroiler091.py` — Analisis hasil pipeline 091 (versi awal).**
Baca `tracks.json` + `track_predictions.json` (+ CSV GT kalau ada),
tulis `summary.json`: jumlah ID, median span track, box putih (kotak
milik track tanpa klip), klip per label, track yang diduga FP statis,
dan perbandingan kasar ke GT (bukan akurasi — taksonomi GT beda).

**14. `eval_test_set.py` — Nilai ujian test set Stage 2.**
Evaluasi model Stage 2 pada 2.097 klip ChickenAct held-out. Masukan:
checkpoint `models/` + manifest frame test. Keluaran:
`results/test_set_eval.json` (akurasi + per kelas + confusion matrix).
Tidak memakai TrainingArguments (jadi tahan masalah `warmup_ratio`
di transformers 5.x).

**15. `fix_seam.py` — Script sekali pakai: perbaiki tracks 091 yang tercemar.**
Insiden 15 Nov: tracking 6.000 frame mati di frame 3.600 (VM restart),
resume pakai tracker baru yang memberi ID beda — satu ID berisi dua
ayam berbeda. Script ini menggeser semua ID di frame ≥ 3.600 (+1000)
supaya satu ID hanya merujuk satu objek. Verifikasi keras di akhir:
tidak ada ID yang muncul di kedua sisi seam, jumlah box total tidak
berubah.

**16. `merge_track_fragments.py` — Stitching: sambung fragmen track yang putus.**
ByteTrack kadang memutus satu ayam jadi beberapa ID (oklusi, ayam
keluar-masuk frame), sehingga muncul kotak putih tanpa label. Script
ini menyambung run-run yang kemungkinan besar ayam yang sama, dengan
kriteria konservatif (gap frame, jarak pusat, rasio luas, ratio test —
kalau dua kandidat hampir sama dekat, sambungan ditolak). Masukan:
`tracks.json`. Keluaran: merged tracks + `merge_report.json`. Hasil
di fCam16: ID 85 → 81. Komponen dimulai dari ID utuh (bukan run) —
varian run-level terbukti malah menambah kotak putih.

**17. `propagate_labels.py` — Label warisan.**
Fragmen yang tadinya putih (tanpa label) mewarisi label mayoritas dari
track gabungannya sesudah stitching. Masukan: `merge_report.json` +
prediksi hasil merge + prediksi asli. Keluaran:
`track_predictions_inherited.json` — file DELTA (bukan pengganti),
display-only. Label prediksi model tidak diubah sama sekali. Hasil di
fCam16: 3 fragmen, 5 box-frame dapat label warisan.

### 5.3 `backend/stage2_behavior/data_prep/` — Siapkan data latih

**18. `label_mapping.py` — Kamus 15 kelas → 4 kelas sistem.**
INGESTIVE (0): feeding, drinking, litter_pecking, litter_scratching.
ACTIVE (1): walking, running, wing_flapping. RESTING (2): resting,
standing, preening, dust_bathing, stretching, head_scratching,
body_shaking. AGONISTIC (3): dicadangkan — tidak ada data latih.
Juga ada normalisasi nama kelas. Catatan revisi 10 Nov: whitepaper
tidak sama dengan isi zip asli — pemetaan ini berdasarkan isi zip
yang sebenarnya (diperiksa langsung, md5 terverifikasi).

**19. `prepare_chickenact.py` — Siapkan dataset ChickenAct.**
Baca ChickenAct.zip (atau folder hasil ekstrak), petakan tiap klip ke
kelas sistem, buat split stratified train 74% / val 12% / test 14%
(seed 42). Keluaran: `manifest.json`, `class_distribution.json`,
`clip_check.json`. Verifikasi md5 zip + contoh klip; berhenti dengan
pesan jelas kalau ada nama folder kelas yang tidak dikenal (jangan
ditebak). Jalan di CPU biasa.

**20. `extract_frames.py` — Ekstrak 16 frame per klip → JPEG.**
Masukan: `manifest.json` dari `prepare_chickenact.py`. Keluaran:
folder JPEG (`<label>/<clip_id>/frame_00.jpg` … `frame_15.jpg`) +
`frames_manifest.json` (dipakai `train.py`). Kenapa diekstrak dulu?
Decode 15 ribu klip mp4 tiap epoch lambat; ekstrak sekali (±15–30
menit, multiprocessing), setelah itu tiap epoch cuma baca JPEG.
Klip < 16 frame di-padding frame terakhir dan dicatat.

**21. `clip_extractor.py` — Ekstrak 16 frame dari SATU file video.**
Versi "satu klip" dari `extract_frames.py`. Dipakai `inference.py`
mode `--clip`. Sampling merata dari seluruh durasi klip; kalau klip
lebih pendek dari 16 frame, frame terakhir diulang (padding).

**22. `build_bigbroiler_clips.py` — Bangun klip latih fine-tune dari kotak GT.**
Bukan dari prediksi — dari kunci jawaban Big Broiler. Dua pass hemat
RAM: pass 1 hitung label tiap jendela 16 frame (stride 16, tanpa
overlap), pass 2 tulis JPEG hanya untuk klip yang dipertahankan.
Label klip = suara mayoritas aksi GT; aturan STRICT: ke-16 frame harus
bersuara (tanpa Out_Of_Sight / tanpa anotasi), kalau tidak klip
dibuang. Crop persegi mengikuti kotak GT (margin 1,3). Split (seed 42):
train/val dari 091 paruh-1 + 080 + 067/057/060/064; test = 091 paruh-2;
test075 = 075. Balancing train saja: RESTING di-downsample ke jumlah
INGESTIVE; val/test tidak di-downsample (metrik jujur).

### 5.4 `backend/stage2_behavior/results/` — Script sekali pakai (buang FP manual)

Ketiga file ini **bukan bagian pipeline umum** — masing-masing dibuat
sekali untuk satu video, karena satu benda mati lolos filter otomatis.
Jangan dipakai buat video lain.

**23. `filter_silo40.py` (folder `infer_bigbroiler080_finetune/`) — Sekali pakai.**
Buang klip silo drinker ID 40 dari prediksi 080 fine-tune. ID 40 =
silo drinker putih (3.998 frame, skor rata-rata 0,92), lolos filter
otomatis karena pusat kotaknya bergoyang 28,8 × 51,3 px saat ayam
lewat di depan (oklusi). Keluaran: `track_predictions_filtered.json`
(6.936 klip, 26 track).

**24. `filter_drinker.py` (folder `infer_bigbroiler075_finetune/`) — Sekali pakai.**
Buang klip drinker ID 33 + ID 112 dari prediksi 075 fine-tune.
Keduanya SATU drinker lonceng putih yang sama (terverifikasi visual
frame 2000/4400). Keluaran: `track_predictions_filtered.json`
(6.851 klip, 60 track).

**25. `remove_drinker_tracks.py` (folder `infer_bigbroiler075_finetune/`) — Sekali pakai.**
Buat `tracks_bigbroiler075.filtered_nofp.json`: file tracks tanpa
drinker ID 33 + ID 112 — dipakai render video berlabel + banding GT
supaya drinker tidak muncul di video hasil.

### 5.5 `backend/integration/` — Orkestrasi + live demo

**26. `live_demo.py` — Demo live di laptop.**
Alur: OBS → MediaMTX → script ini (RTSP) → jendela live + rekaman.
Masukan: stream RTSP (default `rtsp://127.0.0.1:8554/live`) atau file
video lokal (buat tes). Keluaran: jendela `cv2.imshow` + file
`live_demo_output.mp4`. Tidak menulis ulang logika model — pakai ulang
`track_video` (ChickenDet + ByteTrack), `videomae_utils` +
`infer_video_batched` (VideoMAE fine-tune v2), `clip_builder`
(crop persegi), dan warna label dari `render_annotated_video`.
Yang baru cuma orkestrasi live: sampling hemat CPU (`--detect-every`,
default 5), throttle klasifikasi (1 klip/2 detik, 1 track
diklasifikasi ulang tiap 5 detik, label lama tetap tampil), tahan lag
(buffer capture 1 + skip frame), reconnect kalau stream putus (5×).
Bukan realtime beneran: terukur di VM 0,24 frame/detik — jendela live
jalan seperti slideshow lambat. Semua path model + URL RTSP + sampling
bisa diubah via argumen CLI. **Stage 3 (opsional):** kalau checkpoint
`stage3_lstm_ae.pt` tersedia (`--stage3-checkpoint`, atau
`--no-stage3` buat matiin), tiap track dikumpulin gerakannya selama
buffer 30 detik lalu dinilai LSTM-AE + aturan diagnosis → status
SEHAT / DICURIGAI / SAKIT tampil di bawah label perilaku (ditandai
PROVISIONAL). Supaya skornya sebanding ambang latih, catatan
dirapatkan dulu ke tiap frame (`densify_records`) — tanpa ini skor
anomali meledak (~10 padahal normalnya ~0,05). Kalau checkpoint tidak
ada, demo tetap jalan dengan label perilaku saja.

**27. `pipeline.py` — Kerangka orkestrator 3 stage (multi-threading).**
Masih TODO semua: class `ChickenAnomalyPipeline` dengan 3 thread
(Stage 1 deteksi, Stage 2 perilaku, Stage 3 anomali) + `run()`.
Ditulis Ysoap (Tech Lead). Belum ada satu pun thread yang diisi.

**28. `buffer_manager.py` — TODO, masih kosong.**
Cuma satu baris komentar: "FIFO buffer per track ID". Peran yang
direncanakan: antrean buffer per track buat pipeline live. Belum ada isi.

### 5.6 `backend/api/` — API + Firebase (kerangka)

**29. `main.py` — Kerangka server FastAPI.**
20 baris. Ada 2 endpoint: `/api/v1/status` (health check, jalan —
mengembalikan `{"status": "healthy", ...}`) dan
`/api/v1/anomaly/current` (TODO — harusnya mengembalikan skor anomali
+ diagnosis). Firebase belum disambungin (ditulis di komentar: TODO,
Ysoap yang implementasi).

**30. `firebase_client.py` — TODO, masih kosong.**
Cuma satu baris komentar: "Firebase client". Belum ada isi.

**31. `routes.py` — TODO, masih kosong.**
Cuma satu baris komentar: "API routes". Belum ada isi.

### 5.7 `backend/stage3_anomaly/` — Stage 3 (otak pengambil keputusan)

Modul LSTM-AE v2 (ditulis Ysoap/Ellen) — sudah di-merge ke branch ini
dari `stage3/anomaly-setup` (commit `574a626`). Cara kerjanya: dari
kotak + label tiap track, dihitung 12 fitur per frame, lalu LSTM
autoencoder menilai seberapa "aneh" pola geraknya (reconstruction
error). Kalau rata-rata skor satu buffer 30 detik melewati ambang
μ+3σ = 2,268270, buffer itu anomali dan aturan diagnosis menebak
penyebabnya (HUDDLING / LETHARGY / PECKING_OUTBREAK / PANIC).
Status: sehat = tidak ada anomali; dicurigai = anomali di satu buffer;
sakit = penyebab yang sama di 3 buffer berturut-turut. Semua ambang
**PROVISIONAL** — belum tervalidasi pada ayam sakit beneran (tidak ada
label sakit di data apa pun). Checkpoint `stage3_lstm_ae.pt` TIDAK ada
di repo (unduh dari Drive, lihat bagian 6.4).

**32. `model.py` — Otaknya Stage 3 (LSTM autoencoder).**
Class `LSTMAutoencoder`: terima 12 fitur, tekan jadi 16 angka
(latent), lalu kembangkan lagi. Masukan: sequence (32 langkah, 12
fitur). Keluaran: `score()` = seberapa jauh hasil kembangan meleset
dari aslinya (reconstruction error) — makin besar, makin aneh polanya.

**33. `feature_extractor.py` — Penerjemah tracking jadi 12 fitur.**
Ubah kotak + label tiap frame jadi sequence fitur: kecepatan,
perubahan arah, luas/aspek kotak, jarak ke tetangga terdekat,
kepadatan lokal, diam/tidak, dan 2 fitur perilaku (seberapa sering
label berubah + seberapa stabil). Masukan: catatan tracking
(frame, track_id, x, y, w, h, behavior). Keluaran: array
(jumlah window, 32, 12) + info tiap window.

**34. `inference.py` — Penilai anomali (Stage3Scorer).**
Muat checkpoint LSTM-AE sekali, lalu nilai window demi window.
Masukan: catatan tracking atau sequence fitur. Keluaran: skor tiap
window + flag anomali (skor > ambang). Dipakai `live_demo.py` buat
nilai buffer 30 detik tiap track. Bisa juga jalan sendiri via CLI.

**35. `train.py` — Sekolahnya Stage 3.**
Latih LSTM-AE dari sequence normal (ayam sehat): 50 epoch, batch 32,
Adam lr 1e-3. Masukan: file sequence `.npy`. Keluaran: checkpoint
`.pt` (bobot + ambang + statistik normalisasi).

**36. `prepare_sequences.py` — Siapin data latih v1.**
Ubah output tracking jadi sequence buat latih v1 — hard-coded ke
video contoh fCam16 (frame 1400x900). Dipakai sekali waktu itu saja.

**37. `prepare_sequences_v2.py` — Siapin data latih v2.**
Versi umum dari `prepare_sequences.py`: baca pasangan tracks +
prediksi Stage 2 fine-tune dari 5 video (091, 080, 075, kandang
atas + miring) jadi 22.910 sequence (19.474 latih / 3.436 val).
Dipakai buat latih v2.

**38. `eval_test_set.py` — Uji Stage 3 di test set berlabel.**
Nilai checkpoint di test set yang punya label sakit/sehat (kalau ada).
Di proyek ini tidak ada label sakit beneran, jadi file ini belum
pernah menghasilkan angka yang bisa dikutip.

**39. `evaluate_v2.py` — Evaluasi jujur v2.**
Ukur statistik error val (mean, p95, p99), FPR jujur split-half
(0,87%), dan deteksi perturbasi sintetis (teleport, speed spike,
frozen). Hasilnya: val loss 0,2945; blind spot stillness bertahan
(ayam beku cuma 3/500 ketangkap).

**40. `diagnose.py` — Aturan diagnosis (PROVISIONAL).**
Pohon keputusan dari dokumen Part 2 untuk satu buffer 30 detik:
overlap tinggi → HUDDLING; resting > 85% + kecepatan ~0 → LETHARGY;
agonistic tinggi + variansi kecepatan melonjak → PECKING_OUTBREAK
(tidak pernah terjadi dengan Stage 2 yang 3 kelas); kalau tidak ada
yang cocok → PANIC. Plus `health_status()`: sehat / dicurigai /
sakit. Diukur di 1.218 buffer normal: HUDDLING bunyi 18,6%,
LETHARGY 27,8% — jadi aturan ini sering bunyi pada ayam sehat.

**41. `measure_diagnosis_rates.py` — Ukur seberapa sering aturan bunyi.**
Hitung, di video normal, berapa % buffer 30 detik yang memenuhi
syarat tiap aturan diagnosis. Masukan: pasangan tracks + prediksi.
Keluaran: laporan rate (HUDDLING 18,6%, LETHARGY 27,8%, PECKING 0%).

### 5.8 `backend/visualization/` — Dashboard

**42. `dashboard.py` — TODO, masih kosong.**
Cuma satu baris komentar: "Streamlit dashboard". Belum ada isi.

### 5.9 `tests/` — Tes otomatis

**43. `test_stage2.py` — 10 tes Stage 2.**
Ngetes mapping 15→4 (lengkap + normalisasi + unknown), sampling frame
merata, bentuk hasil preprocessing, clip builder (video sintetis +
skala koordinat), manifest data prep (termasuk pooping dikecualikan),
extract frames, dan plumbing inference pretrained. Ringan, tanpa
dataset asli (semua fixture dibuat sintetis) — kecuali tes plumbing
yang mengunduh checkpoint VideoMAE-Small (±90 MB, sekali saja) dan
jalan di CPU.

**44. `test_live_demo.py` — 22 tes live demo.**
Ngetes helper `live_demo.py` tanpa model dan tanpa video asli:
TrackState (siap sesudah 16 frame, reset saat hilang, statis vs
bergerak), pilih track yang paling lama tidak diklasifikasi,
`draw_tracks` di frame kosong, default argparse + `is_url`,
`open_capture` file yang tidak ada, plus 13 tes sambungan Stage 3
(flag `--stage3-checkpoint`/`--no-stage3`, `resolve_stage3`,
`majority_behavior`, `add_record`, `finalize_health_buffer` sehat /
LETHARGY / data kurang / multi-track, `densify_records` interpolasi
+ gap, `draw_tracks` dengan status kesehatan).
Jalankan: `pytest tests/test_live_demo.py -v`.

**45. `test_stage1.py` — TODO, masih kosong.** Satu baris: "Stage 1 tests".
**46. `test_stage3.py` — TODO, masih kosong.** Satu baris: "Stage 3 tests".
**47. `test_api.py` — TODO, masih kosong.** Satu baris: "API tests".

**48. `test_stage3_features.py` — 7 tes feature extractor.**
Ngetes 12 fitur Stage 3: bentuk output, kecepatan, diam, tetangga
terdekat, interpolasi gap, dan label perilaku (ganti label +
stabilitas). Tanpa model, tanpa data asli.

**49. `test_stage3_diagnose.py` — 7 tes aturan diagnosis.**
Ngetes pohon keputusan `diagnose.py`: HUDDLING, LETHARGY, PANIC
(fallback), `health_status` sehat / dicurigai / sakit, dan flag
`provisional` yang selalu True. Tanpa model, tanpa data asli.

Total tes yang beneran jalan sekarang: 46 (10 Stage 2 + 22 live demo
+ 14 Stage 3) — semuanya lolos (`pytest`, commit `574a626`).

## 6. Cara jalanin

### 6.1 Latihan model (training, di Colab — GPU T4)

Training tidak jalan di laptop/VM — jalan di Google Colab (gratis,
ada GPU). User yang Run All notebook, asisten tidak nungguin di HP:
checkpoint tersimpan otomatis ke Drive tiap 120 detik + bisa resume.

| Latihan | Notebook | Akun | Keterangan |
|---|---|---|---|
| Stage 1 ChickenDet | `Colab-ChickenDet-RTDETRv2-Official.ipynb` | — | RT-DETRv2-S, 50 epoch, config `rtdetrv2_r18vd_120e_coco.yml` |
| Stage 2 VideoMAE | `backend/stage2_behavior/notebooks/Colab-ChickenAct-VideoMAE.ipynb` | pandumanis72@gmail.com | 10 epoch, LR 5e-5, batch 16, seed 42 |
| Fine-tune v2 | `backend/stage2_behavior/notebooks/Colab-BigBroiler-Finetune.ipynb` | pandumanis72@gmail.com | Dari model Stage 2, 4 epoch, LR 1e-5 |

Notebook ada juga di Drive, folder `PBL-Ayam/notebooks/`. Dataset
diunduh di server Google (Colab), tidak makan kuota data HP.
Perhatian: notebook fine-tune di-pin `transformers>=4.46,<5` — karena
checkpoint Stage 2 disimpan dengan transformers 4.x (nama bias
`q_bias`/`v_bias`); di 5.x namanya berubah jadi `query.bias`/
`value.bias` sehingga bobot tidak termuat penuh.

### 6.2 Uji video (di VM, CPU)

Yang dipakai: venv `~/workspace/.venv-rtdetr` (torch CPU,
transformers, accelerate). Langkahnya sama buat tiap video:

```bash
# 1. Siapkan video 1280x720, 10 fps
ffmpeg -i video_asli.mp4 -vf scale=1280:720 -r 10 video_720p_10fps.mp4

# 2. Tracking Stage 1 (threshold 0,6)
python backend/stage1_detection/track_video.py \
    --video video_720p_10fps.mp4 \
    --out backend/stage2_behavior/results/<nama_uji>/tracks.json \
    --thresh 0.6

# 3. Inference Stage 2 (model fine-tune v2, stride 8, margin 1,3)
python backend/stage2_behavior/infer_video_batched.py \
    --video video_720p_10fps.mp4 \
    --tracks backend/stage2_behavior/results/<nama_uji>/tracks.filtered.json \
    --checkpoint backend/stage2_behavior/models_finetune \
    --stride 8 --margin 1.3 --resume \
    --out-dir backend/stage2_behavior/results/<nama_uji>

# 4. Render video berlabel
python backend/stage2_behavior/render_annotated_video.py \
    --video video_720p_10fps.mp4 \
    --tracks backend/stage2_behavior/results/<nama_uji>/tracks.filtered.json \
    --predictions backend/stage2_behavior/results/<nama_uji>/track_predictions_filtered.json \
    --out backend/stage2_behavior/results/<nama_uji>/video_berlabel.mp4

# 5. (Opsional, kalau ada kunci jawaban) Bandingkan ke GT
python backend/stage2_behavior/compare_gt.py \
    --tracks ... --predictions ... --gt video.csv
```

Catatan: inference CPU lambat (±0,35 klip/detik di VM) — video 10 menit
bisa makan 6–13 jam. Side-view jauh lebih lama dari top-view (lebih
banyak klip: 17.254 vs 5.939 di kandang sesi 1). Resume dari
`clip_results.jsonl` bekerja kalau VM restart di tengah jalan.

Tes otomatis: `python -m pytest tests/ -v` (19 tes, semua lolos).

### 6.3 Live demo di laptop (presentasi 2 Des)

Sudah ada panduan lengkap + script-nya — baca:
**[`LIVE-DEMO-LAPTOP.md`](LIVE-DEMO-LAPTOP.md)** dan script
[`backend/integration/live_demo.py`](backend/integration/live_demo.py).

Ringkasnya: MediaMTX jalan di laptop (`docker compose up -d`),
OBS stream ke `rtmp://127.0.0.1:1935/live`, script tarik
`rtsp://127.0.0.1:8554/live`, jendela live muncul + rekaman
`live_demo_output.mp4`. Demo 25 menit, bukan realtime beneran
(0,24 fps di VM CPU; di laptop 4+ core diharapkan ±1 fps).
Yang masih butuh: spek/OS laptop, install Docker + OBS, salin
`best_final.pth` + folder `RT-DETR/rtdetrv2_pytorch` ke laptop,
dan **tes jalur RTSP di laptop sebelum 2 Des** (belum pernah teruji).

### 6.4 Yang BELUM jadi (jujur)

| Bagian | Status |
|---|---|
| **Stage 3 (LSTM-AE)** | Sudah di-merge ke branch ini (commit `574a626`) dan disambungin ke demo live (`live_demo.py`): tiap track dinilai per buffer 30 detik → SEHAT / DICURIGAI / SAKIT (PROVISIONAL). Checkpoint `stage3_lstm_ae.pt` TIDAK di repo — unduh dari Drive (folder `PBL-Ayam/runs/`, file `stage3_lstm_ae_v2.pt`). Ambang diagnosis belum tervalidasi pada ayam sakit beneran; aturan sering bunyi pada ayam sehat (HUDDLING 18,6%, LETHARGY 27,8%); blind spot stillness masih ada. Integrasi ke FastAPI/Firebase belum jalan. |
| **Firebase + API** | `backend/api/` masih kerangka (TODO). Project Firebase di dokumen: `chicken-anomaly-detection`. Belum ada koneksi jalan. |
| **Aplikasi Kotlin** | Kerangka di `mobile-app/` (Gradle + manifest + folder kosong). Tidak ada satu pun file `.kt` di seluruh riwayat repo. Aplikasi yang sudah ada ada di sisi user, bukan di repo. |
| **VPS** | Belum dipilih (belum ada IP/spek/akses). Demo 2 Des pakai laptop, bukan VPS. |
| **Dashboard** | `backend/visualization/dashboard.py` masih TODO. |
| **Pipeline live utuh** | `backend/integration/pipeline.py` masih kerangka. Yang jalan buat demo: `live_demo.py` (Stage 1+2+3, Stage 3 opsional). |
| **Uji FPS RTX 3060** | Target dokumen 30 FPS — belum pernah diukur. |

## 7. Peta repo (biar tidak tersesat)

```
chicken-anomaly-system/
├── DOKUMENTASI.md              ← dokumen ini
├── LIVE-DEMO-LAPTOP.md         ← panduan demo live di laptop
├── README.md                   ← dokumentasi teknis + semua angka hasil uji
├── backend/
│   ├── stage1_detection/       → tracking: track_video.py, filter_static_tracks.py
│   ├── stage2_behavior/        → perilaku: infer_video_batched.py, render_annotated_video.py,
│   │                              compare_gt.py, models/ (Stage 2), models_finetune/ (v2),
│   │                              notebooks/ (Colab), results/ (hasil tiap uji video),
│   │                              data_prep/ (pembuat dataset latih)
│   ├── stage3_anomaly/         → LSTM-AE v2 + diagnosis (PROVISIONAL)
│   ├── integration/            → live_demo.py (Stage 1+2+3), pipeline.py (kerangka), buffer_manager.py (TODO)
│   ├── api/                    → main.py (kerangka FastAPI), firebase_client.py + routes.py (TODO)
│   └── visualization/          → dashboard.py (TODO)
├── mobile-app/                 → kerangka Android (belum ada kode Kotlin)
├── firebase/                   → config Firebase (lihat MOBILE_FIREBASE_GUIDE.md di docs/)
├── streaming-setup/            → setup OBS + MediaMTX
├── docs/                       → panduan tambahan (arsitektur, API, mobile-Firebase, git workflow)
└── tests/                      → tes otomatis (46 tes jalan: 10 stage2 + 22 live demo + 14 stage3)
```

Branch yang dipakai di repo ini:

| Branch | Isi |
|---|---|
| `main` | Branch utama (default GitHub) |
| `stage1/detection-setup` | Kerjaan Stage 1 (ChickenDet) |
| `stage2/behavior-setup` | **Branch kerja sekarang** — Stage 2 + fine-tune + semua uji video + live demo |
| `stage3/anomaly-setup` | Stage 3 LSTM-AE (Ysoap/Ellen) |
| `mobile/android-setup` | Aplikasi Android (cuma setup awal) |
| `integration/pipeline` | Integrasi pipeline |
| `infra/streaming-firebase` | Streaming + Firebase |
| `develop` | Branch gabungan |

---

*Dokumen ini ditulis 22 Nov 2026, dari hasil baca langsung semua
49 file `.py` di branch `stage2/behavior-setup` (commit `574a626`,
merge Stage 3 v2) + verifikasi angka ke file `gt_comparison.json` dan
`track_predictions_filtered.json`. Kalau ada angka yang berubah karena
uji baru, yang berlaku adalah file hasil uji terbaru — bukan dokumen ini.*
