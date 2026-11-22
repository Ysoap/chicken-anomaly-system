"""Demo LIVE di laptop: stream -> ChickenDet + ByteTrack -> VideoMAE -> jendela live.

Alur (sama seperti uji video offline, tapi streaming):
    OBS --RTMP--> MediaMTX --RTSP--> script ini --kotak+label--> jendela live
    (atau file video lokal sebagai pengganti stream, buat tes)

Script ini TIDAK menulis ulang logika model — yang dipakai ulang:
- Stage 1: ``track_video.load_model`` + ``track_video.predict``
  (ChickenDet RT-DETRv2-S + ByteTrack, ``supervision``) — bobot
  ``best_final.pth`` (DI LUAR repo, sama seperti ``track_video.py``).
- Stage 2: ``videomae_utils.load_model`` + ``preprocess_frames`` dan
  ``infer_video_batched.predict_batch`` (VideoMAE fine-tune v2) +
  ``clip_builder.square_crop`` (crop persegi margin 1,3).
- Stage 3 (OPSIONAL): ``inference.Stage3Scorer`` + ``diagnose``
  (LSTM-AE v2 + aturan diagnosis) — checkpoint
  ``stage3_lstm_ae.pt`` (DI LUAR repo, unduh dari Drive).
  Tiap track dinilai per buffer 30 detik; status
  SEHAT / DICURIGAI / SAKIT tampil di bawah label perilaku.
  Kalau checkpoint tidak ada, demo tetap jalan dengan label
  perilaku saja (Stage 3 tidak pernah jadi syarat jalan).
- Warna label: ``render_annotated_video.CLASS_COLORS``.

JUJUR SOAL STAGE 3 (baca sebelum percaya statusnya):
- Ambang diagnosis PROVISIONAL — belum tervalidasi pada ayam sakit
  beneran, karena TIDAK ADA label sakit/sehat di data apa pun.
- Aturan diagnosis sering bunyi pada ayam sehat: di 1.218 buffer
  normal 30 detik, HUDDLING 18,6% dan LETHARGY 27,8%.
- LSTM tidak bisa menangkap ayam yang berhenti bergerak (blind
  spot stillness: ayam beku cuma 3/500 ketangkap di tes).
- Jadi status di jendela adalah "dugaan sementara", bukan vonis.

Yang BARU di sini cuma orkestrasi live-nya: sampling hemat CPU,
buffer klip 16 frame per track, throttle klasifikasi, tahan lag
(buffer capture 1 + skip frame), reconnect kalau stream putus, dan
tampilan + rekaman video berlabel.

Bukan realtime beneran: di CPU, deteksi + klasifikasi lambat — terukur
di VM (1,5 CPU): 0,24 frame/detik proses (61 frame dalam 256 detik),
jadi jendela live jalan seperti "slideshow lambat" dari kejadian
terkini. Di laptop 4+ core diharapkan ~1 frame/detik. Label tiap
track diperbarui tiap beberapa detik (label lama tetap tampil di
antaranya). Untuk demo 25 menit itu cukup; jangan dipakai buat jaga
kandang 24/7.

    # Stream RTSP dari MediaMTX di laptop yang sama:
    python backend/integration/live_demo.py
    # File video lokal (tes tanpa OBS/MediaMTX):
    python backend/integration/live_demo.py --source /path/ke/video.mp4 \\
        --no-display --out /tmp/demo.mp4 --max-frames 120
    # Dengan Stage 3 (butuh checkpoint stage3_lstm_ae.pt):
    python backend/integration/live_demo.py --source /path/ke/video.mp4 \\
        --stage3-checkpoint /path/ke/stage3_lstm_ae.pt
    # Tanpa Stage 3 (hanya label perilaku):
    python backend/integration/live_demo.py --no-stage3
    # Berhenti: tekan 'q' di jendela live, atau Ctrl+C.
"""

import argparse
import os
import sys
import time
from collections import Counter, deque
from types import SimpleNamespace

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Konstanta (sama seperti pipeline offline)
# ---------------------------------------------------------------------------
DEFAULT_RTSP = "rtsp://127.0.0.1:8554/live"
DEFAULT_DETECTOR_WEIGHTS = os.path.expanduser(
    "~/workspace/pbl-ayam-obs-rtsp/best_final.pth")
DEFAULT_RTDETR_REPO = os.path.expanduser(
    "~/workspace/pbl-ayam-obs-rtsp/RT-DETR/rtdetrv2_pytorch")
CLIP_LEN = 16               # frame per klip VideoMAE
DEFAULT_FPS = 10.0          # dipakai tracker + VideoWriter kalau fps sumber tak diketahui

# Warna BGR per kelas — diisi dari render_annotated_video.CLASS_COLORS
# saat main() jalan (fallback di bawah kalau modul itu tak bisa diimpor).
FALLBACK_COLORS = {
    "INGESTIVE": (0, 200, 0),    # hijau
    "ACTIVE": (0, 165, 255),     # oranye
    "RESTING": (255, 100, 0),    # biru
}
DEFAULT_COLOR = (255, 255, 255)  # putih: belum ada label / statis

# --- Stage 3 (opsional) ---
STAGE3_VM_DEFAULT = os.path.expanduser(
    "~/workspace/pbl-ayam-obs-rtsp/stage3_v2_training/checkpoint/"
    "stage3_lstm_ae.pt")
STAGE3_BUFFER_SECONDS = 30.0     # panjang buffer diagnosis (detik)
HEALTH_LABELS = ("sehat", "dicurigai", "sakit")
HEALTH_COLORS = {                # warna BGR status kesehatan
    "sehat": (0, 200, 0),        # hijau
    "dicurigai": (0, 215, 255),  # kuning
    "sakit": (0, 0, 255),        # merah
}


# ---------------------------------------------------------------------------
# State per track (murni Python — bisa dites tanpa model)
# ---------------------------------------------------------------------------
class TrackState:
    """Jejak satu track di demo live: buffer crop + label terakhir."""

    def __init__(self, track_id):
        self.track_id = track_id
        self.crops = deque(maxlen=CLIP_LEN)      # crop RGB 224x224
        self.first_center = None   # pusat bbox frame pertama track ini
        self.max_disp = 0.0        # perpindahan pusat terjauh SEUMUR track
        self.consec = 0        # berapa frame proses berurutan track ini hadir
        self.n_processed = 0   # total frame proses yang melibatkan track ini
        self.label = None
        self.confidence = None
        self.last_classified = 0.0   # detik (monotonic)
        self.static = False
        # --- Stage 3 (opsional): rekaman per-frame + status kesehatan ---
        self.records = deque(maxlen=240)  # dict frame/track_id/x/y/w/h/behavior
        self.health = None       # None | "sehat" | "dicurigai" | "sakit"
        self.health_cause = None  # None | HUDDLING/LETHARGY/PECKING_OUTBREAK/PANIC
        self.health_score = None  # mean reconstruction error buffer terakhir
        self.health_causes = []   # penyebab tiap buffer, kronologis (maks 6)
        self.buffer_start = None  # read_idx awal buffer 30 detik berjalan

    def add_record(self, frame_idx, bbox, behavior):
        """Simpan satu observasi untuk Stage 3: nomor frame BACA (bukan
        frame proses) + bbox + label perilaku saat itu (boleh None).
        Nomor frame baca dipakai supaya interpolasi feature_extractor
        merekonstruksi gerak per-frame seperti data latih (10 fps);
        kalau pakai nomor frame proses, kecepatan per-langkah jadi ~5x
        lebih besar dan skor anomali tidak lagi sebanding ambang latih."""
        x1, y1, x2, y2 = (float(v) for v in bbox)
        self.records.append({
            "frame": int(frame_idx), "track_id": self.track_id,
            "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
            "behavior": behavior,
        })

    def add_frame(self, crop, center):
        """Tambah satu frame proses. Crop harus dari frame proses
        berurutan — pemanggil WAJIB memanggil ``reset_window()`` dulu
        kalau track sempat hilang di frame proses sebelumnya."""
        self.crops.append(crop)
        if self.first_center is None:
            self.first_center = center
        else:
            dx = center[0] - self.first_center[0]
            dy = center[1] - self.first_center[1]
            self.max_disp = max(self.max_disp, (dx * dx + dy * dy) ** 0.5)
        self.consec += 1
        self.n_processed += 1

    def reset_window(self):
        """Track sempat hilang: buang jendela klip supaya klip berikutnya
        tidak tercampur frame lama (sama seperti syarat jendela penuh di
        ``infer_video_batched.windows_for_track``). Statistik seumur
        track (first_center/max_disp) TIDAK direset — sama seperti
        filter statis offline yang memakai seluruh riwayat track."""
        self.crops.clear()
        self.consec = 0

    @property
    def ready(self):
        """Punya 16 frame berurutan penuh -> bisa diklasifikasi."""
        return self.consec >= CLIP_LEN and len(self.crops) == CLIP_LEN

    def max_displacement(self):
        """Perpindahan pusat bbox terjauh dari pusat pertama (px),
        dihitung SEUMUR track — sama seperti filter statis offline."""
        return self.max_disp

    def update_static(self, min_displacement):
        """Tandai statis kalau nyaris tidak bergerak (benda mati, sama
        seperti ambang 10 px di ``filter_static_tracks`` offline)."""
        self.static = (self.consec >= CLIP_LEN
                       and self.max_displacement() < min_displacement)
        return self.static


def pick_track_to_classify(states, now, track_reclassify_s):
    """Pilih SATU track yang siap diklasifikasi (yang paling lama tidak
    diklasifikasi). Kembalikan None kalau tidak ada yang siap."""
    ready = [s for s in states.values()
             if s.ready and not s.static
             and now - s.last_classified >= track_reclassify_s]
    if not ready:
        return None
    return min(ready, key=lambda s: s.last_classified)


# ---------------------------------------------------------------------------
# Stage 3 (opsional): status sehat / dicurigai / sakit — PROVISIONAL
# ---------------------------------------------------------------------------
def majority_behavior(behaviors):
    """Label Stage 2 yang paling sering muncul (abaikan None).
    Kembalikan None kalau tidak ada label sama sekali."""
    counts = Counter(b for b in behaviors if b is not None)
    if not counts:
        return None
    return counts.most_common(1)[0][0]


def resolve_stage3(args, repo_root):
    """Tentukan checkpoint Stage 3 yang dipakai (atau nonaktifkan).

    Urutan cari: --stage3-checkpoint > env STAGE3_CHECKPOINT >
    backend/stage3_anomaly/models/stage3_lstm_ae.pt (di repo) >
    default VM. Kembalikan (path_atau_None, aktif, alasan).
    Stage 3 TIDAK PERNAH menghentikan demo: kalau checkpoint tidak
    ketemu, demo tetap jalan dengan label perilaku saja.
    """
    if getattr(args, "no_stage3", False):
        return None, False, "dimatikan (--no-stage3)"
    explicit = []
    if getattr(args, "stage3_checkpoint", None):
        explicit.append(("argumen --stage3-checkpoint",
                         args.stage3_checkpoint))
    env_path = os.environ.get("STAGE3_CHECKPOINT")
    if env_path:
        explicit.append(("env STAGE3_CHECKPOINT", env_path))
    # Path yang disebut eksplisit tapi tidak ada = kemungkinan salah
    # ketik: laporkan, jangan diam-diam pakai checkpoint lain.
    for label, path in explicit:
        if not os.path.exists(path):
            return None, False, "%s tidak ditemukan: %s" % (label, path)
    candidates = list(explicit)
    candidates.append(("repo backend/stage3_anomaly/models/"
                       "stage3_lstm_ae.pt",
                       os.path.join(repo_root, "backend", "stage3_anomaly",
                                    "models", "stage3_lstm_ae.pt")))
    candidates.append(("default VM", STAGE3_VM_DEFAULT))
    for label, path in candidates:
        if path and os.path.exists(path):
            return path, True, label
    tried = ", ".join(p for _, p in candidates if p)
    return None, False, ("checkpoint tidak ditemukan "
                         "(dicari di: %s)" % tried)


def densify_records(records, start_frame, end_frame, max_gap=30):
    """Rapatkan catatan ke tiap frame baca (interpolasi linear).

    Live demo cuma punya bbox tiap N frame baca (detect-every), tapi
    feature_extractor menghitung jarak tetangga HANYA dari frame yang
    teramati — frame yang tidak teramati dianggap "tidak ada ayam
    lain" (nn_distance=1,0) sehingga skor anomali meledak (~10
    padahal normalnya ~0,05 di video 091). Dengan merapatkan dulu,
    tetangga dihitung di tiap frame seperti data latih (10 fps penuh).
    Gap observasi > max_gap TIDAK diinterpolasi (biar extractor
    memisah segmen seperti biasa). Behavior dibawa maju (carry forward).
    """
    by_track = {}
    for r in records:
        by_track.setdefault(r["track_id"], []).append(r)
    dense = []
    for tid, recs in by_track.items():
        recs = sorted((r for r in recs
                       if start_frame <= r["frame"] < end_frame),
                      key=lambda r: r["frame"])
        if not recs:
            continue
        runs = [[recs[0]]]
        for prev, cur in zip(recs, recs[1:]):
            if cur["frame"] - prev["frame"] > max_gap:
                runs.append([cur])
            else:
                runs[-1].append(cur)
        for run in runs:
            for a, b in zip(run, run[1:]):
                f0, f1 = a["frame"], b["frame"]
                for f in range(f0, f1):
                    t = (f - f0) / max(f1 - f0, 1)
                    dense.append({
                        "frame": f, "track_id": tid,
                        "x": a["x"] + t * (b["x"] - a["x"]),
                        "y": a["y"] + t * (b["y"] - a["y"]),
                        "w": a["w"] + t * (b["w"] - a["w"]),
                        "h": a["h"] + t * (b["h"] - a["h"]),
                        "behavior": a["behavior"],
                    })
            dense.append(dict(run[-1]))
    dense.sort(key=lambda r: (r["frame"], str(r["track_id"])))
    return dense


def finalize_health_buffer(st, scorer, stage3, frame_size, buffer_frames,
                           min_records, now_frame, all_records=None):
    """Nilai satu buffer 30 detik satu track dengan Stage 3.

    ``scorer``: Stage3Scorer (punya .window/.threshold/.score_sequences).
    ``stage3``: namespace berisi extract_sequences, diagnose_buffer,
    health_status (dari backend/stage3_anomaly). Dipakai supaya fungsi
    ini bisa dites dengan scorer palsu tanpa memuat model.
    ``all_records``: catatan SEMUA track (bukan cuma track ini) —
    dipakai supaya jarak tetangga/kepadatan dihitung benar; kalau
    None, cuma catatan track ini yang dipakai (fitur tetangga jadi
    1,0/0,0 dan skor tidak lagi sebanding ambang latih).

    Aturan anomali buffer (adaptasi live, BUKAN aturan Stage 3 sendiri):
    buffer dianggap anomali kalau RATA-RATA skor window-nya melewati
    ambang — rata-rata dipakai supaya satu window liar tidak langsung
    menaikkan "dicurigai". Kembalikan ringkasan dict kalau buffer
    berhasil dinilai, None kalau data kurang (buffer diulang dari awal).
    """
    if st.buffer_start is None:
        st.buffer_start = now_frame
        return None
    end_frame = st.buffer_start + buffer_frames
    pool = list(all_records) if all_records is not None else list(st.records)
    own_recs = [r for r in pool
                if r["track_id"] == st.track_id
                and st.buffer_start <= r["frame"] < end_frame]
    if len(own_recs) < min_records:
        st.buffer_start = now_frame   # data kurang -> mulai buffer baru
        return None
    # Rapatkan semua track ke tiap frame (lihat densify_records) supaya
    # jarak tetangga/kepadatan dihitung seperti data latih.
    dense = densify_records(pool, st.buffer_start, end_frame)
    sequences, meta = stage3.extract_sequences(
        dense, window=scorer.window,
        stride=max(1, scorer.window // 2), frame_size=frame_size)
    idx = [i for i, w in enumerate(meta["windows"])
           if w["track_id"] == st.track_id]
    if not idx:
        st.buffer_start = now_frame
        return None
    own = sequences[idx]
    scored = scorer.score_sequences(own)
    scores = [s["score"] for s in scored]
    mean_score = float(sum(scores) / len(scores))
    is_anomaly = mean_score > scorer.threshold
    behaviors = []
    for i in idx:
        w = meta["windows"][i]
        in_window = [r["behavior"] for r in dense
                     if w["start_frame"] <= r["frame"] <= w["end_frame"]]
        behaviors.append(majority_behavior(in_window))
    diag = stage3.diagnose_buffer(
        [own[j] for j in range(own.shape[0])],
        behaviors, is_anomaly, track_id=st.track_id)
    st.health_causes.append(diag["cause"])
    st.health_causes = st.health_causes[-6:]
    st.health = stage3.health_status(st.health_causes)
    st.health_cause = diag["cause"]
    st.health_score = mean_score
    st.buffer_start = end_frame
    return {
        "track_id": st.track_id,
        "mean_score": mean_score,
        "threshold": float(scorer.threshold),
        "is_anomaly": bool(is_anomaly),
        "cause": diag["cause"],
        "health": st.health,
        "n_windows": int(own.shape[0]),
    }


def health_counts(states):
    """Hitung berapa track di tiap status kesehatan (yang sudah dinilai)."""
    counts = Counter()
    for st in states.values():
        if st.health in HEALTH_LABELS:
            counts[st.health] += 1
    return counts


def draw_tracks(frame, tracked, states, colors):
    """Gambar kotak + 'ID n LABEL conf' di frame (BGR).

    ``tracked``: list dict {track_id, bbox}. ``states``: dict
    track_id -> TrackState. Track belum berlabel / statis digambar putih.
    Kalau track sudah dinilai Stage 3, tambah baris ke-2 di bawah label
    perilaku: status kesehatan + penyebab + "(PROV)".
    """
    for t in tracked:
        tid = t["track_id"]
        x1, y1, x2, y2 = (int(round(v)) for v in t["bbox"])
        st = states.get(tid)
        lines = []
        if st is not None and st.static:
            lines.append((f"ID {tid} (statis)", DEFAULT_COLOR))
        elif st is not None and st.label:
            lines.append((f"ID {tid} {st.label} {st.confidence:.2f}",
                          colors.get(st.label, DEFAULT_COLOR)))
        else:
            lines.append((f"ID {tid}", DEFAULT_COLOR))
        # Baris ke-2 (Stage 3, kalau sudah dinilai): status kesehatan.
        # "(PROV)" selalu ditulis — ambang diagnosis belum tervalidasi
        # pada ayam sakit beneran (tidak ada label sakit di data apa pun).
        if st is not None and st.health in HEALTH_LABELS:
            cause = f" · {st.health_cause}" if st.health_cause else ""
            lines.append((f"{st.health.upper()}{cause} (PROV)",
                          HEALTH_COLORS[st.health]))
        cv2.rectangle(frame, (x1, y1), (x2, y2), lines[0][1], 2)
        (_, th), _ = cv2.getTextSize(lines[0][0], cv2.FONT_HERSHEY_SIMPLEX,
                                     0.6, 2)
        line_h = th + 8
        base_y = max(y1 - 8, line_h * len(lines))
        for i, (text, color) in enumerate(lines):
            ty = base_y - i * line_h
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                          0.6, 2)
            cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty + 2),
                          color, -1)
            cv2.putText(frame, text, (x1 + 2, ty - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2,
                        cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Pembuka sumber (RTSP / file) — tahan putus
# ---------------------------------------------------------------------------
def is_url(source):
    return "://" in source


def open_capture(source):
    """Buka VideoCapture. Buffer 1 supaya kalau proses ketinggalan,
    frame lama dibuang (tidak menumpuk) — jendela selalu menampilkan
    kejadian terkini, bukan antrean lama."""
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


# ---------------------------------------------------------------------------
# Argumen CLI
# ---------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=DEFAULT_RTSP,
                    help="URL RTSP atau path file video lokal "
                         "(default: %(default)s).")
    ap.add_argument("--detector-weights", default=None,
                    help="Path best_final.pth ChickenDet. Default: env "
                         "CHICKENDET_WEIGHTS atau "
                         "~/workspace/pbl-ayam-obs-rtsp/best_final.pth.")
    ap.add_argument("--rtdetr-repo", default=None,
                    help="Folder rtdetrv2_pytorch (implementasi resmi "
                         "RT-DETRv2). Default: env CHICKENDET_RTDETR_REPO "
                         "atau ~/workspace/pbl-ayam-obs-rtsp/RT-DETR/"
                         "rtdetrv2_pytorch.")
    ap.add_argument("--checkpoint", default=None,
                    help="Folder model VideoMAE fine-tune v2. Default: "
                         "backend/stage2_behavior/models_finetune "
                         "(relatif terhadap repo).")
    ap.add_argument("--stage3-checkpoint", default=None,
                    help="File stage3_lstm_ae.pt (LSTM-AE v2). Kalau tidak "
                         "diisi, dicari di env STAGE3_CHECKPOINT, lalu "
                         "backend/stage3_anomaly/models/stage3_lstm_ae.pt, "
                         "lalu default VM. Kalau tidak ketemu, Stage 3 "
                         "nonaktif dan demo tetap jalan.")
    ap.add_argument("--no-stage3", action="store_true",
                    help="Matikan Stage 3 (hanya label perilaku).")
    ap.add_argument("--stage3-buffer-s", type=float,
                    default=STAGE3_BUFFER_SECONDS,
                    help="Panjang buffer diagnosis Stage 3 (detik, "
                         "default: %(default)s).")
    ap.add_argument("--thresh", type=float, default=0.6,
                    help="Threshold skor deteksi masuk tracker.")
    ap.add_argument("--track-buffer", type=int, default=30,
                    help="ByteTrack lost_track_buffer (frame).")
    ap.add_argument("--detect-every", type=int, default=5,
                    help="Deteksi tiap N frame baca (hemat CPU).")
    ap.add_argument("--margin", type=float, default=1.3,
                    help="Margin crop persegi klip (sama seperti offline).")
    ap.add_argument("--min-displacement", type=float, default=10.0,
                    help="Ambang gerak pusat bbox (px) untuk tandai statis.")
    ap.add_argument("--classify-interval", type=float, default=2.0,
                    help="Jeda minimum antar klasifikasi klip (detik).")
    ap.add_argument("--track-reclassify-s", type=float, default=5.0,
                    help="Satu track diklasifikasi ulang paling cepat tiap "
                         "N detik (label lama tetap tampil).")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="Batasi frame proses (0 = tanpa batas; buat tes).")
    ap.add_argument("--out", default="live_demo_output.mp4",
                    help="Video output berlabel (default: %(default)s).")
    ap.add_argument("--no-save", action="store_true",
                    help="Jangan simpan video output.")
    ap.add_argument("--no-display", action="store_true",
                    help="Jangan tampilkan jendela live (headless / tes).")
    ap.add_argument("--status-every", type=float, default=10.0,
                    help="Cetak status tiap N detik.")
    ap.add_argument("--reconnect-attempts", type=int, default=5,
                    help="Coba sambung ulang stream putus sebanyak ini.")
    ap.add_argument("--reconnect-delay", type=float, default=2.0,
                    help="Jeda antar percobaan sambung ulang (detik).")
    ap.add_argument("--window-title", default="PBL Ayam — LIVE demo")
    ap.add_argument("--device", default="cpu",
                    help="Device VideoMAE (cpu; GPU belum didukung demo).")
    return ap


def resolve_paths(args):
    """Lengkapi path model dari argumen / env / default repo."""
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    if args.detector_weights is None:
        args.detector_weights = os.environ.get(
            "CHICKENDET_WEIGHTS", DEFAULT_DETECTOR_WEIGHTS)
    if args.rtdetr_repo is None:
        args.rtdetr_repo = os.environ.get(
            "CHICKENDET_RTDETR_REPO", DEFAULT_RTDETR_REPO)
    if args.checkpoint is None:
        args.checkpoint = os.path.join(
            repo_root, "backend", "stage2_behavior", "models_finetune")
    return args


# ---------------------------------------------------------------------------
# Loop utama
# ---------------------------------------------------------------------------
def main(argv=None):
    args = build_parser().parse_args(argv)
    args = resolve_paths(args)
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(os.path.dirname(here))
    stage3_path, stage3_wanted, stage3_reason = resolve_stage3(
        args, repo_root)

    for label, path in (("bobot ChickenDet", args.detector_weights),
                        ("repo RT-DETRv2", args.rtdetr_repo),
                        ("checkpoint VideoMAE", args.checkpoint)):
        if not os.path.exists(path):
            print(f"ERROR: {label} tidak ditemukan: {path}")
            print("  Cek --detector-weights / --rtdetr-repo / --checkpoint, "
                  "atau env CHICKENDET_WEIGHTS / CHICKENDET_RTDETR_REPO.")
            return 2

    # --- Import kode inference yang sudah ada (SETELAH argumen dibaca,
    # supaya --rtdetr-repo bisa didahulukan di sys.path). ---
    sys.path.insert(0, args.rtdetr_repo)
    stage1_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "stage1_detection")
    stage2_dir = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "stage2_behavior")
    sys.path.insert(0, stage1_dir)
    sys.path.insert(0, stage2_dir)
    import supervision as sv  # noqa: E402
    import track_video as tv  # noqa: E402
    from clip_builder import square_crop  # noqa: E402
    from infer_video_batched import predict_batch  # noqa: E402
    from videomae_utils import (  # noqa: E402
        NUM_FRAMES, load_model as load_videomae, preprocess_frames,
    )
    try:
        from render_annotated_video import CLASS_COLORS  # noqa: E402
    except Exception:
        CLASS_COLORS = FALLBACK_COLORS

    # --- Stage 3 (opsional): LSTM-AE v2 + diagnosis PROVISIONAL. ---
    # stage3_dir disisipkan PALING DEPAN supaya `import inference`
    # mengambil backend/stage3_anomaly/inference.py (bukan
    # backend/stage2_behavior/inference.py). Modul lain di proses ini
    # tidak ada yang mengimpor nama `inference`/`train`/`model` polos.
    scorer = None
    stage3 = None
    if stage3_wanted:
        try:
            stage3_dir = os.path.join(repo_root, "backend", "stage3_anomaly")
            sys.path.insert(0, stage3_dir)
            from inference import Stage3Scorer  # noqa: E402
            from diagnose import diagnose_buffer, health_status  # noqa: E402
            from feature_extractor import extract_sequences  # noqa: E402
            scorer = Stage3Scorer(stage3_path, device="cpu")
            stage3 = SimpleNamespace(
                extract_sequences=extract_sequences,
                diagnose_buffer=diagnose_buffer,
                health_status=health_status)
            print(f"Stage 3 AKTIF ({stage3_reason}): {stage3_path}")
            print(f"  LSTM-AE v2, ambang {scorer.threshold:.4f} "
                  f"(mu+3sigma, window {scorer.window}); "
                  f"buffer {args.stage3_buffer_s:.0f} detik.")
            print("  Status sehat/dicurigai/sakit = PROVISIONAL: ambang "
                  "diagnosis belum tervalidasi pada ayam sakit beneran.")
        except Exception as e:  # Stage 3 tidak boleh mematikan demo.
            print(f"PERINGATAN: Stage 3 gagal dimuat ({e}) — "
                  "demo lanjut tanpa Stage 3.")
            scorer = None
            stage3 = None
    else:
        print(f"Stage 3 NONAKTIF: {stage3_reason}.")
        print("  Demo tetap jalan dengan label perilaku saja.")

    # Pakai path model dari argumen (track_video.py hardcode path VM-nya).
    tv.BEST = args.detector_weights
    tv.CONFIG = os.path.join(args.rtdetr_repo, "configs", "rtdetrv2",
                             "rtdetrv2_r18vd_120e_coco.yml")

    print(f"Sumber: {args.source}")
    print(f"Memuat ChickenDet: {args.detector_weights} ...")
    det_model, det_post = tv.load_model()
    print(f"Memuat VideoMAE fine-tune v2: {args.checkpoint} "
          f"(device={args.device}) ...")
    clf_model, _ = load_videomae(args.checkpoint, num_labels=None,
                                 device=args.device)
    id2label = getattr(clf_model.config, "id2label", None) or {}
    class_names = [id2label.get(i, id2label.get(str(i), f"class_{i}"))
                   for i in range(len(id2label))]
    print(f"Model siap. Kelas VideoMAE: {class_names}")
    print("Tekan 'q' di jendela live (atau Ctrl+C) untuk berhenti.")

    tracker = sv.ByteTrack(
        track_activation_threshold=args.thresh,
        lost_track_buffer=args.track_buffer,
        minimum_matching_threshold=0.8,
        frame_rate=10)
    states = {}          # track_id -> TrackState
    label_counts = Counter()
    n_clips = 0
    last_global_classify = 0.0

    cap = open_capture(args.source)
    if cap is None:
        print(f"ERROR: tidak bisa membuka sumber: {args.source}")
        print("  Kalau RTSP: pastikan MediaMTX jalan dan OBS sudah "
              "streaming (lihat LIVE-DEMO-LAPTOP.md).")
        return 2
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or DEFAULT_FPS
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    print(f"Stream: {vw}x{vh} @ {src_fps:.1f} fps; "
          f"deteksi tiap {args.detect_every} frame baca.")

    writer = None
    if not args.no_save:
        writer = cv2.VideoWriter(
            args.out, cv2.VideoWriter_fourcc(*"mp4v"), DEFAULT_FPS,
            (vw, vh))
        if not writer.isOpened():
            print(f"PERINGATAN: tidak bisa menulis {args.out} — "
                  "rekaman dimatikan.")
            writer = None
        else:
            print(f"Merekam video berlabel: {args.out}")

    t_start = time.monotonic()
    last_status = t_start
    read_idx = -1
    proc_idx = -1
    n_read = 0
    reconnects = 0
    display_ok = not args.no_display
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if not is_url(args.source):
                    print("File habis — selesai.")
                    break
                # Stream putus: coba sambung lagi, jangan langsung mati.
                reconnects += 1
                if reconnects > args.reconnect_attempts:
                    print(f"ERROR: stream putus {reconnects - 1}x, "
                          "menyerah.")
                    return 2
                print(f"Stream putus, coba sambung lagi "
                      f"({reconnects}/{args.reconnect_attempts}) ...",
                      flush=True)
                cap.release()
                time.sleep(args.reconnect_delay)
                cap = open_capture(args.source)
                if cap is None:
                    continue
                continue
            reconnects = 0
            n_read += 1
            read_idx += 1
            if read_idx % args.detect_every != 0:
                continue
            proc_idx += 1
            if args.max_frames and proc_idx >= args.max_frames:
                print(f"Batas --max-frames {args.max_frames} tercapai.")
                break

            # --- Stage 1: deteksi + tracking (dipakai ulang) ---
            boxes, scores = tv.predict(det_model, det_post, frame,
                                       args.thresh)
            if boxes:
                det = sv.Detections(
                    xyxy=np.array(boxes, dtype=np.float32),
                    confidence=np.array(scores, dtype=np.float32),
                    class_id=np.zeros(len(boxes), dtype=int))
            else:
                det = sv.Detections.empty()
            tracked = tracker.update_with_detections(det)
            cur = []
            for xyxy, tid, sc in zip(tracked.xyxy, tracked.tracker_id,
                                     tracked.confidence):
                cur.append({"track_id": int(tid),
                            "bbox": [float(v) for v in xyxy],
                            "score": float(sc)})

            # --- Kumpulkan crop 16 frame per track ---
            cur_ids = set()
            for t in cur:
                tid = t["track_id"]
                cur_ids.add(tid)
                st = states.setdefault(tid, TrackState(tid))
                try:
                    crop = square_crop(frame, t["bbox"],
                                       margin=args.margin)
                except ValueError:
                    continue
                cx = (t["bbox"][0] + t["bbox"][2]) / 2.0
                cy = (t["bbox"][1] + t["bbox"][3]) / 2.0
                st.add_frame(crop, (cx, cy))
                st.update_static(args.min_displacement)
                st.add_record(read_idx, t["bbox"], st.label)
            for tid, st in states.items():
                if tid not in cur_ids:
                    st.reset_window()   # sempat hilang -> jendela baru

            # --- Stage 2: klasifikasi SATU klip (throttle CPU) ---
            now = time.monotonic()
            if now - last_global_classify >= args.classify_interval:
                pick = pick_track_to_classify(
                    states, now, args.track_reclassify_s)
                if pick is not None:
                    tensor = preprocess_frames(list(pick.crops))
                    lid, name, probs = predict_batch(
                        clf_model, [tensor], args.device)[0]
                    pick.label = name
                    pick.confidence = float(probs[lid])
                    pick.last_classified = now
                    last_global_classify = now
                    n_clips += 1
                    label_counts[name] += 1
                    print(f"  klip #{n_clips}: ID {pick.track_id} -> "
                          f"{name} ({pick.confidence:.2f})", flush=True)

            # --- Stage 3: nilai buffer 30 detik tiap track (kalau aktif) ---
            if scorer is not None:
                buffer_frames = int(round(args.stage3_buffer_s * src_fps))
                min_records = max(
                    16, buffer_frames // args.detect_every // 2)
                all_records = [r for s in states.values()
                               for r in s.records]
                for tid in list(cur_ids):
                    st = states[tid]
                    if st.buffer_start is None:
                        st.buffer_start = read_idx
                        continue
                    if read_idx - st.buffer_start >= buffer_frames:
                        summary = finalize_health_buffer(
                            st, scorer, stage3, (vw, vh), buffer_frames,
                            min_records, read_idx, all_records)
                        if summary is not None:
                            cause = (f" ({summary['cause']})"
                                     if summary["cause"] else "")
                            print(f"  stage3: ID {summary['track_id']} "
                                  f"buffer {args.stage3_buffer_s:.0f} dtk -> "
                                  f"{summary['health']}{cause} "
                                  f"skor {summary['mean_score']:.2f} "
                                  f"(ambang {summary['threshold']:.2f}) "
                                  "[PROVISIONAL]", flush=True)

            # --- Gambar + tampilkan + rekam ---
            annotated = draw_tracks(frame.copy(), cur, states, CLASS_COLORS)
            if writer is not None:
                writer.write(annotated)
            if display_ok:
                try:
                    cv2.imshow(args.window_title, annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("Berhenti ('q' ditekan).")
                        break
                except Exception as e:  # headless (tanpa DISPLAY)
                    print(f"Jendela live tidak bisa dibuka ({e}) — "
                          "lanjut tanpa tampilan.")
                    display_ok = False

            # --- Status berkala ---
            now = time.monotonic()
            if now - last_status >= args.status_every:
                el = now - t_start
                status = (f"[{el:6.0f} dtk] baca {n_read / el:.1f} fps | "
                          f"proses {max(proc_idx + 1, 1) / el:.2f} fps | "
                          f"track aktif {len(cur_ids)} | klip {n_clips} | "
                          f"label {dict(label_counts)}")
                if scorer is not None:
                    hc = health_counts(states)
                    status += (f" | sehat {hc.get('sehat', 0)} "
                               f"dicurigai {hc.get('dicurigai', 0)} "
                               f"sakit {hc.get('sakit', 0)} [PROV]")
                print(status, flush=True)
                last_status = now
    except KeyboardInterrupt:
        print("\nBerhenti (Ctrl+C).")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display_ok:
            cv2.destroyAllWindows()

    el = time.monotonic() - t_start
    print(f"\nRingkasan: {proc_idx + 1} frame diproses dalam {el:.0f} dtk "
          f"({max(proc_idx + 1, 1) / max(el, 1):.2f} fps proses), "
          f"{n_clips} klip diklasifikasi, label {dict(label_counts)}.")
    if scorer is not None:
        hc = health_counts(states)
        print(f"Stage 3 (PROVISIONAL): sehat {hc.get('sehat', 0)} | "
              f"dicurigai {hc.get('dicurigai', 0)} | "
              f"sakit {hc.get('sakit', 0)} track.")
        print("  Ingat: ambang diagnosis belum tervalidasi pada ayam "
              "sakit beneran; aturan ini sering bunyi pada ayam sehat "
              "(HUDDLING 18,6%, LETHARGY 27,8% di data normal).")
    if writer is not None:
        print(f"Video berlabel tersimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
