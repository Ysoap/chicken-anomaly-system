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
- Warna label: ``render_annotated_video.CLASS_COLORS``.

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
    # Berhenti: tekan 'q' di jendela live, atau Ctrl+C.
"""

import argparse
import os
import sys
import time
from collections import Counter, deque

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


def draw_tracks(frame, tracked, states, colors):
    """Gambar kotak + 'ID n LABEL conf' di frame (BGR).

    ``tracked``: list dict {track_id, bbox}. ``states``: dict
    track_id -> TrackState. Track belum berlabel / statis digambar putih.
    """
    for t in tracked:
        tid = t["track_id"]
        x1, y1, x2, y2 = (int(round(v)) for v in t["bbox"])
        st = states.get(tid)
        if st is not None and st.static:
            color, text = DEFAULT_COLOR, f"ID {tid} (statis)"
        elif st is not None and st.label:
            color = colors.get(st.label, DEFAULT_COLOR)
            text = f"ID {tid} {st.label} {st.confidence:.2f}"
        else:
            color, text = DEFAULT_COLOR, f"ID {tid}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, 2)
        ty = max(y1 - 8, th + 4)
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
                print(f"[{el:6.0f} dtk] baca {n_read / el:.1f} fps | "
                      f"proses {max(proc_idx + 1, 1) / el:.2f} fps | "
                      f"track aktif {len(cur_ids)} | klip {n_clips} | "
                      f"label {dict(label_counts)}", flush=True)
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
    if writer is not None:
        print(f"Video berlabel tersimpan: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
