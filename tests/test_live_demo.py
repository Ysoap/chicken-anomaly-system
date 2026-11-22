"""Test live_demo — helper murni (tanpa model, tanpa video asli).

Jalankan dari root repo:  python -m pytest tests/test_live_demo.py -v
"""

import importlib.util
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE3_DIR = os.path.join(ROOT, "backend", "stage3_anomaly")
if STAGE3_DIR not in sys.path:
    sys.path.insert(0, STAGE3_DIR)
from diagnose import diagnose_buffer, health_status  # noqa: E402
from feature_extractor import extract_sequences  # noqa: E402


def _load_live_demo():
    path = os.path.join(ROOT, "backend", "integration", "live_demo.py")
    spec = importlib.util.spec_from_file_location("live_demo", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["live_demo"] = mod
    spec.loader.exec_module(mod)
    return mod


ld = _load_live_demo()


def _crop():
    return np.zeros((224, 224, 3), dtype=np.uint8)


def test_track_state_ready_setelah_16_frame():
    st = ld.TrackState(7)
    assert not st.ready
    for i in range(15):
        st.add_frame(_crop(), (100.0 + i, 100.0))
    assert not st.ready
    st.add_frame(_crop(), (115.0, 100.0))
    assert st.ready


def test_track_state_reset_window_saat_hilang():
    st = ld.TrackState(3)
    for i in range(16):
        st.add_frame(_crop(), (50.0, 50.0))
    assert st.ready
    st.reset_window()
    assert not st.ready
    assert st.consec == 0


def test_track_state_statis_dan_bergerak():
    diam = ld.TrackState(1)
    for _ in range(16):
        diam.add_frame(_crop(), (200.0, 150.0))
    assert diam.update_static(10.0) is True
    assert diam.static is True

    gerak = ld.TrackState(2)
    for i in range(16):
        gerak.add_frame(_crop(), (100.0 + i * 5.0, 100.0))
    assert gerak.update_static(10.0) is False
    assert gerak.static is False


def test_track_state_statis_hilang_setelah_bergerak():
    # Diam 16 frame -> statis; begitu bergerak 30 px -> bukan statis lagi.
    # (Displacement dihitung seumur track, bukan jendela 16 frame saja.)
    st = ld.TrackState(4)
    for _ in range(16):
        st.add_frame(_crop(), (300.0, 300.0))
    assert st.update_static(10.0) is True
    st.add_frame(_crop(), (330.0, 300.0))
    assert st.update_static(10.0) is False
    assert st.max_displacement() == pytest.approx(30.0)


def test_pick_track_paling_lama_tidak_diklasifikasi():
    a = ld.TrackState(1)
    b = ld.TrackState(2)
    for _ in range(16):
        a.add_frame(_crop(), (10.0, 10.0))
        b.add_frame(_crop(), (20.0, 20.0))
    a.last_classified = 100.0
    b.last_classified = 50.0
    pick = ld.pick_track_to_classify({1: a, 2: b}, now=200.0,
                                     track_reclassify_s=5.0)
    assert pick is b


def test_pick_track_lewati_statis_dan_baru_diklasifikasi():
    a = ld.TrackState(1)
    b = ld.TrackState(2)
    for _ in range(16):
        a.add_frame(_crop(), (10.0, 10.0))
        b.add_frame(_crop(), (20.0, 20.0))
    a.static = True            # statis -> dilewati
    b.last_classified = 199.0  # baru diklasifikasi -> dilewati
    pick = ld.pick_track_to_classify({1: a, 2: b}, now=200.0,
                                     track_reclassify_s=5.0)
    assert pick is None


def test_draw_tracks_jalan_di_frame_kosong():
    import cv2

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    st = ld.TrackState(5)
    st.label = "INGESTIVE"
    st.confidence = 0.93
    out = ld.draw_tracks(
        frame,
        [{"track_id": 5, "bbox": [100, 100, 200, 250]},
         {"track_id": 9, "bbox": [300, 300, 400, 450]}],
        {5: st}, ld.FALLBACK_COLORS)
    assert out.shape == frame.shape
    # Ada piksel tidak-hitam (kotak/teks tergambar).
    assert int(out.sum()) > 0
    assert cv2 is not None


def test_argparse_default_dan_is_url():
    args = ld.build_parser().parse_args([])
    assert args.source == "rtsp://127.0.0.1:8554/live"
    assert args.detect_every == 5
    assert args.thresh == 0.6
    assert ld.is_url("rtsp://127.0.0.1:8554/live") is True
    assert ld.is_url("/tmp/video.mp4") is False


def test_open_capture_file_tidak_ada():
    assert ld.open_capture("/tmp/tidak-ada-video-xyz.mp4") is None


# ---------------------------------------------------------------------------
# Stage 3 (opsional) — tanpa model (scorer palsu + fungsi stage3 asli)
# ---------------------------------------------------------------------------
def _stage3_ns():
    return SimpleNamespace(
        extract_sequences=extract_sequences,
        diagnose_buffer=diagnose_buffer,
        health_status=health_status)


class _FakeScorer:
    """Scorer palsu: semua window dapat skor yang sama."""

    window = 32
    threshold = 2.268270

    def __init__(self, score):
        self._score = score

    def score_sequences(self, sequences):
        n = sequences.shape[0]
        return [{"index": i, "score": float(self._score),
                 "is_anomaly": bool(self._score > self.threshold)}
                for i in range(n)]


def _records_still(track_id=1, n=60, behavior="RESTING"):
    """60 observasi tiap 5 frame baca (30 detik @10 fps), ayam diam."""
    st = ld.TrackState(track_id)
    for i in range(n):
        st.add_record(i * 5, [400, 300, 500, 400], behavior)
    st.buffer_start = 0
    return st


def test_argparse_stage3_flags_default():
    args = ld.build_parser().parse_args([])
    assert args.stage3_checkpoint is None
    assert args.no_stage3 is False
    assert args.stage3_buffer_s == 30.0
    args2 = ld.build_parser().parse_args(
        ["--stage3-checkpoint", "/tmp/a.pt", "--stage3-buffer-s", "15"])
    assert args2.stage3_checkpoint == "/tmp/a.pt"
    assert args2.stage3_buffer_s == 15.0


def test_resolve_stage3_dimatikan_flag(tmp_path):
    args = ld.build_parser().parse_args(["--no-stage3"])
    path, on, reason = ld.resolve_stage3(args, str(tmp_path))
    assert path is None and on is False


def test_resolve_stage3_checkpoint_tidak_ada(tmp_path):
    args = ld.build_parser().parse_args(
        ["--stage3-checkpoint", "/tmp/tidak-ada-stage3-xyz.pt"])
    path, on, reason = ld.resolve_stage3(args, str(tmp_path))
    assert path is None and on is False
    assert "tidak ditemukan" in reason


def test_resolve_stage3_ketemu_file(tmp_path):
    ck = tmp_path / "stage3_lstm_ae.pt"
    ck.write_bytes(b"palsu")
    args = ld.build_parser().parse_args(["--stage3-checkpoint", str(ck)])
    path, on, reason = ld.resolve_stage3(args, str(tmp_path))
    assert on is True and path == str(ck)


def test_majority_behavior():
    assert ld.majority_behavior([None, "RESTING", "RESTING", "ACTIVE"]) \
        == "RESTING"
    assert ld.majority_behavior([None, None]) is None
    assert ld.majority_behavior([]) is None


def test_track_state_add_record():
    st = ld.TrackState(7)
    st.add_record(5, [100, 100, 200, 250], "ACTIVE")
    st.add_record(10, [102, 100, 202, 250], None)
    assert len(st.records) == 2
    first = st.records[0]
    assert first["frame"] == 5 and first["track_id"] == 7
    assert first["x"] == 100.0 and first["w"] == 100.0
    assert first["behavior"] == "ACTIVE"
    assert st.records[1]["behavior"] is None
    assert st.health is None and st.buffer_start is None


def test_finalize_health_buffer_sehat():
    st = _records_still()
    summary = ld.finalize_health_buffer(
        st, _FakeScorer(0.1), _stage3_ns(), (1280, 720), 300, 30, 300)
    assert summary is not None
    assert summary["is_anomaly"] is False
    assert summary["cause"] is None
    assert summary["health"] == "sehat"
    assert summary["n_windows"] >= 1
    assert st.health == "sehat"
    assert st.health_score == pytest.approx(0.1)
    assert st.buffer_start == 300  # buffer maju satu span 30 detik


def test_finalize_health_buffer_anomali_lethargy():
    # Ayam diam + semua label RESTING, skor di atas ambang -> LETHARGY,
    # satu buffer anomali -> status "dicurigai" (bukan "sakit").
    st = _records_still()
    summary = ld.finalize_health_buffer(
        st, _FakeScorer(5.0), _stage3_ns(), (1280, 720), 300, 30, 300)
    assert summary is not None
    assert summary["is_anomaly"] is True
    assert summary["cause"] == "LETHARGY"
    assert summary["health"] == "dicurigai"
    assert st.health_cause == "LETHARGY"


def test_finalize_health_buffer_data_kurang():
    st = ld.TrackState(2)
    for i in range(10):  # cuma 10 observasi, di bawah min_records=30
        st.add_record(i * 5, [400, 300, 500, 400], "RESTING")
    st.buffer_start = 0
    out = ld.finalize_health_buffer(
        st, _FakeScorer(0.1), _stage3_ns(), (1280, 720), 300, 30, 300)
    assert out is None
    assert st.buffer_start == 300  # buffer diulang dari frame sekarang
    assert st.health is None


def test_densify_records_interpolasi_linear():
    recs = [
        {"frame": 0, "track_id": 1, "x": 100.0, "y": 100.0,
         "w": 50.0, "h": 50.0, "behavior": "RESTING"},
        {"frame": 5, "track_id": 1, "x": 150.0, "y": 100.0,
         "w": 50.0, "h": 50.0, "behavior": "ACTIVE"},
        {"frame": 10, "track_id": 1, "x": 150.0, "y": 150.0,
         "w": 50.0, "h": 50.0, "behavior": "ACTIVE"},
    ]
    dense = ld.densify_records(recs, 0, 11)
    frames = [r["frame"] for r in dense]
    assert frames == list(range(0, 11))  # rapat tiap frame
    mid = dense[2]  # frame 2: 40% jalan dari (100,100) ke (150,100)
    assert mid["x"] == pytest.approx(120.0) and mid["y"] == pytest.approx(100.0)
    assert mid["behavior"] == "RESTING"  # dibawa maju dari frame 0
    assert dense[7]["behavior"] == "ACTIVE"  # dibawa maju dari frame 5


def test_densify_records_gap_besar_tidak_diinterpolasi():
    recs = [
        {"frame": 0, "track_id": 1, "x": 100.0, "y": 100.0,
         "w": 50.0, "h": 50.0, "behavior": None},
        {"frame": 5, "track_id": 1, "x": 110.0, "y": 100.0,
         "w": 50.0, "h": 50.0, "behavior": None},
        {"frame": 100, "track_id": 1, "x": 500.0, "y": 500.0,
         "w": 50.0, "h": 50.0, "behavior": None},
    ]
    dense = ld.densify_records(recs, 0, 101, max_gap=30)
    frames = [r["frame"] for r in dense]
    assert frames == [0, 1, 2, 3, 4, 5, 100]  # gap 5->100 tidak diisi


def test_finalize_health_buffer_dengan_track_tetangga():
    # Dua track berdekatan: finalize track 1 dengan catatan gabungan —
    # window yang dinilai harus milik track 1 saja.
    st1 = _records_still(track_id=1)
    st2 = ld.TrackState(2)
    for i in range(60):
        st2.add_record(i * 5, [600, 300, 700, 400], "ACTIVE")
    all_records = list(st1.records) + list(st2.records)
    summary = ld.finalize_health_buffer(
        st1, _FakeScorer(0.1), _stage3_ns(), (1280, 720), 300, 30, 300,
        all_records)
    assert summary is not None
    assert summary["track_id"] == 1
    assert summary["health"] == "sehat"
    assert summary["n_windows"] >= 1


def test_draw_tracks_dengan_status_kesehatan():
    import cv2

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    st = ld.TrackState(5)
    st.label = "RESTING"
    st.confidence = 0.99
    st.health = "dicurigai"
    st.health_cause = "LETHARGY"
    out = ld.draw_tracks(
        frame, [{"track_id": 5, "bbox": [100, 100, 200, 250]}],
        {5: st}, ld.FALLBACK_COLORS)
    assert out.shape == frame.shape
    assert int(out.sum()) > 0
    assert cv2 is not None
