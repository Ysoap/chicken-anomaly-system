"""Test live_demo — helper murni (tanpa model, tanpa video asli).

Jalankan dari root repo:  python -m pytest tests/test_live_demo.py -v
"""

import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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
