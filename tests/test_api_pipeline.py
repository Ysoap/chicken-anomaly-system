"""Tests for the API service and the integration pipeline pieces.

Covered here:
- BufferManager windowing (backend/integration/buffer_manager.py)
- FirebaseClient no-op mode (backend/api/firebase_client.py)
- FastAPI endpoints (backend/api/main.py) via TestClient

Nothing here needs PyTorch, a camera, or Firebase credentials. The
FastAPI tests are skipped automatically when fastapi or httpx is not
installed.
"""

from __future__ import annotations

import os
import sys

import pytest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (
    _REPO_ROOT,
    os.path.join(_REPO_ROOT, "backend", "integration"),
    os.path.join(_REPO_ROOT, "backend", "api"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from buffer_manager import BufferManager  # noqa: E402
from firebase_client import FirebaseClient  # noqa: E402
from backend.integration.flock_status import map_flock_status  # noqa: E402


def make_records(track_id, frames, behavior=None):
    """Synthetic tracking records in the Stage 3 extractor shape."""
    records = []
    for frame in frames:
        record = {
            "frame": frame,
            "track_id": track_id,
            "x": 100.0 + frame,
            "y": 120.0,
            "w": 46.0,
            "h": 40.0,
        }
        if behavior is not None:
            record["behavior"] = behavior
        records.append(record)
    return records


# ----------------------------------------------------------------------
# BufferManager
# ----------------------------------------------------------------------
def test_buffer_emits_complete_windows_with_stride():
    buffer = BufferManager(window=8, stride=4)
    buffer.add_frame_records(make_records("t1", range(24)))
    windows = buffer.pop_ready_windows()
    # Window starts at 0, 4, 8, 12, 16; the start at 16 covers 16..23.
    assert len(windows) == 5
    for window_records in windows:
        assert len(window_records) == 8
        assert {r["track_id"] for r in window_records} == {"t1"}
        frames = [r["frame"] for r in window_records]
        assert frames == sorted(frames)
    assert [w[0]["frame"] for w in windows] == [0, 4, 8, 12, 16]
    # Frames 20..23 stay buffered: they are the start of the next
    # window, which still needs frames 24..27 to complete.
    counts = buffer.pending_counts()
    assert counts["records_buffered"] == 4
    assert counts["per_track"] == {"t1": 4}


def test_buffer_waits_for_a_full_window():
    buffer = BufferManager(window=8, stride=8)
    buffer.add_frame_records(make_records("t1", range(6)))
    assert buffer.pop_ready_windows() == []
    counts = buffer.pending_counts()
    assert counts["tracks"] == 1
    assert counts["records_buffered"] == 6
    assert counts["per_track"] == {"t1": 6}


def test_buffer_closes_window_across_a_small_gap():
    buffer = BufferManager(window=8, stride=8)
    # Frames 0..6 observed, frame 7 missing (detection gap), then a much
    # later frame proves the window is over. 7 of 8 slots is above the
    # default 0.8 coverage, so the window is emitted with 7 records.
    buffer.add_frame_records(make_records("t1", list(range(7)) + [20]))
    windows = buffer.pop_ready_windows()
    assert len(windows) == 1
    assert [r["frame"] for r in windows[0]] == list(range(7))


def test_buffer_groups_records_by_track():
    buffer = BufferManager(window=4, stride=4)
    buffer.add_frame_records(make_records("hen-a", range(4)))
    buffer.add_frame_records(make_records("hen-b", range(4)))
    windows = buffer.pop_ready_windows()
    assert len(windows) == 2
    by_track = {w[0]["track_id"]: w for w in windows}
    assert set(by_track) == {"hen-a", "hen-b"}
    assert all(len(w) == 4 for w in windows)


def test_buffer_cap_drops_oldest_records():
    buffer = BufferManager(window=32, stride=16, max_records=10)
    buffer.add_frame_records(make_records("t1", range(25)))
    counts = buffer.pending_counts()
    assert counts["records_buffered"] <= 10
    assert counts["dropped_records"] >= 15


# ----------------------------------------------------------------------
# FirebaseClient no-op mode
# ----------------------------------------------------------------------
def test_firebase_client_noop_without_credentials(monkeypatch):
    monkeypatch.delenv("FIREBASE_CREDENTIALS", raising=False)
    monkeypatch.delenv("FIREBASE_DATABASE_URL", raising=False)
    client = FirebaseClient()
    assert client.enabled is False
    assert client.push_anomaly_event({"score": 1.5}) is False
    assert client.update_current_status({"current": None}) is False
    assert client.send_alert("title", "body", topic="anomalies") is False
    status = client.status
    assert status["enabled"] is False


# ----------------------------------------------------------------------
# FastAPI endpoints
# ----------------------------------------------------------------------
@pytest.fixture()
def api_client(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    monkeypatch.delenv("STAGE3_CHECKPOINT", raising=False)
    monkeypatch.delenv("FIREBASE_CREDENTIALS", raising=False)
    from fastapi.testclient import TestClient

    from backend.api.main import PipelineState, create_app

    state = PipelineState(firebase_client=FirebaseClient())
    return TestClient(create_app(state))


def test_health(api_client):
    response = api_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_status_before_any_scoring(api_client):
    response = api_client.get("/api/v1/status")
    assert response.status_code == 200
    body = response.json()
    assert body["stage3_checkpoint_loaded"] is False
    assert body["firebase"]["enabled"] is False
    assert body["windows_scored"] == 0
    assert body["anomalies_detected"] == 0


def test_current_before_any_scoring(api_client):
    response = api_client.get("/api/v1/anomaly/current")
    assert response.status_code == 404
    assert response.json()["current"] is None


def test_history_before_any_scoring(api_client):
    response = api_client.get("/api/v1/anomaly/history")
    assert response.status_code == 200
    assert response.json() == {"count": 0, "results": []}


def test_score_without_checkpoint_is_a_clear_503(api_client):
    response = api_client.post(
        "/api/v1/pipeline/score",
        json={"records": make_records("t1", range(40))},
    )
    assert response.status_code == 503
    body = response.json()
    assert body["stage3_checkpoint_loaded"] is False
    assert "STAGE3_CHECKPOINT" in body["detail"]


# ----------------------------------------------------------------------
# map_flock_status (Desain Publisher Firebase §3.1, dipakai bersama
# jalur API dan jalur demo live) — threshold v2 = 2.268, ambang
# WARNING = 0.75 x threshold = 1.701.
# ----------------------------------------------------------------------
def test_map_flock_status_normal_low_score():
    assert map_flock_status(1.0, 2.268, {}) == "NORMAL"
    assert map_flock_status(0.0, 2.268, None) == "NORMAL"


def test_map_flock_status_warning_by_score():
    # 1.84 > 0.75 * 2.268 (= 1.701) tapi < 2.268 -> WARNING.
    assert map_flock_status(1.84, 2.268, {}) == "WARNING"
    assert map_flock_status(1.9, 2.268, {}) == "WARNING"


def test_map_flock_status_critical_by_score():
    assert map_flock_status(2.5, 2.268, {}) == "CRITICAL"
    # Skor TEPAT sama dengan threshold bukan CRITICAL (aturan: >, bukan
    # >=) — tapi tetap WARNING karena melewati 0.75 x threshold.
    assert map_flock_status(2.268, 2.268, {}) == "WARNING"


def test_map_flock_status_by_track_health():
    assert map_flock_status(0.5, 2.268, {"dicurigai": 1}) == "WARNING"
    assert map_flock_status(0.5, 2.268, {"sakit": 1}) == "CRITICAL"
    assert map_flock_status(0.5, 2.268, {"sehat": 30}) == "NORMAL"


def test_map_flock_status_without_threshold():
    # Tanpa scorer, skor saja tidak bisa menaikkan status.
    assert map_flock_status(5.0, None, {}) == "NORMAL"
    assert map_flock_status(5.0, None, {"sakit": 1}) == "CRITICAL"


# ----------------------------------------------------------------------
# _status_payload datar §2.1 + set_flock_snapshot
# ----------------------------------------------------------------------
def _flat_state():
    from types import SimpleNamespace

    from backend.api.main import PipelineState

    scorer = SimpleNamespace(threshold=2.268)
    return PipelineState(scorer=scorer, firebase_client=FirebaseClient())


def test_status_payload_flat_shape_normal():
    state = _flat_state()
    state.set_flock_snapshot(
        32, 28, {"ingestive_pct": 37.1, "active_pct": 18.8, "resting_pct": 44.1}
    )
    entry = state.record_result(
        {
            "score": 1.0,
            "threshold": 2.268,
            "is_anomaly": False,
            "track_id": "t1",
            "start_frame": 0,
            "end_frame": 31,
        }
    )
    payload = state._status_payload(entry)
    assert set(payload) == {
        "flock_count",
        "active_tracks",
        "behavior_distribution",
        "anomaly_score",
        "anomaly_threshold",
        "status",
        "updated_at",
    }
    assert payload["flock_count"] == 32
    assert payload["active_tracks"] == 28
    assert payload["behavior_distribution"] == {
        "ingestive_pct": 37.1,
        "active_pct": 18.8,
        "resting_pct": 44.1,
    }
    assert payload["anomaly_score"] == 1.0
    assert payload["anomaly_threshold"] == 2.268
    assert payload["status"] == "NORMAL"
    # updated_at wajib epoch detik (int), bukan string ISO.
    assert isinstance(payload["updated_at"], int)
    assert payload["updated_at"] > 1_700_000_000


def test_status_payload_warning_and_critical_by_score():
    state = _flat_state()
    warning = state.record_result(
        {"score": 1.9, "threshold": 2.268, "is_anomaly": False, "track_id": "t1"}
    )
    assert state._status_payload(warning)["status"] == "WARNING"
    critical = state.record_result(
        {"score": 2.5, "threshold": 2.268, "is_anomaly": True, "track_id": "t2"}
    )
    assert state._status_payload(critical)["status"] == "CRITICAL"


def test_status_payload_critical_from_sick_track_history():
    # Window terakhir (t1, sehat, skor rendah) tidak menghapus fakta
    # track t2 baru saja anomal: status tetap CRITICAL.
    state = _flat_state()
    state.record_result(
        {"score": 2.5, "threshold": 2.268, "is_anomaly": True, "track_id": "t2"}
    )
    calm = state.record_result(
        {"score": 0.4, "threshold": 2.268, "is_anomaly": False, "track_id": "t1"}
    )
    assert state._status_payload(calm)["status"] == "CRITICAL"


def test_status_payload_before_any_scoring():
    state = _flat_state()
    payload = state._status_payload(None)
    assert payload["flock_count"] == 0
    assert payload["active_tracks"] == 0
    assert payload["anomaly_score"] == 0.0
    assert payload["anomaly_threshold"] == 2.268
    assert payload["status"] == "NORMAL"
    assert isinstance(payload["updated_at"], int)


def test_record_result_noop_firebase_never_raises():
    # Tanpa kredensial Firebase, record_result tetap jalan (mode no-op)
    # dan mengembalikan entry yang sudah dicatat.
    state = _flat_state()
    assert state.firebase.enabled is False
    entry = state.record_result(
        {"score": 3.0, "threshold": 2.268, "is_anomaly": True, "track_id": "t9"}
    )
    assert entry["track_id"] == "t9"
    assert state.current()["track_id"] == "t9"


# ----------------------------------------------------------------------
# Pipeline.process_frame / feed_records -> set_flock_snapshot
# ----------------------------------------------------------------------
def test_process_frame_updates_flock_snapshot():
    from backend.api.main import PipelineState
    from pipeline import Pipeline

    state = PipelineState(firebase_client=FirebaseClient())

    def detector(frame, idx):
        return make_records("hen-a", [idx], behavior="eating") + make_records(
            "hen-b", [idx], behavior="standing"
        )

    pipe = Pipeline(state=state, firebase_client=FirebaseClient(), detector=detector)
    pipe.process_frame(object(), 0)
    snap = state._flock_snapshot
    assert snap["flock_count"] == 2
    assert snap["active_tracks"] == 2
    assert snap["behavior_distribution"]["ingestive_pct"] == 50.0
    assert snap["behavior_distribution"]["active_pct"] == 0.0
    assert snap["behavior_distribution"]["resting_pct"] == 50.0


def test_feed_records_updates_snapshot_and_ignores_unknown_labels():
    from backend.api.main import PipelineState
    from pipeline import Pipeline

    state = PipelineState(firebase_client=FirebaseClient())
    pipe = Pipeline(state=state, firebase_client=FirebaseClient())
    pipe.feed_records(
        make_records("hen-a", [0], behavior="walking")
        + make_records("hen-b", [0], behavior="tidak-dikenal")
    )
    snap = state._flock_snapshot
    assert snap["flock_count"] == 2  # dua track terlihat
    # Hanya "walking" yang dikenal (ACTIVE); label asing diabaikan.
    assert snap["behavior_distribution"]["active_pct"] == 100.0
    assert snap["behavior_distribution"]["ingestive_pct"] == 0.0
