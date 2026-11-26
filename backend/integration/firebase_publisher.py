"""Publisher Firebase untuk demo live PBL Ayam.

Modul ini menjembatani ``live_demo.py`` (demo live di laptop B) dengan
Firebase Realtime Database, supaya aplikasi Android menampilkan data
kawanan yang sebenarnya — bukan data demo simulasi.

Kontrak (Desain Publisher Firebase §2–§4):

- Payload per path mengikuti §2: ``/status/current`` datar (§2.1),
  ``/stream/info`` (§2.2), ``/stages/stage1|stage2|stage3`` (§2.3–§2.5),
  ``/daily_logs/{tanggal}/summary`` (§2.6),
  ``/daily_logs/{tanggal}/hourly_activity/{jam}`` (§2.7),
  ``/daily_logs/{tanggal}/incidents`` (§2.8), ``/anomalies/events`` (§2.9).
- Skor anomaly kawanan = MAKSIMUM ``health_score`` semua track yang sudah
  dinilai Stage 3, bukan rata-rata (§3.1). Threshold dipakai apa adanya
  (LSTM-AE v2 = 2.268, JANGAN di-rescale, §3.2).
- Tanggal daily log WAJIB WIB (Asia/Jakarta) eksplisit (§2.6): modul ini
  menghitung WIB sebagai UTC+7 tetap (tidak ada DST), jadi tidak butuh
  database zona waktu — ``FirebaseClient`` sendiri memakai UTC sebagai
  default, karena itu publisher selalu mengirim ``date_str`` sendiri.
- Cadence (§3.5): ``/status/current`` + ``/stages/*`` tiap 10 detik,
  ``/stream/info`` sekali saat start, summary/hourly tiap 60 detik,
  insiden hanya saat transisi kesehatan, alert FCM hanya saat transisi
  ke ``"sakit"`` dengan cooldown 5 menit per track.
- Kegagalan Firebase TIDAK PERNAH mematikan demo (§4.3): semua tulis
  dibungkus try/except dan mengembalikan False; kalau env kredensial
  tidak diset, ``FirebaseClient`` jalan mode no-op (hanya log).

Pemakaian dari ``live_demo.py`` (hook-nya Langkah 3, lihat Desain §4.2)::

    from firebase_publisher import FirebasePublisher  # sefolder
    publisher = FirebasePublisher()  # no-op kalau env tidak diset
    publisher.publish_stream_info(build_stream_info(...))
    # di blok status berkala:
    snapshot = publisher.build_flock_snapshot(
        states, label_counts, health_counts(states), scorer, elapsed)
    publisher.tick(now, snapshot, stages, wib_date_str())
    # di blok Stage 3, setelah finalize_health_buffer:
    publisher.note_health_transition(
        tid, publisher.prev_health(tid), summary["health"],
        summary["mean_score"], summary["cause"],
        wib_date_str(), wib_time_str())

``map_flock_status`` TIDAK ditulis ulang di sini — diimpor dari
``flock_status.py`` (ditulis sekali di sana oleh Step 1), supaya logika
mapping hanya ada satu kali.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------

# WIB = UTC+7 tetap, tanpa daylight saving — cukup offset tetap, tidak
# butuh database zona waktu (zoneinfo/tzdata) di laptop demo.
WIB = timezone(timedelta(hours=7))

# Topik FCM untuk alert anomali (sama dengan DEFAULT_ALERT_TOPIC di main.py).
ALERT_TOPIC = "anomalies"

# Label perilaku VideoMAE (sesuai label_counts di live_demo.py).
LABEL_INGESTIVE = "INGESTIVE"
LABEL_ACTIVE = "ACTIVE"
LABEL_RESTING = "RESTING"

# Nama stage persis seperti default di aplikasi (StageInfo.kt).
STAGE1_NAME = "Bird Detection & Tracking"
STAGE1_MODEL = "RT-DETRv2-S (PResNet-18)"
STAGE1_TRACKER = "ByteTrack"
STAGE2_NAME = "Micro-Temporal Behavior Classification"
STAGE2_MODEL = "VideoMAE-Small"
STAGE3_NAME = "Macro-Temporal Anomaly Detection"
STAGE3_MODEL = "LSTM Autoencoder (Unsupervised)"

# Panjang klip VideoMAE (CLIP_LEN di live_demo.py) dan panjang buffer
# diagnosis Stage 3 default (detik).
CLIP_LEN = 16
STAGE3_BUFFER_DEFAULT_S = 30.0

# URL default demo live (ZeroTier laptop B — BUKAN 127.0.0.1, karena HP
# harus bisa menjangkaunya). Hook boleh meng-override lewat parameter.
DEFAULT_RTSP_URL = "rtsp://10.85.88.87:8554/live/live"
DEFAULT_HLS_URL = "http://10.85.88.87:8888/live/live/index.m3u8"
DEFAULT_CAMERA_ID = "cam_01"
DEFAULT_CAMERA_NAME = "Kandang Ayam (Live Demo)"

# Pemetaan penyebab diagnosis (diagnose.py) ke kalimat yang dibaca
# manusia untuk field primary_cue insiden (§2.8). Hanya LETHARGY yang
# contohnya ada di dokumen rancangan; sisanya kalimat provisional
# mengikuti gaya data demo aplikasi. Kalau cause tidak ada di sini,
# nama cause dikirim apa adanya.
CAUSE_LABELS = {
    "LETHARGY": "Prolonged Stillness (Lethargy)",
    "HUDDLING": "Abnormal Flock Crowding (Huddling)",
    "PECKING_OUTBREAK": "Excessive Pecking (Pecking Outbreak)",
    "PANIC": "Panic / Sudden Movement (Panic)",
}


# ---------------------------------------------------------------------------
# Impor mapping status (ditulis sekali di flock_status.py, Step 1)
# ---------------------------------------------------------------------------
try:
    from backend.integration.flock_status import map_flock_status
except ImportError:  # dijalankan dari dalam backend/integration
    try:
        from flock_status import map_flock_status
    except ImportError:  # darurat: jangan matikan demo karena impor
        logger.warning(
            "flock_status tidak ketemu — pakai mapping darurat "
            "(hanya dari skor, tanpa status kesehatan track)."
        )

        def map_flock_status(anomaly_score, threshold, health_counts=None):
            """Fallback darurat kalau flock_status.py belum dicopy.

            JANGAN dipakai untuk demo beneran — copy flock_status.py
            ke folder yang sama dengan modul ini (lihat laporan Step 2).
            """
            score = float(anomaly_score or 0.0)
            if threshold is not None and score > float(threshold):
                return "CRITICAL"
            if threshold is not None and score > 0.75 * float(threshold):
                return "WARNING"
            return "NORMAL"


# ---------------------------------------------------------------------------
# Impor FirebaseClient (dengan fallback no-op supaya demo tidak crash)
# ---------------------------------------------------------------------------
try:
    from backend.api.firebase_client import FirebaseClient
except ImportError:
    try:
        from api.firebase_client import FirebaseClient  # noqa: F401
    except ImportError:
        try:
            from firebase_client import FirebaseClient  # noqa: F401
        except ImportError:
            FirebaseClient = None  # type: ignore[assignment]


class _NoOpClient:
    """Pengganti FirebaseClient kalau modulnya tidak ketemu sama sekali.

    Semua method mengembalikan False dan hanya log — demo tetap jalan.
    Dipakai hanya sebagai jaring pengaman; kondisi normalnya FirebaseClient
    asli yang terpakai (mode no-op-nya sendiri sudah menangani env kosong).
    """

    enabled = False

    def __getattr__(self, name):
        def _noop(*args, **kwargs):
            logger.warning(
                "FirebaseClient tidak tersedia — panggilan %s dilewati "
                "(pastikan backend/api/firebase_client.py ada).", name)
            return False

        return _noop


# ---------------------------------------------------------------------------
# Helper waktu WIB
# ---------------------------------------------------------------------------
def _now_wib() -> datetime:
    """Waktu sekarang dalam WIB."""
    return datetime.now(WIB)


def wib_date_str(moment: Optional[datetime] = None) -> str:
    """Tanggal WIB format YYYY-MM-DD (untuk {tanggal} daily log)."""
    return (moment or _now_wib()).strftime("%Y-%m-%d")


def wib_time_str(moment: Optional[datetime] = None) -> str:
    """Jam WIB format HH:MM:SS (untuk time_str / peak_time)."""
    return (moment or _now_wib()).strftime("%H:%M:%S")


# ---------------------------------------------------------------------------
# Builder payload (§2) — fungsi modul supaya hook di live_demo.py bisa
# memakainya langsung tanpa membuat publisher dulu.
# ---------------------------------------------------------------------------
def build_flock_snapshot(states, label_counts, health_counts, scorer,
                         elapsed_s, active_tracks=None):
    """Bangun dict /status/current sesuai §2.1 dari state demo.

    Args:
        states: dict track_id -> TrackState (live_demo.py:617).
        label_counts: Counter label kumulatif (live_demo.py:618).
        health_counts: hasil health_counts(states) (live_demo.py:359),
            Counter {"sehat"/"dicurigai"/"sakit": n}.
        scorer: Stage3Scorer atau None (Stage 3 nonaktif).
        elapsed_s: detik demo berjalan (kontrak §4.1; saat ini tidak
            dipakai di snapshot, tapi diteruskan hook apa adanya).
        active_tracks: len(cur_ids) dari loop demo. Kalau None, dipakai
            jumlah track non-statis sebagai perkiraan — hook sebaiknya
            selalu mengirim len(cur_ids) supaya sesuai §3.4.
    """
    states = states or {}
    label_counts = label_counts or {}

    # flock_count = track non-statis (§3.4); static disaring karena
    # kemungkinan besar drinker/feeder/benda mati.
    flock_count = sum(
        1 for st in states.values() if not getattr(st, "static", False))
    if active_tracks is None:
        active_tracks = flock_count

    # Skor terburuk (MAKSIMUM), bukan rata-rata (§3.1): satu ayam sakit
    # harus menaikkan status kandang.
    scored = [float(st.health_score) for st in states.values()
              if getattr(st, "health_score", None) is not None]
    anomaly_score = max(scored) if scored else 0.0

    # Threshold apa adanya dari scorer (2.268). Kalau Stage 3 nonaktif,
    # field ini dihilangkan — JANGAN kirim 0.0 atau angka tebakan.
    threshold = None
    if scorer is not None:
        threshold = float(getattr(scorer, "threshold", 0.0) or 0.0)

    status = map_flock_status(
        anomaly_score, threshold, dict(health_counts or {}))

    total_labels = sum(int(v) for v in label_counts.values())

    def _pct(label):
        if total_labels <= 0:
            return 0.0
        return round(
            float(label_counts.get(label, 0)) / total_labels * 100.0, 1)

    snapshot = {
        "flock_count": int(flock_count),
        "active_tracks": int(active_tracks),
        "behavior_distribution": {
            "ingestive_pct": _pct(LABEL_INGESTIVE),
            "active_pct": _pct(LABEL_ACTIVE),
            "resting_pct": _pct(LABEL_RESTING),
        },
        "anomaly_score": round(float(anomaly_score), 4),
        "status": status,
        "updated_at": int(time.time()),
    }
    if threshold is not None:
        snapshot["anomaly_threshold"] = round(float(threshold), 4)
    return snapshot


def build_stage1_status(fps=None, active_tracks=0, status="HEALTHY",
                        latency_ms=None):
    """Bangun dict /stages/stage1 sesuai §2.3.

    latency_ms sengaja opsional: live_demo.py tidak mengukur latensi
    deteksi — kalau None, field ini TIDAK dikirim (jangan kirim 0.0
    yang menyesatkan).
    """
    payload = {
        "name": STAGE1_NAME,
        "model": STAGE1_MODEL,
        "tracker": STAGE1_TRACKER,
        "active_tracks": int(active_tracks),
        "status": status,
        "updated_at": int(time.time()),
    }
    if fps is not None:
        payload["fps"] = round(float(fps), 2)
    if latency_ms is not None:
        payload["latency_ms"] = round(float(latency_ms), 1)
    return payload


def build_stage2_status(n_clips, elapsed_s, last_classified_at=None,
                        now=None):
    """Bangun dict /stages/stage2 sesuai §2.4.

    Args:
        n_clips: jumlah klip terklasifikasi (live_demo.py:619).
        elapsed_s: detik demo berjalan.
        last_classified_at: waktu monotonic klip terakhir diklasifikasi
            (max TrackState.last_classified); None kalau belum ada.
        now: waktu monotonic sekarang; dipakai untuk menilai apakah
            klip terakhir masih dalam 30 detik.
    """
    throughput = (float(n_clips) / float(elapsed_s)
                  if elapsed_s and elapsed_s > 0 else 0.0)
    if n_clips <= 0:
        status = "IDLE"
    elif (last_classified_at is not None and now is not None
          and (now - last_classified_at) > 30.0):
        status = "IDLE"  # klip terakhir sudah lebih dari 30 detik lalu
    else:
        status = "HEALTHY"
    return {
        "name": STAGE2_NAME,
        "model": STAGE2_MODEL,
        "window_size": CLIP_LEN,
        "throughput_clips_per_sec": round(float(throughput), 4),
        "last_classified_count": int(n_clips),
        "status": status,
        "updated_at": int(time.time()),
    }


def build_stage3_status(scorer, health_scores=None, buffer_s=None):
    """Bangun dict /stages/stage3 sesuai §2.5.

    Args:
        scorer: Stage3Scorer atau None (Stage 3 nonaktif).
        health_scores: daftar health_score track yang sudah dinilai
            (untuk rata-rata reconstruction_loss).
        buffer_s: panjang buffer diagnosis (detik); default
            --stage3-buffer-s (30.0).
    """
    payload = {
        "name": STAGE3_NAME,
        "model": STAGE3_MODEL,
        "cadence_sec": float(
            buffer_s if buffer_s is not None else STAGE3_BUFFER_DEFAULT_S),
        "threshold_percentile": 99,
        "updated_at": int(time.time()),
    }
    if scorer is None:
        # §2.5: tulis status IDLE sekali di awal, lalu lewati update
        # berkala untuk stage3 (publish_stages menerima stage3=None).
        payload["status"] = "IDLE"
        return payload
    scores = [float(s) for s in (health_scores or []) if s is not None]
    payload["threshold"] = round(float(scorer.threshold), 4)
    payload["reconstruction_loss"] = (
        round(sum(scores) / len(scores), 4) if scores else 0.0)
    payload["status"] = "HEALTHY" if scores else "IDLE"
    return payload


def build_stream_info(rtsp_url=DEFAULT_RTSP_URL, hls_url=DEFAULT_HLS_URL,
                      is_online=True, camera_id=DEFAULT_CAMERA_ID,
                      camera_name=DEFAULT_CAMERA_NAME):
    """Bangun dict /stream/info sesuai §2.2.

    URL default adalah alamat ZeroTier laptop B — hook JANGAN mengirim
    127.0.0.1, karena HP tidak bisa menjangkau alamat itu.
    snapshot_url kosong dulu (tidak ada pipeline snapshot, §8).
    """
    return {
        "is_online": bool(is_online),
        "camera_id": camera_id,
        "camera_name": camera_name,
        "rtsp_url": rtsp_url,
        "hls_url": hls_url,
        "snapshot_url": "",
        "updated_at": int(time.time()),
    }


def build_processed_stream_info(source_url):
    """Bangun dict /stream/info untuk video HASIL OLAHAN (§2.2).

    Dipakai hook live_demo.py hanya kalau --publish-stream aktif DAN
    proses ffmpeg benar jalan (stream_ok). URL diturunkan dari host
    URL sumber RTSP yang dipakai demo — mis. sumber
    rtsp://10.85.88.87:8554/live/live -> olahan
    rtsp://10.85.88.87:8554/live/processed dan
    http://10.85.88.87:8888/live/processed/index.m3u8 — supaya HP
    menjangkau stream olahan di host yang sama dengan stream mentah.

    Kalau host sumber adalah loopback (127.0.0.1 / localhost), JANGAN
    turunkan host itu — HP tidak bisa menjangkaunya. Pakai default
    ZeroTier (DEFAULT_RTSP_URL / DEFAULT_HLS_URL, key diganti
    "processed") seperti build_stream_info() tanpa argumen. Kalau
    source_url bukan URL RTSP sama sekali, fallback yang sama dipakai.
    Port HLS selalu 8888 (default MediaMTX); port RTSP diambil dari
    sumber (default 8554).
    """
    from urllib.parse import urlparse

    host = None
    rtsp_port = 8554
    try:
        parsed = urlparse(source_url or "")
        if parsed.scheme in ("rtsp", "rtsps") and parsed.hostname:
            host = parsed.hostname
            rtsp_port = parsed.port or 8554
    except Exception:
        host = None
    if (host is None or host in ("localhost", "::1")
            or host.startswith("127.")):
        # Loopback / tidak diketahui -> default ZeroTier, key processed.
        rtsp_url = DEFAULT_RTSP_URL.rsplit("/", 1)[0] + "/processed"
        hls_url = DEFAULT_HLS_URL.replace("/live/index.m3u8",
                                          "/processed/index.m3u8")
    else:
        rtsp_url = f"rtsp://{host}:{rtsp_port}/live/processed"
        hls_url = f"http://{host}:8888/live/processed/index.m3u8"
    return build_stream_info(rtsp_url=rtsp_url, hls_url=hls_url)


# ---------------------------------------------------------------------------
# Publisher
# ---------------------------------------------------------------------------
class FirebasePublisher:
    """Membungkus FirebaseClient untuk demo live.

    Semua method tidak pernah raise: FirebaseClient sudah no-op dan
    mengembalikan False kalau env tidak diset; publisher menambah
    try/except sendiri supaya kegagalan jaringan tidak pernah
    mematikan loop demo.
    """

    def __init__(self, firebase_client=None,
                 publish_interval_s=10.0,
                 daily_interval_s=60.0,
                 alert_cooldown_s=300.0):
        if firebase_client is not None:
            self.client = firebase_client
        elif FirebaseClient is not None:
            # No-op sendiri kalau env tidak diset (perilaku FirebaseClient).
            self.client = FirebaseClient()
        else:
            logger.warning(
                "FirebaseClient tidak bisa diimpor — publisher jalan "
                "mode no-op permanen.")
            self.client = _NoOpClient()
        self.publish_interval_s = float(publish_interval_s)
        self.daily_interval_s = float(daily_interval_s)
        self.alert_cooldown_s = float(alert_cooldown_s)
        # Waktu monotonic terakhir publish (None = belum pernah).
        self.last_publish = None
        self.last_daily = None
        self._started_monotonic = time.monotonic()
        # Agregat harian (untuk publish_daily, §2.6).
        self._daily = {
            "total_anomalies": 0,
            "peak_score": 0.0,
            "peak_time": None,
            "flock_total": 0,
            "n_snapshots": 0,
        }
        # Agregat per jam: (date_str_wib, jam) -> dict.
        self._hourly = {}
        # Kesehatan terakhir per track (untuk deteksi transisi).
        self._prev_health = {}
        # Epoch detik alert FCM terakhir per track (cooldown).
        self._last_alert = {}
        # Snapshot terakhir yang dipublish (untuk behavior_breakdown).
        self._last_snapshot = None

    # ------------------------------------------------------------------
    # Helper internal
    # ------------------------------------------------------------------
    def _call(self, func, *args, **kwargs):
        """Panggil satu method FirebaseClient tanpa pernah raise."""
        try:
            return bool(func(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 — demo tidak boleh mati
            logger.warning("Firebase publisher: %s gagal: %s",
                           getattr(func, "__name__", func), exc)
            return False

    def prev_health(self, track_id):
        """Kesehatan terakhir track yang dicatat publisher (atau None)."""
        return self._prev_health.get(track_id)

    def _hourly_bucket(self, date_str_wib, hour):
        """Ambil (atau buat) agregat satu jam WIB."""
        key = (date_str_wib, int(hour))
        bucket = self._hourly.get(key)
        if bucket is None:
            bucket = {
                "anomaly_count": 0,
                "score_total": 0.0,
                "n_scores": 0,
                "active_pct_total": 0.0,
                "n_active": 0,
            }
            self._hourly[key] = bucket
        return bucket

    def _note_snapshot_aggregates(self, snapshot):
        """Perbarui agregat harian/jam dari satu snapshot status.

        Dipanggil dari publish_status apa pun hasil tulisnya — agregat
        menggambarkan apa yang terjadi di demo, bukan apa yang berhasil
        terkirim; publish_daily akan mencoba menulisnya lagi.
        """
        now_wib = _now_wib()
        date_str = now_wib.strftime("%Y-%m-%d")
        score = float(snapshot.get("anomaly_score", 0.0) or 0.0)
        if score > self._daily["peak_score"]:
            self._daily["peak_score"] = score
            self._daily["peak_time"] = now_wib.strftime("%H:%M:%S")
        flock = int(snapshot.get("flock_count", 0) or 0)
        self._daily["flock_total"] += flock
        self._daily["n_snapshots"] += 1
        bucket = self._hourly_bucket(date_str, now_wib.hour)
        bucket["score_total"] += score
        bucket["n_scores"] += 1
        active = int(snapshot.get("active_tracks", 0) or 0)
        if flock > 0:
            # active_tracks (len cur_ids, termasuk track statis) bisa
            # melebihi flock_count (non-statis) — batasi di 100%.
            bucket["active_pct_total"] += min(
                100.0, 100.0 * active / flock)
            bucket["n_active"] += 1

    # ------------------------------------------------------------------
    # §4.1 — method utama
    # ------------------------------------------------------------------
    def build_flock_snapshot(self, states, label_counts,
                             health_counts, scorer, elapsed_s,
                             active_tracks=None):
        """Bangun dict /status/current sesuai §2.1 dari state demo.

        Method ini hanya membungkus fungsi modul dengan nama yang sama
        supaya hook bisa memanggil ``publisher.build_flock_snapshot``.
        """
        return build_flock_snapshot(
            states, label_counts, health_counts, scorer, elapsed_s,
            active_tracks=active_tracks)

    def publish_status(self, snapshot):
        """update_current_status(snapshot). Kembalikan True/False."""
        if not snapshot:
            return False
        self._last_snapshot = dict(snapshot)
        self._note_snapshot_aggregates(snapshot)
        return self._call(self.client.update_current_status, snapshot)

    def publish_stages(self, stage1, stage2, stage3):
        """update_stage_status('stage1'/'stage2'/'stage3', ...).

        stage3 boleh None kalau Stage 3 nonaktif — update berkala untuk
        stage3 lalu dilewati (§2.5). Kembalikan True hanya kalau semua
        tulis yang dicoba berhasil (False kalau tidak ada yang ditulis).
        """
        results = []
        for key, payload in (("stage1", stage1),
                             ("stage2", stage2),
                             ("stage3", stage3)):
            if payload is None:
                continue
            results.append(
                self._call(self.client.update_stage_status, key, payload))
        return bool(results) and all(results)

    def publish_stream_info(self, info):
        """update_stream_info(info). Dipanggil sekali saat start."""
        if not info:
            return False
        return self._call(self.client.update_stream_info, info)

    def note_health_transition(self, track_id, old_health, new_health,
                               score, cause, date_str_wib, time_str_wib,
                               threshold=None, duration_sec=30):
        """Catat transisi kesehatan satu track (dipanggil dari blok
        Stage 3, §4.2 butir 3 — satu-satunya tempat insiden dicatat).

        Hanya menulis kalau new_health 'dicurigai'/'sakit' DAN berbeda
        dari kesehatan sebelumnya (old_health / catatan internal).
        Kalau new_health 'sakit' dan cooldown per track sudah lewat,
        kirim alert FCM ke topik 'anomalies'. Kembalikan True kalau
        ada yang ditulis (insiden dan/atau alert).

        Args:
            track_id: ID track (int).
            old_health: kesehatan sebelumnya menurut hook
                (biasanya publisher.prev_health(track_id)).
            new_health: kesehatan dari summary buffer
                ("sehat"/"dicurigai"/"sakit").
            score: mean reconstruction error buffer itu (mean_score).
            cause: penyebab diagnosis (HUDDLING/LETHARGY/...).
            date_str_wib: tanggal WIB "YYYY-MM-DD" untuk daily log.
            time_str_wib: jam WIB "HH:MM:SS" untuk time_str/peak_time.
            threshold: ambang scorer (dari summary); dipakai untuk
                event mentah /anomalies/events, boleh None.
            duration_sec: panjang satu buffer diagnosis (default 30).
        """
        if new_health not in ("dicurigai", "sakit"):
            # Bukan transisi insiden — tapi catat supaya transisi
            # berikutnya terdeteksi (mis. sehat -> sakit).
            if new_health in ("sehat",):
                self._prev_health[track_id] = new_health
            return False
        prev = self._prev_health.get(track_id)
        if new_health == prev or new_health == old_health:
            # Sudah dicatat pada buffer sebelumnya — jangan duplikat.
            self._prev_health[track_id] = new_health
            return False
        self._prev_health[track_id] = new_health

        severity = "CRITICAL" if new_health == "sakit" else "WARNING"
        cue = CAUSE_LABELS.get(cause, cause or "")
        incident = {
            "incident_id": "",
            "timestamp": int(time.time() * 1000),  # epoch milidetik (§2.8)
            "time_str": time_str_wib,
            "track_id": int(track_id),
            "severity": severity,
            "anomaly_score": round(float(score), 4),
            "duration_sec": int(duration_sec),
            "primary_cue": cue,
            "snapshot_url": "",
        }
        wrote = self._call(
            self.client.log_daily_incident, incident, date_str_wib)

        # Riwayat mentah untuk debugging (§2.9) — aplikasi TIDAK membaca
        # path ini; insiden yang tampil harus lewat log_daily_incident.
        event = {
            "score": round(float(score), 4),
            "is_anomaly": bool(new_health == "sakit"),
            "track_id": int(track_id),
            "health": new_health,
            "cause": cause,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if threshold is not None:
            event["threshold"] = round(float(threshold), 4)
            event["is_anomaly"] = bool(
                new_health == "sakit" or float(score) > float(threshold))
        self._call(self.client.push_anomaly_event, event)

        # Agregat harian/jam untuk publish_daily.
        self._daily["total_anomalies"] += 1
        if float(score) > self._daily["peak_score"]:
            self._daily["peak_score"] = float(score)
            self._daily["peak_time"] = time_str_wib
        try:
            hour = int(str(time_str_wib).split(":")[0])
        except (ValueError, IndexError, AttributeError):
            hour = _now_wib().hour
        self._hourly_bucket(date_str_wib, hour)["anomaly_count"] += 1

        # Alert FCM hanya saat transisi ke "sakit" + cooldown lewat.
        if new_health == "sakit":
            now_s = time.time()
            last = self._last_alert.get(track_id, 0.0)
            if now_s - last >= self.alert_cooldown_s:
                title = "Anomali ayam terdeteksi"
                body = ("Track %s sakit (skor %.2f%s). Periksa kandang."
                        % (track_id, float(score),
                           (" — " + cue) if cue else ""))
                sent = self._call(
                    self.client.send_alert, title, body,
                    topic=ALERT_TOPIC)
                if sent:
                    self._last_alert[track_id] = now_s
        return wrote

    def publish_daily(self, date_str_wib):
        """update_daily_summary + update_hourly_activity dari agregat
        internal. Dipanggil tiap daily_interval_s (§3.5).

        behavior_breakdown adalah ESTIMASI (pangsa distribusi x jam demo
        berjalan), bukan jam perilaku yang diukur — jangan jadikan klaim
        di presentasi (§2.6).
        """
        now_wib = _now_wib()
        demo_hours = max(
            0.0, (time.monotonic() - self._started_monotonic) / 3600.0)
        dist = {}
        if self._last_snapshot:
            dist = self._last_snapshot.get("behavior_distribution", {}) or {}
        daily = self._daily
        avg_flock = (round(daily["flock_total"] / daily["n_snapshots"])
                     if daily["n_snapshots"] > 0 else 0)
        summary = {
            "date": date_str_wib,
            "total_anomalies": int(daily["total_anomalies"]),
            "peak_anomaly_score": round(float(daily["peak_score"]), 4),
            "peak_time": daily["peak_time"] or "",
            "avg_flock_count": int(avg_flock),
            "behavior_breakdown": {
                "ingestive_hours": round(
                    float(dist.get("ingestive_pct", 0.0)) / 100.0
                    * demo_hours, 2),
                "active_hours": round(
                    float(dist.get("active_pct", 0.0)) / 100.0
                    * demo_hours, 2),
                "resting_hours": round(
                    float(dist.get("resting_pct", 0.0)) / 100.0
                    * demo_hours, 2),
            },
            "updated_at": int(time.time()),
        }
        wrote_any = self._call(
            self.client.update_daily_summary, summary, date_str_wib)
        # Tulis bucket jam untuk tanggal ini (update = gabung, jadi
        # menulis ulang bucket yang sama dengan nilai kumulatif aman).
        for (bucket_date, hour), bucket in sorted(self._hourly.items()):
            if bucket_date != date_str_wib:
                continue
            activity = {
                "hour": int(hour),
                "anomaly_count": int(bucket["anomaly_count"]),
                "avg_score": (round(bucket["score_total"]
                                    / bucket["n_scores"], 4)
                              if bucket["n_scores"] > 0 else 0.0),
                "active_pct": (min(100.0, round(bucket["active_pct_total"]
                                     / bucket["n_active"], 1))
                               if bucket["n_active"] > 0 else 0.0),
            }
            wrote = self._call(
                self.client.update_hourly_activity,
                str(hour), activity, date_str_wib)
            wrote_any = wrote_any or wrote
        return wrote_any

    def tick(self, now, snapshot, stages, date_str_wib):
        """Gerbang cadence: publish status+stages hanya kalau
        now - last_publish >= publish_interval_s; publish daily hanya
        kalau now - last_daily >= daily_interval_s.

        Args:
            now: waktu monotonic (time.monotonic()) dari loop demo.
            snapshot: dict /status/current (dari build_flock_snapshot).
            stages: dict {"stage1": {...}, "stage2": {...},
                "stage3": {...} atau None} — boleh None (lewati stages).
            date_str_wib: tanggal WIB "YYYY-MM-DD" untuk daily log.
        """
        if self.last_publish is None or (
                now - self.last_publish) >= self.publish_interval_s:
            self.publish_status(snapshot)
            if stages:
                self.publish_stages(
                    stages.get("stage1"), stages.get("stage2"),
                    stages.get("stage3"))
            self.last_publish = now
        if self.last_daily is None or (
                now - self.last_daily) >= self.daily_interval_s:
            self.publish_daily(date_str_wib)
            self.last_daily = now


__all__ = [
    "ALERT_TOPIC",
    "CAUSE_LABELS",
    "CLIP_LEN",
    "FirebasePublisher",
    "build_flock_snapshot",
    "build_stage1_status",
    "build_stage2_status",
    "build_stage3_status",
    "build_stream_info",
    "build_processed_stream_info",
    "map_flock_status",
    "wib_date_str",
    "wib_time_str",
]
