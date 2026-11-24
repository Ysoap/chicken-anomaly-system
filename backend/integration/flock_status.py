"""Pemetaan skor anomaly Stage 3 + status kesehatan track ke status kawanan.

Dipakai bersama oleh dua jalur yang menulis ``/status/current``:

- ``backend.api.main.PipelineState`` (jalur pipeline/API), dan
- ``backend.integration.firebase_publisher`` (jalur demo live, step 2
  dari Desain Publisher Firebase) — modul itu mengimpor dari sini,
  supaya logika mapping hanya ada SATU kali.

Cara impor (dua layout yang dipakai repo ini)::

    from backend.integration.flock_status import map_flock_status
    # atau, kalau backend/integration sudah ada di sys.path:
    from flock_status import map_flock_status

Aturan mapping (Desain Publisher Firebase §3.1):

- CRITICAL kalau ada track "sakit", atau anomaly_score > threshold.
- WARNING kalau ada track "dicurigai", atau anomaly_score melebihi
  WARNING_SCORE_FRACTION x threshold.
- Selain itu NORMAL.

Satu ayam sakit harus menaikkan status kandang, karena itu status
kesehatan per track dipakai sebagai penentu utama dan skor mentah
sebagai penentu cadangan.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

# Fraksi ambang untuk WARNING (rekomendasi Desain Publisher Firebase
# §3.1 — angka 0.75 dari dokumen itu, bukan dari data). Dengan threshold
# v2 = 2.268, ambang WARNING-nya sekitar 1.70.
WARNING_SCORE_FRACTION = 0.75

STATUS_NORMAL = "NORMAL"
STATUS_WARNING = "WARNING"
STATUS_CRITICAL = "CRITICAL"


def map_flock_status(
    anomaly_score: float,
    threshold: Optional[float],
    health_counts: Optional[Dict[str, Any]] = None,
) -> str:
    """Petakan skor + status kesehatan track ke status kawanan.

    Args:
        anomaly_score: skor anomaly terburuk (reconstruction error
            Stage 3, skala asli — JANGAN di-rescale). 0.0 kalau belum
            ada window yang dinilai.
        threshold: ambang Stage 3 (v2 = 2.268). None kalau scorer belum
            dikonfigurasi — perbandingan skor lalu dilewati.
        health_counts: jumlah track per status kesehatan, kunci
            "sehat" / "dicurigai" / "sakit" (sesuai diagnose.py dan
            TrackState.health di live_demo.py). None berarti tidak ada
            track yang sudah dinilai Stage 3.
    """
    counts = health_counts or {}
    sick = int(counts.get("sakit", 0) or 0)
    suspected = int(counts.get("dicurigai", 0) or 0)
    score = float(anomaly_score or 0.0)

    if sick > 0:
        return STATUS_CRITICAL
    if threshold is not None and score > float(threshold):
        return STATUS_CRITICAL
    if suspected > 0:
        return STATUS_WARNING
    if threshold is not None and score > WARNING_SCORE_FRACTION * float(threshold):
        return STATUS_WARNING
    return STATUS_NORMAL


__all__ = [
    "WARNING_SCORE_FRACTION",
    "STATUS_NORMAL",
    "STATUS_WARNING",
    "STATUS_CRITICAL",
    "map_flock_status",
]
