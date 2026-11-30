"""Provisional diagnosis rules for Stage 3 (from the Part 2 design doc).

This module turns an anomalous 30-second buffer of Stage 3 windows into
a suspected cause. It implements the decision tree in the Part 2 design
document (``chicken_0_3olt.pdf``), in the document's own order:

1. Overlap ratio high (birds piling on each other) -> HUDDLING.
   Suspected cause: heater off / draft curtain leak.
2. Resting proportion above 85% AND mean speed about 0 -> LETHARGY.
   Suspected cause: infectious disease / dehydration.
3. Agonistic proportion high AND speed variance spiking -> PECKING OUTBREAK.
   Suspected cause: light too bright / cannibalism.
4. Anomalous but none of the above -> PANIC / STAMPEDE.
   Suspected cause: loud noise / rat predator.

PROVISIONAL -- read this before trusting any threshold here:
* The document gives numbers only for rule 2 (resting > 85%, speed ~ 0).
  Every other threshold below is a provisional value chosen from the
  Stage 3 v2 feature distributions (22,910 windows from the fine-tune
  videos) and must be re-validated on real barn data.
* MEASURED FALSE ALARMS ON NORMAL DATA (measure_diagnosis_rates.py,
  1,218 normal 30 s track-buffers from the five fine-tune videos):
  HUDDLING fires on 18.6% of normal buffers (0% top-view/miring, but
  44.2% in the crowded kandang side-view); LETHARGY fires on 27.8%
  (40-61% in the Big Broiler videos, 8-9% in the kandang videos).
  In other words, the rules as specified in the document fire OFTEN on
  healthy birds. Do NOT use a single firing buffer to raise a "sakit"
  alert. The persistence rule in health_status (same cause 3 buffers
  in a row) does not fix this for resting birds, because a healthy
  resting bird stays resting. A real fix needs a longer observation
  window or a flock-relative baseline (resting share vs. the flock's
  current resting share) -- recorded as future work, not silently
  patched here.
* Rule 3 can never fire with the current Stage 2: VideoMAE only knows
  INGESTIVE / ACTIVE / RESTING, so the agonistic proportion is always
  0 (measured 0.0% on all 1,218 buffers). The branch is implemented
  for a future agonistic class and is documented as unreachable; it
  is never silently skipped.
* The document's "Seq Buffer (30 sec x 7 feature)" is a 30-second
  aggregation. The LSTM itself scores 32-frame windows (~3.2 s at
  10 fps); this module aggregates those windows over 30 s, so the
  diagnosis works on the same time scale as the document.
* Feature indices follow FEATURE_NAMES in feature_extractor.py:
  0 centroid_speed, 1 speed_variance_contribution,
  7 nearest_neighbor_distance, 8 local_track_density.

Health status (also provisional, from the project brief):
sehat = no anomaly; dicurigai = anomaly in one 30 s buffer;
sakit = the same cause in 3 or more consecutive buffers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

# --- Provisional thresholds (see module docstring) -----------------------
RESTING_PROP_THRESHOLD = 0.85       # from the Part 2 document
MEAN_SPEED_NEAR_ZERO = 0.002        # same value as the extractor's stillness threshold
OVERLAP_NN_DISTANCE_MAX = 0.04      # PROVISIONAL: mean nearest-neighbour distance
OVERLAP_DENSITY_MIN = 0.9           # PROVISIONAL: mean local track density
SPEED_VAR_SPIKE_MIN = 0.001         # PROVISIONAL: mean speed-variance contribution
AGONISTIC_PROP_THRESHOLD = 0.3      # PROVISIONAL: unreachable with 3-class Stage 2
BUFFER_SECONDS = 30
SICK_CONSECUTIVE_BUFFERS = 3

SPEED = 0
SPEED_VAR = 1
NN_DISTANCE = 7
DENSITY = 8

CAUSES = ("HUDDLING", "LETHARGY", "PECKING_OUTBREAK", "PANIC")

CAUSE_EXPLANATIONS = {
    "HUDDLING": "Ayam bergerombol (overlap tinggi). Dugaan: pemanas mati / tirai bocor.",
    "LETHARGY": "Ayam diam terlalu lama (resting > 85%, kecepatan ~ 0). Dugaan: penyakit infeksius / dehidrasi.",
    "PECKING_OUTBREAK": "Agresi / kanibalisme. Dugaan: cahaya terlalu terang.",
    "PANIC": "Panik / berlarian tanpa pola jelas. Dugaan: suara keras / predator tikus.",
}


def aggregate_buffer(
    window_features: Sequence[np.ndarray],
    behaviors: Sequence[Optional[str]],
) -> Dict[str, Any]:
    """Aggregate one 30 s buffer of Stage 3 windows into rule metrics.

    Args:
        window_features: one (32, 12) feature array per scored window.
        behaviors: majority Stage 2 label per window (INGESTIVE, ACTIVE,
            RESTING, or None when the track had no label).

    Returns:
        Dict with mean density, mean nearest-neighbour distance, mean
        speed, mean speed variance, resting proportion, agonistic
        proportion (always 0.0 with the current 3-class Stage 2) and
        the number of windows.
    """
    if not window_features:
        raise ValueError("aggregate_buffer needs at least one window")
    stacked = np.stack([np.asarray(w, dtype=np.float64) for w in window_features])
    labels = [b for b in behaviors if b is not None]
    resting_prop = (
        float(np.mean([b == "RESTING" for b in labels])) if labels else None
    )
    agonistic_prop = (
        float(np.mean([b == "AGONISTIC" for b in labels])) if labels else 0.0
    )
    return {
        "num_windows": int(stacked.shape[0]),
        "mean_density": float(stacked[:, :, DENSITY].mean()),
        "mean_nn_distance": float(stacked[:, :, NN_DISTANCE].mean()),
        "mean_speed": float(stacked[:, :, SPEED].mean()),
        "mean_speed_var": float(stacked[:, :, SPEED_VAR].mean()),
        "resting_prop": resting_prop,
        "agonistic_prop": agonistic_prop,
        "labels_seen": int(len(labels)),
    }


def diagnose_buffer(
    window_features: Sequence[np.ndarray],
    behaviors: Sequence[Optional[str]],
    is_anomaly: bool,
    track_id: Any = None,
) -> Dict[str, Any]:
    """Apply the Part 2 decision tree to one 30 s buffer of one track.

    Returns a dict with the suspected cause (None when not anomalous),
    the metrics the decision used, and a ``provisional`` flag that is
    always True: no threshold here has been validated on labeled sick
    birds, because no such labels exist in any dataset used.
    """
    metrics = aggregate_buffer(window_features, behaviors)
    result: Dict[str, Any] = {
        "track_id": track_id,
        "is_anomaly": bool(is_anomaly),
        "cause": None,
        "explanation": None,
        "metrics": metrics,
        "provisional": True,
        "notes": [],
    }
    if not is_anomaly:
        return result

    overlap_high = (
        metrics["mean_nn_distance"] < OVERLAP_NN_DISTANCE_MAX
        and metrics["mean_density"] > OVERLAP_DENSITY_MIN
    )
    if overlap_high:
        result["cause"] = "HUDDLING"
    elif (
        metrics["resting_prop"] is not None
        and metrics["resting_prop"] > RESTING_PROP_THRESHOLD
        and metrics["mean_speed"] < MEAN_SPEED_NEAR_ZERO
    ):
        result["cause"] = "LETHARGY"
    elif (
        metrics["agonistic_prop"] > AGONISTIC_PROP_THRESHOLD
        and metrics["mean_speed_var"] > SPEED_VAR_SPIKE_MIN
    ):
        result["cause"] = "PECKING_OUTBREAK"
    else:
        result["cause"] = "PANIC"

    result["explanation"] = CAUSE_EXPLANATIONS[result["cause"]]
    if metrics["labels_seen"] == 0:
        result["notes"].append("no Stage 2 labels in this buffer; rule 2 could not use resting proportion")
    if result["cause"] == "PANIC":
        result["notes"].append(
            "PANIC is the fallback cause: anomalous but no rule matched. "
            "With the current 3-class Stage 2 the agonistic branch cannot fire."
        )
    return result


def health_status(causes: Sequence[Optional[str]]) -> str:
    """Map consecutive 30 s buffer causes to sehat / dicurigai / sakit.

    ``causes`` is the cause (or None) of each consecutive buffer for one
    track, oldest first. PROVISIONAL, from the project brief: sakit is
    the same cause persisting across 3 or more consecutive buffers.
    """
    anomalous = [c for c in causes if c is not None]
    if not anomalous:
        return "sehat"
    # Same cause in 3+ consecutive buffers (not just anywhere in history).
    run = 1
    for prev, cur in zip(causes, causes[1:]):
        if cur is not None and cur == prev:
            run += 1
            if run >= SICK_CONSECUTIVE_BUFFERS:
                return "sakit"
        else:
            run = 1 if cur is not None else 0
    return "dicurigai"
