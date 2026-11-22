"""Measure how often the provisional diagnosis rules would fire on NORMAL data.

The diagnosis rules in diagnose.py were written from the Part 2 design
document, but no threshold in them was validated on labeled sick birds
(because no such labels exist). This script measures the honest
false-alarm side: for every (track, 30 s buffer) in the normal Stage 2
fine-tune videos, it checks which rule's conditions are met. A rule
that fires often on plain normal data cannot be trusted as an illness
signal on its own.

Buffers: non-overlapping 300-frame (30 s at 10 fps) spans per track,
counted only when at least half the frames in the span have an
observation of that track. Metrics per buffer:
* resting proportion: fraction of labeled frames whose Stage 2 label
  is RESTING (highest-confidence covering clip, same rule as
  prepare_sequences_v2.py);
* mean speed: mean per-frame centroid displacement, as a fraction of
  the frame diagonal (1280x720);
* mean nearest-neighbour distance and mean local density: per frame
  against the other tracks observed in the same frame;
* mean speed variance: variance of the per-frame speeds in the buffer.

Rules (diagnose.py, same order and thresholds):
* HUDDLING: mean nn distance < 0.04 and mean density > 0.9;
* LETHARGY: resting proportion > 0.85 and mean speed < 0.002;
* PECKING_OUTBREAK: agonistic proportion > 0.3 and mean speed variance
  > 0.001 (agonistic proportion is always 0 with the 3-class Stage 2);
* PANIC: fallback when anomalous but no rule matches -- not measurable
  here, because this script does not decide anomaly; it only reports
  how often each rule's conditions hold on normal data.

Usage:
    python backend/stage3_anomaly/measure_diagnosis_rates.py \
        --pair <tracks.json> <predictions.json> --name 091-topview \
        [--pair ...] --out data/stage3_v2/diagnosis_rates.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

FRAME_SIZE = (1280, 720)
BUFFER_FRAMES = 300
MIN_OBSERVED_FRAMES = 150

RESTING_PROP_THRESHOLD = 0.85
MEAN_SPEED_NEAR_ZERO = 0.002
OVERLAP_NN_DISTANCE_MAX = 0.04
OVERLAP_DENSITY_MIN = 0.9
SPEED_VAR_SPIKE_MIN = 0.001
AGONISTIC_PROP_THRESHOLD = 0.3

DIAG = math.hypot(*FRAME_SIZE)


def _label_lookup(preds: Dict[str, Any]) -> Dict[Any, List[Dict[str, Any]]]:
    by_track: Dict[Any, List[Dict[str, Any]]] = {}
    for clip in preds["clip_results"]:
        by_track.setdefault(clip["track_id"], []).append(clip)
    return by_track


def _label_for(clips: List[Dict[str, Any]], frame: int) -> Optional[str]:
    covering = [c for c in clips if c["start_frame"] <= frame <= c["end_frame"]]
    if not covering:
        return None
    best = max(
        covering,
        key=lambda c: (c["confidence"], -abs((c["start_frame"] + c["end_frame"]) / 2.0 - frame)),
    )
    return best["label"]


def measure_video(
    tracks_path: Path, preds_path: Path, name: str
) -> Dict[str, Any]:
    tracks = json.loads(tracks_path.read_text())
    preds = json.loads(preds_path.read_text())
    clips_by_track = _label_lookup(preds)

    # Per-track observations: frame -> (cx, cy). Per-frame centroids.
    obs: Dict[Any, Dict[int, Tuple[float, float]]] = {}
    per_frame: Dict[int, List[Tuple[Any, float, float]]] = {}
    for frame_entry in tracks["frames"]:
        f = int(frame_entry["frame"])
        for tr in frame_entry.get("tracks", []):
            x1, y1, x2, y2 = (float(v) for v in tr["bbox"])
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            obs.setdefault(tr["track_id"], {})[f] = (cx, cy)
            per_frame.setdefault(f, []).append((tr["track_id"], cx, cy))

    counts = {"buffers": 0, "HUDDLING": 0, "LETHARGY": 0, "PECKING_OUTBREAK": 0}
    for track_id, frames in obs.items():
        frame_list = sorted(frames)
        start = frame_list[0]
        end = frame_list[-1]
        buf_start = start
        while buf_start <= end:
            buf_end = buf_start + BUFFER_FRAMES
            in_buf = [f for f in frame_list if buf_start <= f < buf_end]
            if len(in_buf) >= MIN_OBSERVED_FRAMES:
                counts["buffers"] += 1
                # Resting proportion from clip labels.
                labels = [
                    _label_for(clips_by_track.get(track_id, []), f)
                    for f in range(buf_start, buf_end)
                ]
                labeled = [b for b in labels if b is not None]
                resting_prop = (
                    float(np.mean([b == "RESTING" for b in labeled])) if labeled else None
                )
                agonistic_prop = (
                    float(np.mean([b == "AGONISTIC" for b in labeled])) if labeled else 0.0
                )
                # Speed from consecutive observed frames (gap == 1 only).
                speeds: List[float] = []
                for a, b in zip(in_buf, in_buf[1:]):
                    if b - a == 1:
                        (x1, y1), (x2, y2) = frames[a], frames[b]
                        speeds.append(math.hypot(x2 - x1, y2 - y1) / DIAG)
                mean_speed = float(np.mean(speeds)) if speeds else None
                speed_var = float(np.var(speeds)) if len(speeds) > 1 else 0.0
                # Nearest-neighbour distance and density per observed frame.
                nn_list: List[float] = []
                dens_list: List[float] = []
                for f in in_buf:
                    others = np.array(
                        [[ox, oy] for (tid, ox, oy) in per_frame.get(f, []) if tid != track_id],
                        dtype=np.float64,
                    )
                    if others.shape[0] == 0:
                        nn_list.append(1.0)
                        dens_list.append(0.0)
                        continue
                    cx, cy = frames[f]
                    dists = np.hypot(others[:, 0] - cx, others[:, 1] - cy) / DIAG
                    nn_list.append(float(dists.min()))
                    dens_list.append(min(float(np.sum(dists <= 0.25)) / 10.0, 1.0))
                mean_nn = float(np.mean(nn_list))
                mean_dens = float(np.mean(dens_list))
                # Rules, in document order.
                if mean_nn < OVERLAP_NN_DISTANCE_MAX and mean_dens > OVERLAP_DENSITY_MIN:
                    counts["HUDDLING"] += 1
                elif (
                    resting_prop is not None
                    and resting_prop > RESTING_PROP_THRESHOLD
                    and mean_speed is not None
                    and mean_speed < MEAN_SPEED_NEAR_ZERO
                ):
                    counts["LETHARGY"] += 1
                elif agonistic_prop > AGONISTIC_PROP_THRESHOLD and speed_var > SPEED_VAR_SPIKE_MIN:
                    counts["PECKING_OUTBREAK"] += 1
            buf_start = buf_end

    n = max(counts["buffers"], 1)
    return {
        "name": name,
        "buffers": counts["buffers"],
        "HUDDLING": counts["HUDDLING"],
        "LETHARGY": counts["LETHARGY"],
        "PECKING_OUTBREAK": counts["PECKING_OUTBREAK"],
        "HUDDLING_rate": counts["HUDDLING"] / n,
        "LETHARGY_rate": counts["LETHARGY"] / n,
        "PECKING_OUTBREAK_rate": counts["PECKING_OUTBREAK"] / n,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure diagnosis rule firing rates on normal data.")
    parser.add_argument("--pair", nargs=2, action="append", required=True,
                        metavar=("TRACKS_JSON", "PREDS_JSON"))
    parser.add_argument("--name", action="append", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    names = args.name or []
    if names and len(names) != len(args.pair):
        raise ValueError("--name count must match --pair count")

    results = []
    for i, (tracks_path, preds_path) in enumerate(args.pair):
        name = names[i] if names else "video_%d" % (i + 1)
        entry = measure_video(Path(tracks_path), Path(preds_path), name)
        results.append(entry)
        print("%-16s buffers=%4d  HUDDLING %4d (%5.1f%%)  LETHARGY %4d (%5.1f%%)  PECKING %d"
              % (name, entry["buffers"], entry["HUDDLING"], 100 * entry["HUDDLING_rate"],
                 entry["LETHARGY"], 100 * entry["LETHARGY_rate"], entry["PECKING_OUTBREAK"]))

    total_buffers = sum(r["buffers"] for r in results)
    pooled = {
        "buffers": total_buffers,
        "HUDDLING_rate": sum(r["HUDDLING"] for r in results) / max(total_buffers, 1),
        "LETHARGY_rate": sum(r["LETHARGY"] for r in results) / max(total_buffers, 1),
        "PECKING_OUTBREAK_rate": sum(r["PECKING_OUTBREAK"] for r in results) / max(total_buffers, 1),
    }
    print("POOLED buffers=%d HUDDLING %.1f%% LETHARGY %.1f%% PECKING %.1f%%"
          % (total_buffers, 100 * pooled["HUDDLING_rate"],
             100 * pooled["LETHARGY_rate"], 100 * pooled["PECKING_OUTBREAK_rate"]))
    report = {"per_video": results, "pooled": pooled}
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
