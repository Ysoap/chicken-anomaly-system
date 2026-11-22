"""Prepare Stage 3 v2 training sequences from the fine-tune video outputs.

Generalises ``prepare_sequences.py`` (which was hard-coded to the fCam16
sample, frame size 1400x900) to any set of Stage 1 + Stage 2 output files.

Inputs (read-only, from the main clone -- never copied or modified here):
for each video, a pair of files:

* a tracks file: ``{fps, frames: [{frame, tracks: [{track_id, bbox
  [x1, y1, x2, y2], score}]}]}`` -- the FILTERED merged tracks that the
  Stage 2 inference ran on (``*.filtered.json`` / ``*.filtered_nofp.json``);
* a predictions file: ``track_predictions[_filtered].json`` with
  ``clip_results`` (``track_id, start_frame, end_frame, label,
  confidence``) -- the FILTERED predictions where they exist, so no
  manually removed false positive (silo, drinker) leaks back in.

Video sets used for v2 (all Stage 2 fine-tune v2 outputs, 10 fps,
1280x720 pipeline-ready videos):

* 091 top-view   (6,119 clips, 17 tracks)
* 080 miring     (6,936 clips, 51 tracks)
* 075 miring     (6,851 clips, 60 tracks)
* kandang sesi 1 top-view  (5,939 clips, 110 tracks)
* kandang sesi 1 side-view (17,254 clips, 519 tracks)

Behavior label mapping (same as the v1 run): clips are 16 frames long
with stride 8, so they overlap. For every (track, frame) pair the label
comes from the covering clip with the highest confidence; ties are
broken by the clip whose center is closest to the frame. Frames covered
by no clip get ``behavior = None``; the extractor forward-fills labels
inside a continuous track segment.

Outputs (written to --out):
    sequences_all.npy, train_sequences.npy, val_sequences.npy,
    prep_meta.json

The train/validation split repeats exactly what train.py does with its
defaults (numpy default_rng(42) permutation, val fraction 0.15).

Usage:
    python backend/stage3_anomaly/prepare_sequences_v2.py \
        --pair <tracks.json> <predictions.json> [--pair ...] \
        --frame-width 1280 --frame-height 720 \
        --window 32 --stride 16 --out data/stage3_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from feature_extractor import extract_sequences  # noqa: E402

WINDOW = 32
STRIDE = 16
FRAME_SIZE = (1280, 720)
SEED = 42
VAL_FRAC = 0.15


def build_label_lookup(preds: Dict[str, Any]) -> Dict[Any, List[Dict[str, Any]]]:
    """Group Stage 2 clips by track id."""
    by_track: Dict[Any, List[Dict[str, Any]]] = {}
    for clip in preds["clip_results"]:
        by_track.setdefault(clip["track_id"], []).append(clip)
    return by_track


def label_for(clips: List[Dict[str, Any]], frame: int) -> Optional[str]:
    """Highest-confidence clip covering ``frame``; nearest center breaks ties."""
    covering = [c for c in clips if c["start_frame"] <= frame <= c["end_frame"]]
    if not covering:
        return None
    best = max(
        covering,
        key=lambda c: (c["confidence"], -abs((c["start_frame"] + c["end_frame"]) / 2.0 - frame)),
    )
    return best["label"]


def build_records(
    tracks_payload: Dict[str, Any],
    clips_by_track: Dict[Any, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Convert xyxy track frames into extractor records with behavior labels."""
    records: List[Dict[str, Any]] = []
    labeled = 0
    for frame_entry in tracks_payload["frames"]:
        frame_idx = int(frame_entry["frame"])
        for track in frame_entry.get("tracks", []):
            x1, y1, x2, y2 = (float(v) for v in track["bbox"])
            behavior = label_for(clips_by_track.get(track["track_id"], []), frame_idx)
            if behavior is not None:
                labeled += 1
            records.append(
                {
                    "frame": frame_idx,
                    "track_id": track["track_id"],
                    "x": x1,
                    "y": y1,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "behavior": behavior,
                }
            )
    print("  records: %d built, %d with a behavior label" % (len(records), labeled))
    return records


def clip_frame_coverage(
    tracks_payload: Dict[str, Any],
    preds: Dict[str, Any],
) -> Tuple[float, float]:
    """Check the Stage 2 clips really sit on the tracks used here.

    For each clip, the fraction of its frames in which its track has an
    observation in the tracks file. Returns (mean coverage, fraction of
    clips with coverage > 0.9). The v1 run used the same >0.9 check to
    prove the clips were computed on the merged track set.
    """
    observed: Dict[Any, set] = {}
    for frame_entry in tracks_payload["frames"]:
        frame_idx = int(frame_entry["frame"])
        for track in frame_entry.get("tracks", []):
            observed.setdefault(track["track_id"], set()).add(frame_idx)
    coverages: List[float] = []
    for clip in preds["clip_results"]:
        frames = set(range(clip["start_frame"], clip["end_frame"] + 1))
        seen = observed.get(clip["track_id"], set())
        coverages.append(len(frames & seen) / max(len(frames), 1))
    if not coverages:
        return 0.0, 0.0
    mean_cov = float(np.mean(coverages))
    frac90 = float(np.mean([c > 0.9 for c in coverages]))
    return mean_cov, frac90


def split_like_train_py(sequences: np.ndarray, seed: int, val_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    """Reproduce the train.py default split (seed 42, val fraction 0.15)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(sequences.shape[0])
    num_val = max(1, int(round(sequences.shape[0] * val_frac)))
    num_val = min(num_val, sequences.shape[0] - 1)
    val = sequences[order[:num_val]]
    train = sequences[order[num_val:]]
    return train, val


def process_pair(
    tracks_path: Path,
    preds_path: Path,
    name: str,
    window: int,
    stride: int,
    frame_size: Tuple[int, int],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Build sequences for one video; returns (sequences, per-video meta)."""
    print("== %s" % name)
    print("  tracks: %s" % tracks_path)
    print("  preds:  %s" % preds_path)
    tracks = json.loads(tracks_path.read_text())
    preds = json.loads(preds_path.read_text())
    track_ids = {t["track_id"] for f in tracks["frames"] for t in f.get("tracks", [])}
    frame_indices = [f["frame"] for f in tracks["frames"]]
    print(
        "  tracks: %d frames (%d to %d), %d distinct tracks, fps %s"
        % (len(tracks["frames"]), min(frame_indices), max(frame_indices),
           len(track_ids), tracks.get("fps"))
    )
    print(
        "  preds: %d clips over %d tracks, labels %s"
        % (len(preds["clip_results"]),
           len({c["track_id"] for c in preds["clip_results"]}),
           preds.get("label_distribution"))
    )
    mean_cov, frac90 = clip_frame_coverage(tracks, preds)
    print("  clip coverage: mean %.3f, frac >0.9: %.3f" % (mean_cov, frac90))
    if frac90 < 0.9:
        print("  WARNING: %.1f%% of clips do not sit on these tracks -- pairing may be wrong"
              % (100 * (1 - frac90)))

    clips_by_track = build_label_lookup(preds)
    records = build_records(tracks, clips_by_track)
    sequences, meta = extract_sequences(
        records, window=window, stride=stride, frame_size=frame_size
    )
    print(
        "  sequences: shape %s, behavior_available=%s"
        % (sequences.shape, meta["behavior_available"])
    )
    per_video = {
        "name": name,
        "tracks_file": str(tracks_path),
        "preds_file": str(preds_path),
        "fps": tracks.get("fps"),
        "num_frames": len(tracks["frames"]),
        "frame_index_range": [int(min(frame_indices)), int(max(frame_indices))],
        "num_tracks": len(track_ids),
        "num_clips": len(preds["clip_results"]),
        "label_distribution": preds.get("label_distribution"),
        "clip_coverage_mean": mean_cov,
        "clip_coverage_frac_gt_0.9": frac90,
        "num_records": len(records),
        "num_sequences": int(sequences.shape[0]),
        "tracks_contributing_windows": len({w["track_id"] for w in meta["windows"]}),
        "behavior_available": bool(meta["behavior_available"]),
    }
    return sequences, per_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Stage 3 v2 sequences from Stage 2 outputs.")
    parser.add_argument("--pair", nargs=2, action="append", required=True,
                        metavar=("TRACKS_JSON", "PREDS_JSON"),
                        help="one tracks file + one predictions file; repeat per video")
    parser.add_argument("--name", action="append", default=None,
                        help="video name per --pair, in order (default: pair index)")
    parser.add_argument("--frame-width", type=int, default=FRAME_SIZE[0])
    parser.add_argument("--frame-height", type=int, default=FRAME_SIZE[1])
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--val-frac", type=float, default=VAL_FRAC)
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args()

    names = args.name or []
    if names and len(names) != len(args.pair):
        raise ValueError("--name count (%d) must match --pair count (%d)" % (len(names), len(args.pair)))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_size = (args.frame_width, args.frame_height)

    blocks: List[np.ndarray] = []
    per_video: List[Dict[str, Any]] = []
    for i, (tracks_path, preds_path) in enumerate(args.pair):
        name = names[i] if names else "video_%d" % (i + 1)
        sequences, meta = process_pair(
            Path(tracks_path), Path(preds_path), name,
            window=args.window, stride=args.stride, frame_size=frame_size,
        )
        if sequences.shape[0]:
            blocks.append(sequences)
        per_video.append(meta)

    if not blocks:
        raise ValueError("no sequences extracted from any pair")
    all_sequences = np.concatenate(blocks, axis=0).astype(np.float32)
    print("TOTAL sequences: %s" % (all_sequences.shape,))

    train, val = split_like_train_py(all_sequences, args.seed, args.val_frac)
    np.save(out_dir / "sequences_all.npy", all_sequences)
    np.save(out_dir / "train_sequences.npy", train)
    np.save(out_dir / "val_sequences.npy", val)
    print("split: %d train, %d validation" % (len(train), len(val)))

    prep_meta = {
        "window": args.window,
        "stride": args.stride,
        "frame_size": list(frame_size),
        "seed": args.seed,
        "val_frac": args.val_frac,
        "num_sequences": int(all_sequences.shape[0]),
        "sequence_shape": list(all_sequences.shape),
        "num_train": int(len(train)),
        "num_val": int(len(val)),
        "feature_names": list(__import__("feature_extractor").FEATURE_NAMES),
        "videos": per_video,
    }
    (out_dir / "prep_meta.json").write_text(json.dumps(prep_meta, indent=2))
    print("wrote sequences_all.npy, train_sequences.npy, val_sequences.npy, prep_meta.json to %s" % out_dir)


if __name__ == "__main__":
    main()
