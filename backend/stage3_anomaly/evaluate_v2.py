"""Evaluate a trained Stage 3 v2 checkpoint honestly.

Reproduces the v1 evaluation protocol (TRAINING_NOTES.md) on the v2
checkpoint, plus the checks v1 could not do with only 15 validation
windows:

* validation reconstruction-error distribution (mean/median/p95/p99/max)
  and the checkpoint threshold (p99 of validation errors, set by
  train.py), reported next to the design-doc threshold mu+3*sigma;
* an honest false positive rate: the validation set is split in half
  (seed 123); the p99 threshold is recomputed on half A and the FPR is
  measured on half B, so the threshold and the FPR do not come from the
  same windows;
* per-video error breakdown (sequences_all.npy is the concatenation of
  the per-video blocks in prep_meta.json order, so it can be sliced
  back into videos);
* the perturbation suite from v1, applied to raw validation sequences
  before scoring: frozen motion, sudden teleport, speed spike. These
  are synthetic perturbations, NOT recall on real anomalies -- the data
  contains no labeled sick birds, so no recall number is reported.

Perturbation definitions (feature indices follow FEATURE_NAMES):
* frozen: centroid_speed (0) forced to 0 and stillness (9) forced to 1
  at every timestep;
* teleport: at timestep 16, speed set to 0.35 (a jump of 0.35 frame
  diagonals in one frame), direction_change (3) set to 1.0, and
  displacement (2) raised by 0.35 for all later timesteps;
* speed spike: timesteps 10..14 set to speed 0.15 with
  direction_change 1.0 (frantic, erratic motion; normal speed p99 is
  about 0.013).

Usage:
    python backend/stage3_anomaly/evaluate_v2.py \
        --checkpoint data/stage3_v2/checkpoint/stage3_lstm_ae.pt \
        --sequences-dir data/stage3_v2/sequences \
        --out data/stage3_v2/eval_v2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import Stage3Scorer  # noqa: E402

SPEED = 0
DISPLACEMENT = 2
DIRECTION_CHANGE = 3
STILLNESS = 9


def _stats(errors: np.ndarray) -> dict:
    return {
        "n": int(errors.shape[0]),
        "mean": float(errors.mean()),
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(errors.max()),
        "mu_plus_3sigma": float(errors.mean() + 3.0 * errors.std()),
    }


def _perturb_frozen(seq: np.ndarray) -> np.ndarray:
    out = seq.copy()
    out[:, :, SPEED] = 0.0
    out[:, :, STILLNESS] = 1.0
    return out


def _perturb_teleport(seq: np.ndarray) -> np.ndarray:
    out = seq.copy()
    t = 16
    out[:, t, SPEED] = 0.35
    out[:, t, DIRECTION_CHANGE] = 1.0
    out[:, t:, DISPLACEMENT] += 0.35
    return out


def _perturb_speed_spike(seq: np.ndarray) -> np.ndarray:
    out = seq.copy()
    out[:, 10:15, SPEED] = 0.15
    out[:, 10:15, DIRECTION_CHANGE] = 1.0
    return out


PERTURBATIONS = (
    ("frozen", _perturb_frozen),
    ("teleport", _perturb_teleport),
    ("speed_spike", _perturb_speed_spike),
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Stage 3 v2 checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sequences-dir", required=True,
                        help="directory with sequences_all.npy, val_sequences.npy, prep_meta.json")
    parser.add_argument("--perturb-n", type=int, default=500,
                        help="validation sequences used per perturbation")
    parser.add_argument("--out", default=None, help="write the JSON report here")
    args = parser.parse_args()

    seq_dir = Path(args.sequences_dir)
    scorer = Stage3Scorer(args.checkpoint, device="cpu")
    threshold = scorer.threshold

    val = np.load(seq_dir / "val_sequences.npy").astype(np.float32)
    val_scores = np.array(
        [r["score"] for r in scorer.score_sequences(val)], dtype=np.float64
    )
    report: dict = {
        "checkpoint": str(args.checkpoint),
        "threshold_checkpoint_p99": threshold,
        "val": _stats(val_scores),
        "val_frac_above_threshold": float(np.mean(val_scores > threshold)),
    }
    print("validation: n=%d mean=%.4f median=%.4f p95=%.4f p99=%.4f max=%.4f"
          % (val_scores.shape[0], report["val"]["mean"], report["val"]["median"],
             report["val"]["p95"], report["val"]["p99"], report["val"]["max"]))
    print("checkpoint threshold (p99): %.6f ; mu+3sigma: %.6f ; frac val above threshold: %.4f"
          % (threshold, report["val"]["mu_plus_3sigma"], report["val_frac_above_threshold"]))

    # Honest FPR: threshold from half A, measured on half B (seed 123).
    rng = np.random.default_rng(123)
    order = rng.permutation(val_scores.shape[0])
    half = val_scores.shape[0] // 2
    half_a, half_b = val_scores[order[:half]], val_scores[order[half:]]
    thresh_a = float(np.percentile(half_a, 99))
    fpr_b = float(np.mean(half_b > thresh_a))
    report["split_half_fpr"] = {
        "seed": 123, "n_half": int(half),
        "threshold_half_a_p99": thresh_a,
        "fpr_half_b": fpr_b,
    }
    print("split-half FPR: threshold(A, p99)=%.6f, FPR(B)=%.4f (target < 0.05)"
          % (thresh_a, fpr_b))

    # Per-video breakdown: sequences_all is the concatenation of the
    # per-video blocks in prep_meta.json order.
    prep_meta = json.loads((seq_dir / "prep_meta.json").read_text())
    all_seq = np.load(seq_dir / "sequences_all.npy").astype(np.float32)
    per_video = []
    start = 0
    for video in prep_meta["videos"]:
        n = int(video["num_sequences"])
        block = all_seq[start:start + n]
        start += n
        scores = np.array(
            [r["score"] for r in scorer.score_sequences(block)], dtype=np.float64
        )
        entry = {
            "name": video["name"],
            "n": n,
            "mean": float(scores.mean()),
            "median": float(np.median(scores)),
            "p95": float(np.percentile(scores, 95)),
            "frac_above_threshold": float(np.mean(scores > threshold)),
        }
        per_video.append(entry)
        print("video %-16s n=%5d mean=%.4f median=%.4f p95=%.4f frac>thr=%.4f"
              % (entry["name"], n, entry["mean"], entry["median"],
                 entry["p95"], entry["frac_above_threshold"]))
    report["per_video"] = per_video

    # Perturbation suite on a seeded subset of validation sequences.
    n_pert = min(args.perturb_n, val.shape[0])
    base = val[:n_pert]
    base_scores = np.array(
        [r["score"] for r in scorer.score_sequences(base)], dtype=np.float64
    )
    pert_report = {"n": int(n_pert), "base": _stats(base_scores), "cases": {}}
    print("perturbations (n=%d, base mean=%.4f):" % (n_pert, base_scores.mean()))
    pooled_flagged = 0
    pooled_total = 0
    for name, fn in PERTURBATIONS:
        scores = np.array(
            [r["score"] for r in scorer.score_sequences(fn(base))], dtype=np.float64
        )
        flagged = int(np.sum(scores > threshold))
        pert_report["cases"][name] = {
            "flagged": flagged,
            "total": int(n_pert),
            "rate": float(flagged / n_pert),
            **_stats(scores),
        }
        pooled_flagged += flagged
        pooled_total += n_pert
        print("  %-12s flagged %4d/%d (%.1f%%) mean=%.4f median=%.4f max=%.4f"
              % (name, flagged, n_pert, 100.0 * flagged / n_pert,
                 scores.mean(), np.median(scores), scores.max()))
    pert_report["pooled_detection_rate"] = pooled_flagged / max(pooled_total, 1)
    print("  pooled perturbed detection rate: %.3f (%d/%d)"
          % (pert_report["pooled_detection_rate"], pooled_flagged, pooled_total))
    report["perturbations"] = pert_report

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
