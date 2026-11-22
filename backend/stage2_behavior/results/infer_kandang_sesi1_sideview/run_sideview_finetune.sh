#!/bin/bash
# Uji video kandang sesi 1 SIDE-VIEW (video asli user, TANPA ground truth)
# dengan model FINE-TUNE v2.
# Prosedur SAMA seperti uji 075 fine-tune (commit bcb3b9e), KECUALI:
# - TIDAK ADA perbandingan GT (tidak ada kunci jawaban untuk video kandang)
# - sebagai gantinya: distribusi prediksi per kelas + verifikasi visual
# Tracking Stage 1 SUDAH dikerjakan dulu (run_sideview_track.sh).
# Langkah: 1) inference, 2) buang FP statis bila ada (opsional, hanya bila
#          script remove_fp_sideview.py ada di folder ini),
#          3) render video berlabel, 4) ringkasan distribusi prediksi.
set -u
cd ~/workspace/pbl-ayam-obs-rtsp/chicken-anomaly-system
VENV=~/workspace/.venv-rtdetr/bin/python
VIDEO=~/workspace/pbl-ayam-obs-rtsp/kandang_test/kandang_sesi1_sideview_720p_10fps.mp4
TRACKS=backend/stage2_behavior/results/infer_kandang_sesi1_sideview/tracks_kandang_sideview.filtered.json
OUT=backend/stage2_behavior/results/infer_kandang_sesi1_sideview

echo "=== [1/4] Inference Stage 2 (model fine-tune) ==="
$VENV backend/stage2_behavior/infer_video_batched.py \
  --video "$VIDEO" --tracks "$TRACKS" \
  --checkpoint backend/stage2_behavior/models_finetune \
  --out-dir "$OUT" --stride 8 --margin 1.3 --resume \
  > "$OUT/infer_full.log" 2>&1 || { echo "INFERENCE FAILED rc=$?"; exit 1; }
echo "inference OK: $(python3 -c "import json;print(json.load(open('$OUT/track_predictions.json'))['n_clips'])" ) klip"

echo "=== [2/4] Buang FP statis bila ada ==="
if [ -f "$OUT/remove_fp_sideview.py" ]; then
  $VENV "$OUT/remove_fp_sideview.py" || { echo "REMOVE FP TRACKS FAILED"; exit 1; }
  $VENV "$OUT/filter_fp_sideview.py" || { echo "FILTER FP FAILED"; exit 1; }
else
  echo "tidak ada script remove_fp_sideview.py — lewati (tidak ada FP yang dibuang)"
  cp "$OUT/track_predictions.json" "$OUT/track_predictions_filtered.json"
  cp "$TRACKS" "$OUT/tracks_kandang_sideview.filtered_nofp.json"
fi

echo "=== [3/4] Render video berlabel ==="
$VENV backend/stage2_behavior/render_annotated_video.py \
  --video "$VIDEO" \
  --tracks "$OUT/tracks_kandang_sideview.filtered_nofp.json" \
  --predictions "$OUT/track_predictions_filtered.json" \
  --out "$OUT/kandang_sesi1_sideview_annotated_filtered.mp4" \
  > "$OUT/render_full.log" 2>&1 || { echo "RENDER FAILED rc=$?"; exit 1; }
echo "render OK"

echo "=== [4/4] Ringkasan distribusi prediksi (TANPA GT) ==="
python3 -c "
import json
d = json.load(open('$OUT/track_predictions_filtered.json'))
print('n_clips:', d['n_clips'])
print('label_distribution:', d['label_distribution'])
print('n_tracks:', len(d.get('track_summary', {})))
"
echo "ALL DONE"
