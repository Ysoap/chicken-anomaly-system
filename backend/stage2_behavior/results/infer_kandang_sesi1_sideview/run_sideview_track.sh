#!/bin/bash
# Tracking Stage 1 video kandang sesi 1 SIDE-VIEW (video asli user, Blitar).
# Video pipeline-ready: kandang_sesi1_sideview_720p_10fps.mp4 — 3.893 frame
# @10 fps, 1280x720. Threshold 0.6, track_buffer 30, filter track statis
# default AKTIF (ambang gerak pusat bbox 10 px) — sama seperti 091/080/075.
# Checkpoint tiap 600 frame ke tracks_kandang_sideview.json (+ .tracker.pkl);
# kalau file sudah ada, lanjutkan dari situ (--resume-from).
# Log di-append ke track_full.log (bukan overwrite) supaya riwayat restart
# tidak hilang.
set -u
cd ~/workspace/pbl-ayam-obs-rtsp/chicken-anomaly-system
VENV=~/workspace/.venv-rtdetr/bin/python
VIDEO=~/workspace/pbl-ayam-obs-rtsp/kandang_test/kandang_sesi1_sideview_720p_10fps.mp4
OUT=backend/stage2_behavior/results/infer_kandang_sesi1_sideview
TRACKS="$OUT/tracks_kandang_sideview.json"
echo "=== TRACK kandang-sideview mulai $(date '+%F %T %Z') ===" >> "$OUT/track_full.log"
EXTRA=""
if [ -f "$TRACKS" ]; then
  echo "resume dari $TRACKS" >> "$OUT/track_full.log"
  EXTRA="--resume-from $TRACKS"
fi
$VENV backend/stage1_detection/track_video.py \
  --video "$VIDEO" --out "$TRACKS" --thresh 0.6 $EXTRA \
  >> "$OUT/track_full.log" 2>&1
RC=$?
echo "=== TRACK kandang-sideview selesai rc=$RC $(date '+%F %T %Z') ===" >> "$OUT/track_full.log"
exit $RC
