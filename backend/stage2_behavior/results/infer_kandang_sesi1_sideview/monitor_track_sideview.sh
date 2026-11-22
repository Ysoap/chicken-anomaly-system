#!/bin/bash
# Monitor tracking kandang sesi 1 side-view: tunggu
# tracks_kandang_sideview.filtered.json (maks ~5 jam).
# Kalau proses track_video mati sebelum selesai, jalankan ulang
# run_sideview_track.sh (resume dari checkpoint tiap 600 frame).
# Kalau proses hidup tapi baris progres "frame N" tidak berubah 2 cek
# beruntun (~20 mnt), anggap macet: kill lalu jalankan ulang.
# JANGAN me-relaunch kalau file .filtered.json sudah ada.
OUT=~/workspace/pbl-ayam-obs-rtsp/chicken-anomaly-system/backend/stage2_behavior/results/infer_kandang_sesi1_sideview
LOG="$OUT/monitor_track_sideview.log"
PREV=""
STALL=0
for i in $(seq 1 30); do
  if [ -f "$OUT/tracks_kandang_sideview.filtered.json" ]; then
    echo "DONE: tracks_kandang_sideview.filtered.json ada (cek $i, $(date '+%F %T %Z'))" | tee -a "$LOG"
    exit 0
  fi
  CUR=$(grep -o 'frame [0-9]* ([0-9]* diproses)' "$OUT/track_full.log" 2>/dev/null | tail -1)
  PY=$(ps aux | grep -c '[t]rack_video.py' || true)
  echo "cek $i $(date '+%F %T %Z') track_py=$PY progres='$CUR'" | tee -a "$LOG"
  if [ "$PY" = "0" ]; then
    echo "RESTART: proses tracking mati, filtered belum ada ($(date '+%F %T %Z'))" | tee -a "$LOG"
    nohup bash "$OUT/run_sideview_track.sh" >> "$OUT/run_sideview_track.log" 2>&1 &
    PREV=""; STALL=0
    sleep 120
    continue
  fi
  if [ -n "$CUR" ] && [ "$CUR" = "$PREV" ]; then
    STALL=$((STALL+1))
    if [ "$STALL" -ge 2 ]; then
      echo "STALL: progres tidak berubah 2 cek beruntun, kill + restart ($(date '+%F %T %Z'))" | tee -a "$LOG"
      pkill -f track_video.py || true
      sleep 30
      nohup bash "$OUT/run_sideview_track.sh" >> "$OUT/run_sideview_track.log" 2>&1 &
      PREV=""; STALL=0
      sleep 120
      continue
    fi
  else
    STALL=0
  fi
  PREV="$CUR"
  sleep 600
done
echo "TIMEOUT: filtered belum ada setelah 30 cek ~5 jam ($(date '+%F %T %Z'))" | tee -a "$LOG"
exit 2
