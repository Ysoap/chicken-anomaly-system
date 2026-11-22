#!/bin/bash
# Monitor inference kandang side-view fine-tune: tunggu video berlabel
# kandang_sesi1_sideview_annotated_filtered.mp4 (maks ~9 jam).
# Kalau proses inference mati sebelum selesai, jalankan ulang
# run_sideview_finetune.sh (resume dari JSONL, --resume).
# Kalau proses hidup tapi klip tidak bertambah 2 cek beruntun (~20 mnt),
# anggap macet: kill lalu jalankan ulang script (resume).
# Kalau inference sudah lengkap tapi video belum ada, jangan relaunch
# membabi-buta: cek dulu apakah render sedang jalan; kalau tidak ada
# proses apa pun, berarti script mati di langkah 2-4 -> relaunch.
# (Pola monitor_075.sh yang berhasil tanpa render ganda.)
OUT=~/workspace/pbl-ayam-obs-rtsp/chicken-anomaly-system/backend/stage2_behavior/results/infer_kandang_sesi1_sideview
LOG="$OUT/monitor_sideview.log"
VIDEO_OUT="$OUT/kandang_sesi1_sideview_annotated_filtered.mp4"
PREV=-1
STALL=0
for i in $(seq 1 54); do
  if [ -f "$VIDEO_OUT" ]; then
    echo "DONE: $VIDEO_OUT ada (cek $i, $(date '+%F %T %Z'))" | tee -a "$LOG"
    exit 0
  fi
  N=$(wc -l < "$OUT/clip_results.jsonl" 2>/dev/null || echo 0)
  PY=$(ps aux | grep -c '[i]nfer_video_batched' || true)
  TOTAL=$(python3 -c "import json;print(json.load(open('$OUT/track_predictions.json'))['n_clips'])" 2>/dev/null || echo 0)
  echo "cek $i $(date '+%F %T %Z') klip=$N total=$TOTAL infer_py=$PY" | tee -a "$LOG"
  if [ "$PY" = "0" ]; then
    if [ "$TOTAL" = "0" ] || [ "$N" -lt "$TOTAL" ]; then
      echo "RESTART: proses inference mati (klip $N/$TOTAL), video belum ada ($(date '+%F %T %Z'))" | tee -a "$LOG"
      nohup bash "$OUT/run_sideview_finetune.sh" >> "$OUT/run_sideview.log" 2>&1 &
      PREV=-1; STALL=0
      sleep 120
      continue
    fi
    RC=$(ps aux | grep -c '[r]ender_annotated_video' || true)
    if [ "$RC" != "0" ]; then
      echo "WAIT: inference lengkap, render sedang jalan" | tee -a "$LOG"
      sleep 600
      continue
    fi
    echo "RESTART: tidak ada proses jalan tapi video belum ada ($(date '+%F %T %Z'))" | tee -a "$LOG"
    nohup bash "$OUT/run_sideview_finetune.sh" >> "$OUT/run_sideview.log" 2>&1 &
    PREV=-1; STALL=0
    sleep 120
    continue
  fi
  if [ "$N" = "$PREV" ]; then
    STALL=$((STALL+1))
    if [ "$STALL" -ge 2 ]; then
      echo "STALL: klip tidak bertambah 2 cek beruntun, kill + restart ($(date '+%F %T %Z'))" | tee -a "$LOG"
      pkill -f infer_video_batched || true
      sleep 30
      nohup bash "$OUT/run_sideview_finetune.sh" >> "$OUT/run_sideview.log" 2>&1 &
      PREV=-1; STALL=0
      sleep 120
      continue
    fi
  else
    STALL=0
  fi
  PREV="$N"
  sleep 600
done
echo "TIMEOUT: video berlabel belum ada setelah 54 cek ~9 jam ($(date '+%F %T %Z'))" | tee -a "$LOG"
exit 2
