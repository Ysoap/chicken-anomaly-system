# Stage 3 Training Notes: First Real Training Run

Date: 2026-11-15. Environment: CPU only, PyTorch 2.15.0+cpu, Python 3.12.
Trained with the repo's own `train.py`. Nothing in this run was pushed to
GitHub; the checkpoint and all working files live in
`~/workspace/chicken-stage3/training/`.

## Data sources

All three files describe the same sample video, fCam16 (72 frames at
10 fps, 7.2 seconds), and were downloaded from the repo:

- Stage 1 tracking output: `backend/stage1_detection/results/tracks.json`
  on branch `stage1/detection-setup` (543 KB). A dict with `fps` (10.0)
  and `frames`; each track entry has `track_id` and a `bbox` in xyxy
  pixel coordinates plus a detection score. 72 frames, 91 distinct
  tracks, 2227 track observations. It carries no behavior fields.
- Stage 2 merged tracks: `merged_tracks_fCam16.json` in
  `backend/stage2_behavior/results/infer_fcam16_merged/` on branch
  `stage2/behavior-setup` (305 KB). Same layout as the Stage 1 output:
  72 frames, 81 distinct tracks, 2272 track observations.
- Stage 2 behavior predictions: `track_predictions.json` in the same
  folder (44 KB). 120 clips over 42 tracks. Each clip has `track_id`,
  `start_frame`, `end_frame`, `label` and `confidence`. Clips are
  16 frames long with a stride of 8, so labels are per clip, never per
  frame. Label distribution: RESTING 66, ACTIVE 46, INGESTIVE 8.

## Which tracks the labels belong to, and the mapping used

The Stage 2 clips were computed on the merged track set, not on the raw
Stage 1 tracks. A coverage check proves it: 120 of 120 clips match a
merged track over more than 90 percent of their frames, versus 24 of
120 for the raw Stage 1 tracks. The merged tracks are therefore the
primary tracking source for this run, and the raw Stage 1 file was used
as comparison evidence only.

Mapping applied by `training/prepare_sequences.py`:

- Boxes are converted from xyxy to x, y, w, h.
- For each (track, frame) pair, the behavior label comes from the
  covering clip with the highest confidence; ties are broken by the
  clip whose center is closest to the frame.
- Frames covered by no clip of their track get `behavior = None`. The
  feature extractor forward-fills labels inside a continuous track
  segment, so a track keeps its last clip label until a newer clip
  covers it.
- Result: 2272 records, of which 1368 carry a direct clip label.

## Frame size

The extractor default of 640x480 would be wrong here. The Stage 2
README states the boxes live in a 1400x900 coordinate space (scaled to
960x618 for the annotated preview video), and the observed box maxima
(x2 = 1401, y2 = 901 across all files) agree. This run uses
`frame_size = (1400, 900)`.

## Sequences

- `extract_sequences` with window 32, stride 16, max gap 30.
- Output: 99 sequences of shape (32, 12), produced by 44 distinct
  tracks. Source coverage: frames 0 to 71 of one video.
- Split with seed 42 and validation fraction 0.15, using the same
  procedure as the train.py defaults, so the saved split files
  (`training/train_sequences.npy`, `training/val_sequences.npy`) are
  the split train.py used internally: 84 train, 15 validation.

## Training

- Command: repo `train.py` on `training/sequences_all.npy`, 50 epochs,
  batch size 32, Adam with learning rate 1e-3, MSE loss. Features
  standardized with the mean and standard deviation of the training
  split; both statistics are stored in the checkpoint.
- Model: LSTM autoencoder, input 12, hidden 64, latent 16, 1 layer.
  56,156 trainable parameters.
- Total training time: 19 seconds on this CPU.
- Loss curve (full log in `training/training_log.txt`): epoch 1 train
  1.0054, validation 0.9647; epoch 10 train 0.8453, validation 0.8316;
  epoch 25 train 0.6655, validation 0.7533; epoch 40 train 0.5871,
  validation 0.7191; epoch 50 train 0.5544, validation 0.7061. The
  validation loss settles near 0.70 over the last epochs while the
  training loss keeps creeping down, a mild overfitting gap that more
  data, not more epochs, would address.
- Threshold: 1.113618, the 99th percentile of the 15 validation
  reconstruction errors. With only 15 validation sequences that
  percentile is effectively the maximum, so treat the threshold as
  provisional.

## Evaluation (details in `training/eval_summary.json`)

Normal validation sequences, reconstruction error: mean 0.7061, median
0.6656, p95 1.0367, p99 1.1136, max 1.1328. One of 15 normal windows
exceeds the threshold, an empirical false positive rate of 6.7 percent
on this small set (the target is below 5 percent; the sample is too
small to call that a pass or a fail).

Perturbed copies of the validation sequences (synthetic perturbations
of the feature sequences, labeled here as perturbed-sequence
detection; this is not recall on real anomalies, because the dataset
contains no labeled real anomalies):

- Frozen motion (speed forced to zero, stillness forced to 1):
  flagged 0 of 15. Error mean 0.3884, median 0.3789, max 0.6993. The
  model reconstructs frozen windows better than average real windows.
  Resting is the majority behavior in this data (66 of 120 clips), so
  a motionless window looks normal to this checkpoint. Stillness
  anomalies are invisible to it in its current form.
- Sudden teleport (a jump of 0.35 frame diagonals in one frame):
  flagged 15 of 15. Error mean 12.6469, median 12.6336, max 14.0639,
  roughly 18 times the normal mean.
- Speed spike (five timesteps of frantic, erratic motion):
  flagged 15 of 15. Error mean 169.85, median 25.04, max 1485.19.
- Pooled: flagged 30 of 45, a 66.7 percent perturbed detection rate,
  driven entirely by the motion anomalies; pooled error mean 60.96,
  median 11.87, max 1485.19, against a normal mean of 0.71. The
  separation for motion anomalies is large and clean; the separation
  for stillness is negative.

## Inference performance on this CPU

Measured through `Stage3Scorer.score_sequences` (200 repetitions after
warmup), the path the integration pipeline uses:

- Single window: mean 5.17 ms, median 1.01 ms, p95 14.89 ms per
  window, about 193 windows per second.
- One batched pass over all 99 extracted windows: 0.071 seconds,
  0.72 ms per window.
- Pipeline target is about 1 scoring pass per second, one pass being
  the newest window of each live track. Even scoring 44 tracks one
  window at a time costs roughly 0.23 seconds at the mean latency, so
  this checkpoint has large headroom against the target on CPU.

## Checkpoint

- Location: `~/workspace/chicken-stage3/training/stage3_lstm_ae.pt`
- Size: 230,789 bytes (about 225 KB).
- Contents, in the train.py format: `state_dict`, `config`
  (input 12, hidden 64, latent 16, layers 1), `window` 32,
  `threshold` 1.113618, `threshold_percentile` 99.0, `norm_mean`,
  `norm_std`, `feature_names`.

## Limitations, stated plainly

- One video. All training data comes from a single 7.2 second sample
  (fCam16) with 99 windows and only 15 validation windows. Every
  number above is a first estimate, not a validated result.
- The behavior labels are Stage 2 model predictions, not ground truth,
  and they exist for only 42 of the 81 merged tracks.
- The frozen-motion blind spot above is the most important finding:
  with resting as the dominant normal class, this feature set and
  checkpoint cannot flag a bird that stops moving, which is one of
  the illness cues Stage 3 exists to catch. Fixing that needs either
  behavior-aware scoring (stillness judged against the Stage 2 label
  and its duration) or training data where long stillness in active
  periods is represented as abnormal.
- This checkpoint is a first model for integration wiring: it proves
  the extractor, training, checkpoint format, scorer and latency all
  work end to end on real pipeline data. Production training should
  use many more videos and longer tracks, a larger held-out set for a
  stable threshold, and a review of the stillness features before the
  threshold is trusted.
- Environment note: the venv for this run lives at
  `/home/hatch/train-venv`, not `/tmp/train-venv`, because /tmp is a
  512 MB tmpfs here and the first install attempt failed with
  "No space left on device". Reproduction scripts are in
  `training/prepare_sequences.py` and `training/evaluate.py`.

---

# Stage 3 Training Notes: Second Training Run (v2)

Date: 2026-11-22. Environment: CPU only, PyTorch 2.15.0+cpu, Python
3.12.3 (venv `~/workspace/.venv-rtdetr`). Same model config and
training recipe as v1 (LSTM-AE input 12, hidden 64, latent 16, 1 layer,
56,156 parameters; 50 epochs, batch 32, Adam lr 1e-3, MSE loss; seed
42; split 85/15). What changed is the data: v1 trained on a single
7.2 s sample (99 sequences); v2 trains on all five Stage 2 fine-tune
v2 video outputs.

Note: the v1 checkpoint and its training directory
(`~/workspace/chicken-stage3/training/`, venv `/home/hatch/train-venv`)
no longer exist on this machine, so v1 numbers below are quoted from
the v1 section above, not re-measured. The v1 checkpoint was never
pushed to GitHub.

## Data sources

Five videos, all Stage 2 fine-tune v2 outputs at 10 fps in 1280x720
coordinate space (verified: bbox maxima x2 <= 1283, y2 <= 721).
For each video the FILTERED tracks file was paired with the FILTERED
predictions file, so no manually removed false positive (silo 080,
drinker 075) leaks back in. Exception: 091 has no filtered
predictions file (no manual FP removal was needed there), so its
unfiltered `track_predictions.json` was used. Clip-to-track coverage
(mean fraction of a clip's frames present in its track) is 1.000 for
all five videos.

| Video | Frames | Tracks | Clips | Sequences (32, 12) |
|-------|--------|--------|-------|--------------------|
| 091 top-view | 6,000 | 17 | 6,119 | 3,109 |
| 080 miring | 6,008 | 51 | 6,936 | 3,497 |
| 075 miring | 6,066 | 60 | 6,851 | 3,552 |
| kandang sesi 1 top-view | 3,813 | 110 | 5,939 | 3,051 |
| kandang sesi 1 side-view | 3,893 | 519 | 17,254 | 9,701 |
| **Total** | | | **43,099** | **22,910** |

Preparation: `backend/stage3_anomaly/prepare_sequences_v2.py`
(window 32, stride 16, frame size 1280x720). Split with seed 42 and
validation fraction 0.15, same procedure as train.py: **19,474 train,
3,436 validation**. All sequences are treated as "normal": the flock
in every video is presumed healthy, because no video carries a sick /
healthy label. The Stage 2 labels feeding the behavior features are
model predictions, not ground truth, and they carry the fine-tune
model's known over-prediction bias (INGESTIVE precision 12.87% on
video 075); features 10-11 inherit that bias.

## Training

- Command: repo `train.py` on `sequences_all.npy`, 50 epochs, batch
  size 32, Adam lr 1e-3, MSE loss. Features standardized with the mean
  and standard deviation of the training split; both statistics are
  stored in the checkpoint.
- Total training time: about 18 minutes on this CPU (about 22 s/epoch).
- Loss curve (full log in `train_v2.log`): epoch 1 train 0.5121,
  validation 0.4297; epoch 10 train 0.3340, validation 0.3443; epoch 20
  train 0.3151, validation 0.3201; epoch 30 train 0.3043, validation
  0.3141; epoch 40 train 0.2947, validation 0.3155; epoch 50 train
  0.2877, validation 0.2945. Validation loss keeps improving slowly
  to the end with no overfitting gap (train and val stay close), unlike
  v1, where the gap widened after epoch 25.
- v1 comparison: final validation loss 0.7061 (n=15) -> **0.2945**
  (n=3,436). The improvement is mostly the 230x larger training set,
  not a better architecture -- the architecture and recipe are
  unchanged.

## Threshold

- p99 of validation errors: **2.523817**.
- mu+3*sigma of validation errors: **2.268270** (98.72nd percentile).
- The checkpoint threshold is set to **mu+3*sigma = 2.268270**, per
  the design document (train.py's default is the p99). Fraction of
  validation windows above the mu+3*sigma threshold: 1.28% (vs 1.02%
  above the p99). Both values are recorded in the checkpoint and in
  `eval_v2.json`; the difference is small and either would pass the
  false positive target below.

## Evaluation (details in `eval_v2.json`)

Validation sequences (n=3,436), reconstruction error: mean 0.2945,
median 0.1081, p95 1.0847, p99 2.5238, max 19.5897. The distribution
has a long tail: the median window reconstructs far better than the
mean suggests, and a small number of windows score very high.

Honest false positive rate (threshold from half A of the validation
set, measured on half B, seed 123): threshold 2.5563, **FPR 0.87%**
-- passes the pipeline target of below 5%, with a sample large
enough to mean it (v1 reported 6.7% on 15 windows, too small to call).

Per-video mean reconstruction error (fraction of windows above the
mu+3*sigma threshold in brackets): 091 top-view 0.144 (0.32%),
080 miring 0.235 (1.14%), 075 miring 0.248 (1.13%), kandang top-view
0.272 (0.79%), kandang side-view 0.362 (1.14%). Top-view reconstructs
best; the fragmented side-view (519 tracks, many short) reconstructs
worst. No video is dominated by anomalies; the model treats all five
as mostly normal, which is the expected result on presumed-healthy
flocks.

Perturbed copies of 500 validation sequences (same protocol as v1;
synthetic perturbations, NOT recall on real anomalies):

- Frozen motion (speed forced to zero, stillness forced to 1):
  flagged 3 of 500 (0.6%). Error mean 0.2381, median 0.0855, max
  6.1583. **The v1 blind spot is unchanged**: a motionless window
  reconstructs better than the average real window, because 88% of
  normal timesteps are already still and 69% of normal windows are
  more than 90% still. This feature set cannot flag a bird that
  stops moving. See the diagnosis-rules section below for the
  mitigation and its own measured limits.
- Sudden teleport (a jump of 0.35 frame diagonals in one frame):
  flagged 500 of 500. Error mean 55.98, median 56.03, max 61.45.
- Speed spike (five timesteps of frantic, erratic motion):
  flagged 500 of 500. Error mean 47.63, median 47.84, max 50.10.
- Pooled: flagged 1,003 of 1,500, a 66.9% perturbed detection rate
  -- numerically identical to v1 (66.7%), driven entirely by the
  motion anomalies.

## Diagnosis rules (new in v2)

`backend/stage3_anomaly/diagnose.py` implements the Part 2 decision
tree (HUDDLING -> LETHARGY -> PECKING OUTBREAK -> PANIC) over 30 s
buffers of scored windows, with health status sehat / dicurigai /
sakit (same cause in 3+ consecutive buffers = sakit). All thresholds
are PROVISIONAL; only the lethargy numbers (resting > 85%, speed ~ 0)
come from the document.

Measured firing rates on normal data
(`measure_diagnosis_rates.py`, 1,218 normal 30 s track-buffers from
the five videos): HUDDLING 18.6% overall (0% in the Big Broiler
videos, 44.2% in the crowded kandang side-view); LETHARGY 27.8%
(40.7% 091, 51.6% 080, 60.6% 075, 8.5% kandang top-view, 9.0%
kandang side-view); PECKING OUTBREAK 0.0% everywhere (unreachable:
no AGONISTIC class in Stage 2, as designed). Conclusion: the rules
as specified fire OFTEN on healthy birds, so a single firing buffer
must not raise a "sakit" alert. The 3-buffer persistence rule does
not fix this for resting birds, because a healthy resting bird stays
resting. A real fix needs a longer observation window or a
flock-relative baseline (a bird resting far more than the flock
right now) -- recorded as future work, not silently patched here.

## Checkpoint

- Location: `~/workspace/pbl-ayam-obs-rtsp/stage3_v2_training/checkpoint/stage3_lstm_ae.pt`
  (NOT committed to git: the project does not commit model weights).
- Size: 230,789 bytes. SHA-256:
  `beb2b57c6dc259dc04ae9fe6f0883e1dcabe44af769f8eac6f9455d262004c8d`.
- Contents, in the train.py format: `state_dict`, `config`
  (input 12, hidden 64, latent 16, layers 1), `window` 32,
  `threshold` 2.268270, `threshold_percentile` 98.72,
  `threshold_note` ("mu+3sigma of validation reconstruction errors
  (design doc); p99 was 2.523817"), `norm_mean`, `norm_std`,
  `feature_names`.
- Inference latency was not re-measured for v2 (same architecture
  and checkpoint size as v1, which measured about 1 ms median per
  window on this CPU -- large headroom against the 1 pass/second
  pipeline target).

## Limitations, stated plainly

- No labeled sick birds exist in any dataset used, so there is still
  no recall number for real anomalies. Every detection rate above is
  on synthetic perturbations, and the false positive rate is measured
  on presumed-normal data only.
- The frozen-motion blind spot survives the 230x larger training set:
  stillness is normal behaviour in this data, so the LSTM cannot
  catch it. The lethargy diagnosis rule is the intended mitigation,
  but it fires on 27.8% of normal buffers, so it is a triage hint,
  not a diagnosis.
- The implemented LSTM window is 32 frames (~3.2 s at 10 fps), not
  the 60 s window in the design document. The 30 s time scale exists
  only in the diagnosis layer, which aggregates scored windows.
  A 60 s LSTM window would need much longer continuous tracks than
  the fragmented side-view provides.
- Training and validation windows come from the same five videos
  (random split), so the validation numbers measure fit to these
  videos, not generalisation to a new barn. A video-held-out run
  was not done.
- All training files live in
  `~/workspace/pbl-ayam-obs-rtsp/stage3_v2_training/` (sequences,
  checkpoint, logs, eval JSONs) and are not in the repo.
