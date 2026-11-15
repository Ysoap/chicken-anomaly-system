# Stage 2 Final Model: Micro-Temporal Behavior Classification (VideoMAE)

Place the final fine-tuned VideoMAE model weights and configuration files in this directory.

## Expected Files
1. `model.safetensors` (or `pytorch_model.bin`) — Weights file (~87 MB)
2. `config.json` — Hugging Face configuration file (`num_labels`: 3)

## Specifications
- **Base Architecture**: `MCG-NJU/videomae-small-finetuned-kinetics`
- **Tubelet Window**: 16 frames @ $224 \times 224$ pixels
- **Classes**:
  - `0`: INGESTIVE
  - `1`: ACTIVE
  - `2`: RESTING

## Fallback
If files in this folder are missing, the pipeline falls back to:
`backend/stage2_behavior/models/`
