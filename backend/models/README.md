# 📦 Central Model Registry for Chicken Anomaly System

This directory is the designated staging and deployment repository for the **final trained models** of the 3-stage computer vision & deep learning pipeline.

---

## 📁 Directory Structure

```
backend/models/
├── model_registry.yaml           # Master configuration mapping model files, fallbacks, and inference parameters
├── check_models.py               # Diagnostics script to verify model presence, formats, and GPU/CPU readiness
│
├── stage1_detection/             # Stage 1: Bird Detection & Tracking
│   ├── README.md                 # Specifications & drop instructions for RT-DETR weights
│   ├── .gitkeep
│   └── stage1_rtdetr_final.pth   # Place final trained RT-DETR model here
│
├── stage2_behavior/              # Stage 2: Micro-Temporal Behavior Classification
│   ├── README.md                 # Specifications & drop instructions for VideoMAE weights
│   ├── .gitkeep
│   ├── config.json               # Hugging Face model config (num_labels: 3)
│   └── model.safetensors         # Place final fine-tuned VideoMAE weights here
│
└── stage3_anomaly/               # Stage 3: Macro-Temporal Anomaly Detection
    ├── README.md                 # Specifications & drop instructions for LSTM Autoencoder
    ├── .gitkeep
    └── stage3_lstm_ae_final.pt   # Place final trained LSTM-AE checkpoint here
```

---

## 🎯 Model Specifications by Stage

### Stage 1: Detection & Tracking
- **Target File**: `backend/models/stage1_detection/stage1_rtdetr_final.pth`
- **Fallback Location**: `backend/stage1_detection/models/best.pth`
- **Architecture**: RT-DETRv2-S (PResNet-18) or RT-DETRv2-L (PResNet-50)
- **Input**: `(batch, 3, 640, 640)` normalized RGB image tensor
- **Output**: Bounding boxes `[x1, y1, x2, y2]`, class label (0 = `chicken`), confidence score `[0.0, 1.0]`
- **Tracking Engine**: ByteTrack (configured via `backend/stage1_detection/inference.py`)

### Stage 2: Micro-Temporal Behavior Classification
- **Target Directory**: `backend/models/stage2_behavior/`
- **Expected Files**: `model.safetensors` (or `pytorch_model.bin`) and `config.json`
- **Fallback Location**: `backend/stage2_behavior/models/`
- **Architecture**: VideoMAE-Small (`MCG-NJU/videomae-small-finetuned-kinetics` base)
- **Input**: 16-frame clip tensor `(batch, 16, 3, 224, 224)`
- **Output Classes**: 3 welfare categories:
  - `0`: INGESTIVE (feeding, drinking, litter pecking/scratching)
  - `1`: ACTIVE (walking, running, wing flapping)
  - `2`: RESTING (resting, preening, standing, dust bathing)

### Stage 3: Macro-Temporal Anomaly Detection
- **Target File**: `backend/models/stage3_anomaly/stage3_lstm_ae_final.pt`
- **Fallback Location**: `backend/stage3_anomaly/models/stage3_lstm_ae.pt`
- **Architecture**: Unsupervised LSTM Autoencoder (Encoder + Latent Bottleneck 16-dim + Decoder)
- **Input**: 12 kinematic/spatial features over 32 timesteps `(batch, 32, 12)`
- **Checkpoint Keys Required**:
  - `model_state_dict`: PyTorch model weights
  - `feature_names`: List of 12 feature identifiers
  - `means` & `stds`: Normalization parameters
  - `threshold`: Cutoff reconstruction MSE (typically 99th percentile of normal flock validation)
  - `config`: Model hyperparameters (hidden_size, latent_dim, num_layers)

---

## 🔍 How to Verify Model Readiness

Run the automated diagnostics script anytime from the repo root:

```bash
python backend/models/check_models.py
```

This script checks whether final or fallback models are present, validates their file integrity, and reports whether the end-to-end pipeline is ready for live production inference.
