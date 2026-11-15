#!/usr/bin/env python3
"""Check availability and readiness of Stage 1, Stage 2, and Stage 3 models."""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    else:
        return f"{size_bytes / (1024 * 1024):.1f} MB"


def check_file(rel_path: str) -> tuple[bool, str, int]:
    full_path = os.path.join(_REPO_ROOT, rel_path)
    if os.path.isfile(full_path):
        size = os.path.getsize(full_path)
        return True, full_path, size
    return False, full_path, 0


def main():
    print("\n" + "=" * 70)
    print(" 🐔 CHICKEN ANOMALY SYSTEM: MODEL REGISTRY STATUS REPORT")
    print("=" * 70)

    stages = [
        {
            "stage": "Stage 1: Detection & Tracking",
            "model_type": "RT-DETRv2-S (PResNet-18)",
            "primary": "backend/models/stage1_detection/stage1_rtdetr_final.pth",
            "fallback": "backend/stage1_detection/models/best.pth",
        },
        {
            "stage": "Stage 2: Behavior Recognition",
            "model_type": "VideoMAE-Small",
            "primary": "backend/models/stage2_behavior/model.safetensors",
            "fallback": "backend/stage2_behavior/models/model.safetensors",
        },
        {
            "stage": "Stage 3: Anomaly Detection",
            "model_type": "LSTM Autoencoder (Unsupervised)",
            "primary": "backend/models/stage3_anomaly/stage3_lstm_ae_final.pt",
            "fallback": "backend/stage3_anomaly/models/stage3_lstm_ae.pt",
        },
    ]

    all_ready = True

    for item in stages:
        print(f"\n▶ {item['stage']} [{item['model_type']}]")

        has_primary, primary_path, primary_size = check_file(item["primary"])
        has_fallback, fallback_path, fallback_size = check_file(item["fallback"])

        if has_primary:
            print(f"  ✓ FINAL MODEL:    FOUND ({format_size(primary_size)})")
            print(f"    Path:           {item['primary']}")
            status = "READY (FINAL)"
        elif has_fallback:
            print(f"  ⚠ FINAL MODEL:    NOT FOUND (awaiting placement in {item['primary']})")
            print(f"  ✓ FALLBACK MODEL: FOUND ({format_size(fallback_size)})")
            print(f"    Path:           {item['fallback']}")
            status = "READY (FALLBACK)"
        else:
            print(f"  ✗ FINAL MODEL:    NOT FOUND -> {item['primary']}")
            print(f"  ✗ FALLBACK MODEL: NOT FOUND -> {item['fallback']}")
            status = "NOT READY (Will run in mock/synthetic mode)"
            all_ready = False

        print(f"  Status:           {status}")

    print("\n" + "-" * 70)
    if all_ready:
        print("✓ All 3 stages have operable weights (either final or development models).")
    else:
        print("ℹ Some stages are still awaiting training completion or final weight drop.")
        print("  Place final weights in 'backend/models/stageX_.../' when training completes.")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
