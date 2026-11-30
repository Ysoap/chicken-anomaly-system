"""Tests for the provisional Stage 3 diagnosis rules (diagnose.py).

Run from the repository root:
    pytest tests/test_stage3_diagnose.py

Only NumPy is required. The thresholds under test are provisional (see
diagnose.py); these tests pin the decision-tree behaviour, not the
threshold values themselves.
"""

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGE3_DIR = REPO_ROOT / "backend" / "stage3_anomaly"
for _p in (str(REPO_ROOT), str(STAGE3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from diagnose import diagnose_buffer, health_status  # noqa: E402

SPEED = 0
SPEED_VAR = 1
NN_DISTANCE = 7
DENSITY = 8


def _window(speed=0.001, speed_var=0.0, nn=0.08, density=0.6):
    """One (32, 12) window with the given mean feature values."""
    w = np.zeros((32, 12), dtype=np.float64)
    w[:, SPEED] = speed
    w[:, SPEED_VAR] = speed_var
    w[:, NN_DISTANCE] = nn
    w[:, DENSITY] = density
    return w


def test_not_anomalous_has_no_cause():
    result = diagnose_buffer([_window()], ["RESTING"], is_anomaly=False)
    assert result["cause"] is None
    assert result["is_anomaly"] is False


def test_huddling_when_crowded():
    windows = [_window(nn=0.02, density=0.95) for _ in range(3)]
    result = diagnose_buffer(windows, ["ACTIVE", "RESTING", "ACTIVE"], is_anomaly=True)
    assert result["cause"] == "HUDDLING"


def test_lethargy_when_resting_and_still():
    windows = [_window(speed=0.0005) for _ in range(3)]
    result = diagnose_buffer(windows, ["RESTING"] * 3, is_anomaly=True)
    assert result["cause"] == "LETHARGY"


def test_panic_is_the_fallback():
    windows = [_window() for _ in range(3)]
    result = diagnose_buffer(windows, ["ACTIVE", "INGESTIVE", "ACTIVE"], is_anomaly=True)
    assert result["cause"] == "PANIC"


def test_pecking_outbreak_never_fires_with_3_class_labels():
    # With only INGESTIVE / ACTIVE / RESTING labels the agonistic
    # proportion is always 0, so even a speed-variance spike must fall
    # through to PANIC, never PECKING_OUTBREAK.
    windows = [_window(speed_var=0.005) for _ in range(3)]
    result = diagnose_buffer(windows, ["ACTIVE"] * 3, is_anomaly=True)
    assert result["cause"] == "PANIC"


def test_pecking_outbreak_branch_exists_for_future_labels():
    windows = [_window(speed_var=0.005) for _ in range(3)]
    result = diagnose_buffer(windows, ["AGONISTIC"] * 3, is_anomaly=True)
    assert result["cause"] == "PECKING_OUTBREAK"


def test_health_status():
    assert health_status([]) == "sehat"
    assert health_status([None, None]) == "sehat"
    assert health_status([None, "PANIC", None]) == "dicurigai"
    assert health_status(["LETHARGY"]) == "dicurigai"
    assert health_status(["PANIC", "LETHARGY", "PANIC"]) == "dicurigai"
    assert health_status(["LETHARGY", "LETHARGY", "LETHARGY"]) == "sakit"
    assert health_status(["PANIC", None, "PANIC", "PANIC", "PANIC"]) == "sakit"
