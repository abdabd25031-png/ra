"""Single source of configuration."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Validated files: deduplicated, names unified, impossible values set to NaN (not imputed).
# See reports/data_quality_report.md.
ORIGINAL_TRAIN_CSV = ROOT / "data" / "original" / "iraq_dust_train.csv"
TRAIN_CSV = ROOT / "data" / "validated" / "iraq_dust_train_validated.csv"
TEST_CSV = ROOT / "data" / "validated" / "iraq_dust_test_validated.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"
HOLDOUT_PATH = ROOT / "reports" / "holdout_predictions.csv"
GEO_PATH = ROOT / "geo" / "governorates.csv"

TARGET = "Dust_Storm"
NUMERIC = ["Temperature_C", "Humidity_Pct", "Wind_Speed_kmh", "Pressure_hPa", "NDVI_Index", "PM10_ug_m3"]
RAW_FEATURES = ["Date", "Governorate"] + NUMERIC

# Fixed physical plausibility limits (domain knowledge, not fitted on data).
VALID_RANGES = {
    "Temperature_C": (-30, 56.7),
    "Humidity_Pct": (0, 100),
    "Wind_Speed_kmh": (0, 200),
    "Pressure_hPa": (870, 1085),
    "NDVI_Index": (0, 1),
    "PM10_ug_m3": (0, float("inf")),
}

# Risk level by predicted probability: (upper bound, label).
RISK_LEVELS = [(0.3, "منخفض"), (0.6, "متوسط"), (0.8, "عالٍ"), (1.01, "شديد")]
DECISION_THRESHOLD = 0.5
