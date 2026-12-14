"""Single source of configuration."""
from pathlib import Path

from src.preprocessing import PHYSICAL_BOUNDS

ROOT = Path(__file__).resolve().parents[1]
# Validated files: deduplicated, names unified, impossible values set to NaN (not imputed).
# Produced by src/clean_data.py, see reports/data_quality_report.md.
ORIGINAL_TRAIN_CSV = ROOT / "data" / "original" / "iraq_dust_train.csv"
ORIGINAL_TEST_CSV = ROOT / "data" / "original" / "iraq_dust_test.csv"
TRAIN_CSV = ROOT / "data" / "validated" / "iraq_dust_train_validated.csv"
TEST_CSV = ROOT / "data" / "validated" / "iraq_dust_test_validated.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
METRICS_BEFORE_PATH = ROOT / "reports" / "metrics_before.json"
BEFORE_AFTER_PATH = ROOT / "reports" / "model_before_after.csv"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"
HOLDOUT_PATH = ROOT / "reports" / "holdout_predictions.csv"
GEO_PATH = ROOT / "geo" / "governorates.csv"
SUBMISSION_PATHS = (ROOT / "predictions.csv", ROOT / "submission_track1.csv")

TARGET = "Dust_Storm"
NUMERIC = ["Temperature_C", "Humidity_Pct", "Wind_Speed_kmh", "Pressure_hPa", "NDVI_Index", "PM10_ug_m3"]
# Date is an input column only: the model sees features derived from it, never the raw date.
RAW_FEATURES = ["Date", "Governorate"] + NUMERIC
TIME_FEATURES_LABEL = "الميزات الزمنية"

# Fixed physical plausibility limits (domain knowledge, not fitted on data).
VALID_RANGES = {col: (b["min"], float("inf") if b["max"] is None else b["max"])
                for col, b in PHYSICAL_BOUNDS.items()}

# Risk level by predicted probability: (upper bound, label).
RISK_LEVELS = [(0.3, "منخفض"), (0.6, "متوسط"), (0.8, "عالٍ"), (1.01, "شديد")]
DECISION_THRESHOLD = 0.5
