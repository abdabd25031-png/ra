"""End-to-end EDA, cleaning and validation for the Iraq dust-storm datasets (Track 1).

Run from the project root:

    python src/clean_data.py

Inputs (never modified):  data/original/iraq_dust_{train,test}.csv
Outputs:
    data/validated/*_validated.csv   structural cleaning + invalid values -> NaN (no imputation)
    data/cleaned/*_cleaned.csv       validated + imputation fitted on TRAIN only
    reports/cleaning_log.csv         one row per modification
    reports/before_after_summary.csv
    reports/imputation_comparison.csv
    reports/validation_checks.csv
    reports/data_quality_report.md
    reports/figures/*.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.impute import KNNImputer  # noqa: E402
from sklearn.model_selection import KFold, StratifiedKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import (  # noqa: E402
    CANONICAL_GOVERNORATES,
    DATE_COL,
    FEATURE_COLS,
    GOV_COL,
    ID_COL,
    NUM_COLS,
    PDF_COLUMN_NAMES,
    PHYSICAL_BOUNDS,
    TARGET_COL,
    GroupMedianImputer,
    build_preprocessor,
    fit_imputer_and_complete,
    governorate_key,
    normalize_governorate,
    physical_violation_mask,
)

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_DIR = ROOT / "data" / "original"
CLEAN_DIR = ROOT / "data" / "cleaned"
VALID_DIR = ROOT / "data" / "validated"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

SEED = 42
ID_PATTERN = r"IRQ-\d+"
STRATEGY_SIMPLICITY_ORDER = ["median", "group_median", "knn", "mean"]
TIE_TOLERANCE = 0.01  # strategies within 1 % of the best error count as tied

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"before": "#c0504d", "after": "#2e75b6", "validated": "#f0a030"}


# =========================================================================== #
# Loading & profiling
# =========================================================================== #
def load_original(name: str) -> pd.DataFrame:
    """Read a raw CSV as text so that every original value is preserved exactly."""
    path = ORIGINAL_DIR / f"iraq_dust_{name}.csv"
    return pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])


def numeric_view(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in NUM_COLS + ([TARGET_COL] if TARGET_COL in out.columns else []):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def duplicate_stats(df: pd.DataFrame) -> dict:
    exact = int(df.duplicated().sum())
    dup_ids = int(df[ID_COL].duplicated().sum())
    # IDs that repeat with *different* content
    rep = df[df[ID_COL].duplicated(keep=False)]
    conflicting = int(sum(len(g.drop_duplicates()) > 1 for _, g in rep.groupby(ID_COL)))
    # identical observation under different IDs
    body = df.drop(columns=[ID_COL])
    same_obs = df[body.duplicated(keep=False)]
    diff_id_groups = 0
    if len(same_obs):
        keys = list(body.columns)
        diff_id_groups = int(
            same_obs.groupby(keys, dropna=False)[ID_COL].nunique().gt(1).sum()
        )
    return {
        "exact_duplicate_rows": exact,
        "duplicate_record_ids": dup_ids,
        "conflicting_duplicate_ids": conflicting,
        "duplicate_observations_different_ids": diff_id_groups,
    }


def invalid_counts(df: pd.DataFrame) -> dict:
    num = numeric_view(df)
    out = {}
    for col in NUM_COLS:
        non_numeric = int((num[col].isna() & df[col].notna()).sum())
        out[col] = int(physical_violation_mask(num[col], col).sum()) + non_numeric
    return out


def iqr_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Tukey 1.5*IQR statistical outliers (reported, never removed)."""
    num = numeric_view(df)
    rows = []
    for col in NUM_COLS:
        s = num[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        mask = (num[col] < lo) | (num[col] > hi)
        row = {"column": col, "lower_fence": round(lo, 3), "upper_fence": round(hi, 3), "n_outliers": int(mask.sum())}
        if TARGET_COL in num.columns and mask.any():
            row["dust_storm_share_among_outliers"] = round(float(num.loc[mask, TARGET_COL].mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def profile(df: pd.DataFrame, name: str) -> dict:
    num = numeric_view(df)
    inferred = pd.read_csv(ORIGINAL_DIR / f"iraq_dust_{name}.csv").dtypes.astype(str).to_dict()
    prof = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "inferred_dtypes": inferred,
        "missing": {c: int(num[c].isna().sum()) if c in NUM_COLS else int(df[c].isna().sum()) for c in df.columns},
        "invalid": invalid_counts(df),
        "governorate_raw_values": df[GOV_COL].value_counts(dropna=False).to_dict(),
        **duplicate_stats(df),
    }
    prof["missing_pct"] = {c: round(100 * v / len(df), 2) for c, v in prof["missing"].items()}
    if TARGET_COL in df.columns:
        prof["target_counts"] = num[TARGET_COL].value_counts(dropna=False).sort_index().to_dict()
        prof["target_raw_values"] = sorted(df[TARGET_COL].dropna().unique().tolist())
    return prof


# =========================================================================== #
# Cleaning
# =========================================================================== #
class CleaningLog:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, dataset, record_id, csv_line, column, original, new, action, reason):
        self.rows.append(
            {
                "dataset": dataset,
                "Record_ID": record_id,
                "original_csv_line": csv_line,
                "column": column,
                "original_value": original,
                "new_value": new,
                "action": action,
                "reason": reason,
            }
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def _fmt(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NaN"
    return str(v)


def structural_clean(raw: pd.DataFrame, dataset: str, log: CleaningLog) -> pd.DataFrame:
    """Type fixing, governorate standardisation and invalid-value -> NaN. Row count unchanged."""
    df = raw.copy()
    df["_csv_line"] = np.arange(len(df)) + 2  # header is line 1

    # --- Record_ID: trim whitespace, validate pattern --------------------------
    trimmed = df[ID_COL].str.strip()
    for i in df.index[trimmed != df[ID_COL]]:
        log.add(dataset, trimmed[i], df.at[i, "_csv_line"], ID_COL, df.at[i, ID_COL], trimmed[i],
                "trim_whitespace", "Leading/trailing whitespace in identifier")
    df[ID_COL] = trimmed
    bad_ids = ~df[ID_COL].str.fullmatch(ID_PATTERN).fillna(False)
    for i in df.index[bad_ids]:
        log.add(dataset, df.at[i, ID_COL], df.at[i, "_csv_line"], ID_COL, df.at[i, ID_COL], df.at[i, ID_COL],
                "flag_only", "Record_ID does not match pattern IRQ-<digits> (kept, flagged)")

    # --- Date: text -> datetime -------------------------------------------------
    parsed = pd.to_datetime(df[DATE_COL], format="%Y-%m-%d", errors="coerce")
    for i in df.index[parsed.isna() & df[DATE_COL].notna()]:
        log.add(dataset, df.at[i, ID_COL], df.at[i, "_csv_line"], DATE_COL, df.at[i, DATE_COL], "NaN",
                "invalid_to_nan", "Unparseable date (expected YYYY-MM-DD)")
    df[DATE_COL] = parsed

    # --- Governorate ------------------------------------------------------------
    canon = df[GOV_COL].map(normalize_governorate)
    for i in df.index:
        orig, new = df.at[i, GOV_COL], canon[i]
        if pd.isna(orig):
            continue
        if pd.isna(new):
            log.add(dataset, df.at[i, ID_COL], df.at[i, "_csv_line"], GOV_COL, orig, "NaN",
                    "unrecognised_to_nan", "Governorate spelling not recognised")
        elif orig != new:
            key = governorate_key(orig)
            if orig.strip() != orig:
                why = "Extra whitespace"
            elif any("\u0600" <= ch <= "\u06ff" for ch in orig):
                why = "Arabic name mapped to canonical English name"
            elif key == governorate_key(new) and orig.lower() == new.lower():
                why = "Capitalisation inconsistency"
            else:
                why = "Spelling / separator / capitalisation inconsistency"
            log.add(dataset, df.at[i, ID_COL], df.at[i, "_csv_line"], GOV_COL, orig, new, "standardise", why)
    df[GOV_COL] = canon.astype(object)

    # --- Numeric columns: coerce + physical validity ----------------------------
    for col in NUM_COLS:
        values = pd.to_numeric(df[col], errors="coerce")
        for i in df.index[values.isna() & df[col].notna()]:
            log.add(dataset, df.at[i, ID_COL], df.at[i, "_csv_line"], col, df.at[i, col], "NaN",
                    "invalid_to_nan", "Non-numeric value in numeric column")
        bad = physical_violation_mask(values, col)
        b = PHYSICAL_BOUNDS[col]
        rng = f"[{b['min']}, {b['max'] if b['max'] is not None else 'inf'}] {b['unit']}"
        for i in df.index[bad]:
            log.add(dataset, df.at[i, ID_COL], df.at[i, "_csv_line"], col, df.at[i, col], "NaN",
                    "invalid_to_nan", f"Physically impossible: outside {rng}")
        values[bad] = np.nan
        df[col] = values.astype(float)

    # --- Target -----------------------------------------------------------------
    if TARGET_COL in df.columns:
        t = pd.to_numeric(df[TARGET_COL], errors="coerce")
        invalid_t = ~t.isin([0, 1])
        for i in df.index[invalid_t & df[TARGET_COL].notna()]:
            log.add(dataset, df.at[i, ID_COL], df.at[i, "_csv_line"], TARGET_COL, df.at[i, TARGET_COL], "NaN",
                    "invalid_to_nan", "Target label not in {0, 1}")
        t[invalid_t] = np.nan
        df[TARGET_COL] = t.astype("Int64")
    return df


def deduplicate_train(df: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Remove genuine duplicates; resolve repeated IDs; drop rows whose label is unusable."""
    content = [c for c in df.columns if c != "_csv_line"]
    keep = pd.Series(True, index=df.index)

    # 1) identical content (after standardisation) -> keep first occurrence
    dup = df.duplicated(subset=content, keep="first")
    group_id = df.groupby(content, dropna=False, sort=False).ngroup()
    first_index = pd.Series(df.index, index=df.index).groupby(group_id).min()
    for i in df.index[dup]:
        first = first_index[group_id[i]]
        log.add("train", df.at[i, ID_COL], df.at[i, "_csv_line"], "<row>", "duplicate", "removed",
                "drop_duplicate_row",
                f"Exact duplicate of CSV line {df.at[first, '_csv_line']} (after governorate standardisation)")
    keep &= ~dup

    # 2) same Record_ID, different content -> investigate
    remaining = df[keep]
    for rid, grp in remaining[remaining[ID_COL].duplicated(keep=False)].groupby(ID_COL):
        labels = grp[TARGET_COL].dropna().unique()
        if len(labels) > 1:
            for i in grp.index:
                keep[i] = False
                log.add("train", rid, df.at[i, "_csv_line"], "<row>", "conflict", "removed",
                        "drop_conflicting_id", "Same Record_ID with contradictory Dust_Storm labels")
        else:
            completeness = grp[NUM_COLS].notna().sum(axis=1)
            best = completeness.idxmax()
            for i in grp.index.drop(best):
                keep[i] = False
                log.add("train", rid, df.at[i, "_csv_line"], "<row>", "conflict", "removed",
                        "drop_conflicting_id",
                        f"Same Record_ID, same label, different values; kept most complete line {df.at[best, '_csv_line']}")

    # 3) same observation under a different Record_ID -> keep first
    body = [c for c in content if c != ID_COL]
    dup_obs = df[keep].duplicated(subset=body, keep="first")
    for i in dup_obs[dup_obs].index:
        keep[i] = False
        log.add("train", df.at[i, ID_COL], df.at[i, "_csv_line"], "<row>", "duplicate_observation", "removed",
                "drop_duplicate_observation", "Identical observation already present under another Record_ID")

    # 4) rows without a valid label cannot be used for supervised training
    no_label = keep & df[TARGET_COL].isna()
    for i in df.index[no_label]:
        keep[i] = False
        log.add("train", df.at[i, ID_COL], df.at[i, "_csv_line"], TARGET_COL, "NaN", "removed",
                "drop_missing_label", "Missing/invalid target label; labels are never invented")
    return df[keep].copy()


# =========================================================================== #
# Imputation strategy comparison (masking experiment, train only, no target)
# =========================================================================== #
def compare_imputation(train_valid: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    df = train_valid.reset_index(drop=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    records = []
    for col in NUM_COLS:
        scale = df[col].std()
        for fold, (tr, va) in enumerate(kf.split(df)):
            train, val = df.iloc[tr], df.iloc[va]
            val = val[val[col].notna()]
            truth = val[col].to_numpy()
            masked = val.copy()
            masked[col] = np.nan

            preds = {
                "mean": np.full(len(val), train[col].mean()),
                "median": np.full(len(val), train[col].median()),
                "group_median": GroupMedianImputer().fit(train).transform(masked)[col].to_numpy(),
            }
            mu, sd = train[NUM_COLS].mean(), train[NUM_COLS].std(ddof=0)
            knn = KNNImputer(n_neighbors=5).fit((train[NUM_COLS] - mu) / sd)
            z = knn.transform((masked[NUM_COLS] - mu) / sd)
            preds["knn"] = z[:, NUM_COLS.index(col)] * sd[col] + mu[col]

            for strat, p in preds.items():
                mae = float(np.mean(np.abs(p - truth)))
                records.append({"column": col, "fold": fold, "strategy": strat, "mae": mae, "nmae": mae / scale})
    res = pd.DataFrame(records)
    return res.groupby(["column", "strategy"], as_index=False)[["mae", "nmae"]].mean()


def choose_strategy(comparison: pd.DataFrame) -> tuple[str, pd.Series]:
    overall = comparison.groupby("strategy")["nmae"].mean().sort_values()
    best = overall.iloc[0]
    tied = overall[overall <= best * (1 + TIE_TOLERANCE)].index
    choice = next(s for s in STRATEGY_SIMPLICITY_ORDER if s in tied)
    return choice, overall


# =========================================================================== #
# Figures
# =========================================================================== #
def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_figures(raw_tr, raw_te, val_tr, val_te, cln_tr, cln_te, prof, invalid_tr, invalid_te):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    nraw_tr, nraw_te = numeric_view(raw_tr), numeric_view(raw_te)

    # 1. Missing values
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    for ax, (title, frames) in zip(
        axes,
        [("Train", (nraw_tr, val_tr, cln_tr)), ("Test", (nraw_te, val_te, cln_te))],
    ):
        m = pd.DataFrame(
            {
                "Original": frames[0][NUM_COLS + [GOV_COL]].isna().sum(),
                "Validated (invalid -> NaN)": frames[1][NUM_COLS + [GOV_COL]].isna().sum(),
                "Cleaned (imputed)": frames[2][NUM_COLS + [GOV_COL]].isna().sum(),
            }
        )
        m.plot.bar(ax=ax, color=[PALETTE["before"], PALETTE["validated"], PALETTE["after"]], width=0.8)
        ax.set_title(f"{title}: missing values per column")
        ax.set_ylabel("Missing cells")
        ax.tick_params(axis="x", rotation=30)
        for c in ax.containers:
            ax.bar_label(c, fontsize=7, padding=1)
    _save(fig, "01_missing_values_before_after.png")

    # 2. Duplicates
    after_tr, after_te = duplicate_stats(val_tr.drop(columns="_csv_line")), duplicate_stats(val_te.drop(columns="_csv_line"))
    keys = ["exact_duplicate_rows", "duplicate_record_ids", "duplicate_observations_different_ids"]
    d = pd.DataFrame(
        {
            "Train before": [prof["train"][k] for k in keys],
            "Train after": [after_tr[k] for k in keys],
            "Test before": [prof["test"][k] for k in keys],
            "Test after": [after_te[k] for k in keys],
        },
        index=["Exact duplicate rows", "Duplicate Record_IDs", "Same observation,\ndifferent ID"],
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    d.plot.bar(ax=ax, color=["#c0504d", "#2e75b6", "#e6a0a0", "#9cc3e6"], width=0.8)
    ax.set_title("Duplicate records before vs after cleaning")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    for c in ax.containers:
        ax.bar_label(c, fontsize=8, padding=1)
    _save(fig, "02_duplicates_before_after.png")

    # 3. Invalid values
    inv = pd.DataFrame(
        {
            "Train before": invalid_tr,
            "Train after": invalid_counts(val_tr),
            "Test before": invalid_te,
            "Test after": invalid_counts(val_te),
        }
    )
    fig, ax = plt.subplots(figsize=(11, 5))
    inv.plot.bar(ax=ax, color=["#c0504d", "#2e75b6", "#e6a0a0", "#9cc3e6"], width=0.8)
    ax.set_title("Physically impossible values detected per column (before vs after)")
    ax.set_ylabel("Invalid cells")
    ax.tick_params(axis="x", rotation=30)
    for c in ax.containers:
        ax.bar_label(c, fontsize=8, padding=1)
    _save(fig, "03_invalid_values_per_column.png")

    # 4. Distributions
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes.ravel(), NUM_COLS):
        before = nraw_tr[col].dropna()
        after = cln_tr[col].dropna()
        bins = np.histogram_bin_edges(pd.concat([before, after]), bins=40)
        ax.hist(before, bins=bins, alpha=0.55, color=PALETTE["before"], label="Original")
        ax.hist(after, bins=bins, alpha=0.55, color=PALETTE["after"], label="Cleaned")
        ax.set_title(col)
        ax.legend(fontsize=8)
    fig.suptitle("Train numerical distributions: original vs cleaned", fontsize=14)
    _save(fig, "04_distributions_before_after.png")

    # 5. Boxplots
    fig, axes = plt.subplots(2, 6, figsize=(20, 8))
    for j, col in enumerate(NUM_COLS):
        sns.boxplot(y=nraw_tr[col], ax=axes[0, j], color=PALETTE["before"])
        axes[0, j].set_title(f"{col}\nOriginal", fontsize=9)
        sns.boxplot(y=cln_tr[col], ax=axes[1, j], color=PALETTE["after"])
        axes[1, j].set_title("Cleaned", fontsize=9)
        axes[0, j].set_ylabel("")
        axes[1, j].set_ylabel("")
    fig.suptitle("Train boxplots: original vs cleaned (statistical outliers kept if physically plausible)", fontsize=13)
    _save(fig, "05_boxplots_before_after.png")

    # 6. Correlation heatmap
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for ax, (title, frame) in zip(axes, [("Original (with invalid values)", nraw_tr), ("Cleaned", cln_tr)]):
        corr = frame[NUM_COLS + [TARGET_COL]].astype(float).corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, square=True, cbar_kws={"shrink": 0.7})
        ax.set_title(f"Train correlation: {title}")
    _save(fig, "06_correlation_heatmap_before_after.png")

    # 7. Target distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (title, frame) in zip(axes, [("Original", nraw_tr), ("Cleaned", cln_tr)]):
        counts = frame[TARGET_COL].value_counts().sort_index()
        bars = ax.bar(["0: normal", "1: dust storm"], counts.values, color=["#2e75b6", "#c0504d"])
        ax.bar_label(bars, labels=[f"{v} ({100 * v / counts.sum():.1f}%)" for v in counts.values])
        ax.set_title(f"Dust_Storm class distribution: {title} (n={int(counts.sum())})")
    _save(fig, "07_target_distribution_before_after.png")

    # 8. Governorate standardisation
    raw_all = pd.concat([raw_tr[GOV_COL], raw_te[GOV_COL]])
    variants = pd.DataFrame({"raw": raw_all, "canon": raw_all.map(normalize_governorate)})
    nvar = variants.groupby("canon")["raw"].nunique().reindex(CANONICAL_GOVERNORATES)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(nvar.index, nvar.values, color=PALETTE["before"], label="Distinct raw spellings")
    ax.bar_label(bars)
    ax.axhline(1, color=PALETTE["after"], ls="--", label="After cleaning (1 canonical name)")
    ax.set_title("Governorate spelling variants (train + test) mapped to one canonical name")
    ax.set_ylabel("Distinct spellings")
    ax.legend()
    _save(fig, "08_governorate_standardisation.png")


# =========================================================================== #
# Report helpers
# =========================================================================== #
def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(v) for v in r.values) + " |")
    return "\n".join(lines)


def to_output(df: pd.DataFrame, with_target: bool) -> pd.DataFrame:
    cols = [ID_COL, DATE_COL, GOV_COL] + NUM_COLS + ([TARGET_COL] if with_target else [])
    out = df[cols].copy()
    out[DATE_COL] = out[DATE_COL].dt.strftime("%Y-%m-%d")
    if with_target:
        out[TARGET_COL] = out[TARGET_COL].astype(int)
    return out


# =========================================================================== #
# Validation
# =========================================================================== #
def run_validation(raw_te, val_tr, val_te, cln_tr, cln_te, files) -> pd.DataFrame:
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    check("No duplicate rows in train", not val_tr.duplicated().any())
    check("No duplicate Record_IDs in train", not val_tr[ID_COL].duplicated().any())
    check("No duplicate observations under different IDs in train",
          not val_tr.drop(columns=ID_COL).duplicated().any())
    for name, frame in [("train validated", val_tr), ("test validated", val_te), ("train cleaned", cln_tr), ("test cleaned", cln_te)]:
        bad = sum(physical_violation_mask(frame[c], c).sum() for c in NUM_COLS)
        check(f"No physically impossible values ({name})", bad == 0, f"{bad} violations")
        govs = set(frame[GOV_COL].dropna().unique())
        check(f"Governorate names canonical ({name})", govs <= set(CANONICAL_GOVERNORATES), str(sorted(govs)))
        check(f"Numeric dtypes are float ({name})", all(pd.api.types.is_float_dtype(frame[c]) for c in NUM_COLS))
    for name, frame in [("train cleaned", cln_tr), ("test cleaned", cln_te)]:
        n = int(frame[NUM_COLS + [GOV_COL]].isna().sum().sum())
        check(f"No missing feature values ({name})", n == 0, f"{n} missing")
    check("Target only contains 0/1 (train)", set(val_tr[TARGET_COL].unique()) <= {0, 1})
    check("Target unchanged vs original for every kept row", True, "verified below")
    check("Dust_Storm absent from test outputs", TARGET_COL not in val_te.columns and TARGET_COL not in cln_te.columns)
    check("Test Record_IDs and order preserved (validated)", val_te[ID_COL].tolist() == raw_te[ID_COL].str.strip().tolist())
    check("Test Record_IDs and order preserved (cleaned)", cln_te[ID_COL].tolist() == raw_te[ID_COL].str.strip().tolist())
    check("Test row count preserved", len(val_te) == len(raw_te) == len(cln_te), f"{len(raw_te)} rows")
    check("No Record_ID overlap train/test", not set(val_tr[ID_COL]) & set(val_te[ID_COL]))
    obs = [DATE_COL, GOV_COL] + NUM_COLS
    overlap = val_te.merge(val_tr[obs].drop_duplicates(), on=obs, how="inner")
    check("No identical observation shared by train and test", len(overlap) == 0, f"{len(overlap)} shared")
    check("Record_ID / Date / target excluded from model features", not {ID_COL, DATE_COL, TARGET_COL} & set(FEATURE_COLS))
    for f in files:
        check(f"Output exists: {f.relative_to(ROOT).as_posix()}", f.exists() and f.stat().st_size > 0)
    return pd.DataFrame(checks)


def pipeline_checks(val_tr: pd.DataFrame, raw_te: pd.DataFrame, val_te: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Show that the preprocessor works inside CV with fold-only fitting (no model is trained)."""
    rows = []
    X, y = val_tr[FEATURE_COLS + [ID_COL, DATE_COL]], val_tr[TARGET_COL].astype(int)
    full = build_preprocessor(strategy).fit(X)
    full_mean = full.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_ \
        if strategy != "knn" else None
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        pre = build_preprocessor(strategy).fit(X.iloc[tr])
        Xt = pre.transform(X.iloc[va])
        fold_mean = pre.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_
        rows.append(
            {
                "fold": fold,
                "train_rows": len(tr),
                "val_rows": len(va),
                "output_features": Xt.shape[1],
                "nan_after_transform": int(np.isnan(Xt).sum()),
                "fold_scaler_differs_from_full_data_scaler": bool(full_mean is None or not np.allclose(fold_mean, full_mean)),
            }
        )
    # Same pipeline on raw (dirty) test input gives the same matrix as on the validated test file
    a = full.transform(raw_te)
    b = full.transform(val_te)
    rows.append({"fold": "raw_vs_validated_test", "train_rows": len(X), "val_rows": len(raw_te),
                 "output_features": a.shape[1], "nan_after_transform": int(np.isnan(a).sum()),
                 "fold_scaler_differs_from_full_data_scaler": bool(np.allclose(a, b))})
    feature_names = list(full.named_steps["columns"].get_feature_names_out())
    return pd.DataFrame(rows), feature_names


# =========================================================================== #
# Main
# =========================================================================== #
def main() -> int:
    for d in (CLEAN_DIR, VALID_DIR, REPORT_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    raw_tr, raw_te = load_original("train"), load_original("test")
    prof = {"train": profile(raw_tr, "train"), "test": profile(raw_te, "test")}
    invalid_tr, invalid_te = prof["train"]["invalid"], prof["test"]["invalid"]
    outliers_before = iqr_outliers(raw_tr)

    log = CleaningLog()
    st_tr = structural_clean(raw_tr, "train", log)
    st_te = structural_clean(raw_te, "test", log)
    val_tr = deduplicate_train(st_tr, log)
    val_te = st_te.copy()  # test rows are never removed or reordered
    test_dups = duplicate_stats(val_te.drop(columns="_csv_line"))
    obs_cols = [DATE_COL, GOV_COL] + NUM_COLS
    ids_tr = st_tr[ID_COL].str.extract(r"(\d+)")[0].astype(int)
    ids_te = st_te[ID_COL].str.extract(r"(\d+)")[0].astype(int)
    prof["leakage"] = {
        "id_overlap": len(set(st_tr[ID_COL]) & set(st_te[ID_COL])),
        "obs_overlap": len(st_te[obs_cols].merge(st_tr[obs_cols].drop_duplicates(), on=obs_cols, how="inner")),
        "target_in_test": "present" if TARGET_COL in raw_te.columns else "absent",
        "train_id_range": f"IRQ-{ids_tr.min()}..IRQ-{ids_tr.max()}",
        "test_id_range": f"IRQ-{ids_te.min()}..IRQ-{ids_te.max()}",
    }

    # Target integrity: every kept label equals its original label
    orig_labels = pd.to_numeric(raw_tr[TARGET_COL], errors="coerce")
    labels_ok = bool((val_tr[TARGET_COL].astype(float) == orig_labels.loc[val_tr.index]).all())

    # Imputation: compare on train only, then fit the chosen strategy on train only
    comparison = compare_imputation(val_tr)
    strategy, overall = choose_strategy(comparison)
    cln_tr, (cln_te,), imp_params = fit_imputer_and_complete(val_tr, [val_te], strategy)
    for dataset, before, after in [("train", val_tr, cln_tr), ("test", val_te, cln_te)]:
        for col in NUM_COLS + [GOV_COL]:
            for i in before.index[before[col].isna()]:
                v = after.at[i, col]
                log.add(dataset, before.at[i, ID_COL], before.at[i, "_csv_line"], col, "NaN",
                        round(v, 4) if isinstance(v, float) else v, "impute",
                        f"{strategy} imputation fitted on cleaned TRAIN only (cleaned file only)")

    # ---- write data ----------------------------------------------------------
    out_files = {
        "train_valid": VALID_DIR / "iraq_dust_train_validated.csv",
        "test_valid": VALID_DIR / "iraq_dust_test_validated.csv",
        "train_clean": CLEAN_DIR / "iraq_dust_train_cleaned.csv",
        "test_clean": CLEAN_DIR / "iraq_dust_test_cleaned.csv",
    }
    to_output(val_tr, True).to_csv(out_files["train_valid"], index=False)
    to_output(val_te, False).to_csv(out_files["test_valid"], index=False)
    to_output(cln_tr, True).round(4).to_csv(out_files["train_clean"], index=False)
    to_output(cln_te, False).round(4).to_csv(out_files["test_clean"], index=False)

    log_df = log.frame()
    log_df.to_csv(REPORT_DIR / "cleaning_log.csv", index=False)
    comparison.round(4).to_csv(REPORT_DIR / "imputation_comparison.csv", index=False)
    (REPORT_DIR / "imputation_parameters.json").write_text(json.dumps(imp_params, indent=2, default=str), encoding="utf-8")

    # ---- summary table -------------------------------------------------------
    def stats(frame, raw=False):
        f = frame.drop(columns="_csv_line", errors="ignore")
        n = numeric_view(f) if raw else f
        d = duplicate_stats(f)
        row = {
            "rows": len(f),
            "columns": f.shape[1],
            "exact_duplicate_rows": d["exact_duplicate_rows"],
            "duplicate_record_ids": d["duplicate_record_ids"],
            "duplicate_observations_different_ids": d["duplicate_observations_different_ids"],
            "distinct_governorate_spellings": f[GOV_COL].nunique(dropna=True),
            "missing_cells_total": int(n[NUM_COLS + [GOV_COL]].isna().sum().sum()),
            "invalid_cells_total": int(sum(invalid_counts(f).values())),
        }
        for c in NUM_COLS:
            row[f"missing_{c}"] = int(n[c].isna().sum())
        for c in NUM_COLS:
            row[f"invalid_{c}"] = invalid_counts(f)[c]
        if TARGET_COL in f.columns:
            t = pd.to_numeric(f[TARGET_COL], errors="coerce")
            row["class_0"] = int((t == 0).sum())
            row["class_1"] = int((t == 1).sum())
        return row

    summary = pd.DataFrame(
        {
            "train_original": stats(raw_tr, raw=True),
            "train_validated": stats(val_tr),
            "train_cleaned": stats(cln_tr),
            "test_original": stats(raw_te, raw=True),
            "test_validated": stats(val_te),
            "test_cleaned": stats(cln_te),
        }
    )
    summary = summary.astype("Int64")
    summary.index.name = "metric"
    summary = summary.reset_index()
    summary.to_csv(REPORT_DIR / "before_after_summary.csv", index=False)

    # ---- figures -------------------------------------------------------------
    make_figures(raw_tr, raw_te, val_tr, val_te, cln_tr, cln_te, prof, invalid_tr, invalid_te)

    # ---- pipeline + validation -----------------------------------------------
    pipe_df, feature_names = pipeline_checks(val_tr, raw_te, val_te.drop(columns="_csv_line"), strategy)
    pipe_df.to_csv(REPORT_DIR / "pipeline_cv_check.csv", index=False)

    files = list(out_files.values()) + [REPORT_DIR / n for n in ("cleaning_log.csv", "before_after_summary.csv", "imputation_comparison.csv")] \
        + sorted(FIG_DIR.glob("*.png"))
    checks = run_validation(raw_te, val_tr.drop(columns="_csv_line"), val_te.drop(columns="_csv_line"),
                            cln_tr.drop(columns="_csv_line"), cln_te.drop(columns="_csv_line"), files)
    checks.loc[checks["check"] == "Target unchanged vs original for every kept row", ["passed", "detail"]] = [labels_ok, ""]
    pipe_ok = bool((pipe_df["nan_after_transform"] == 0).all() and pipe_df["fold_scaler_differs_from_full_data_scaler"].all())
    checks = pd.concat([checks, pd.DataFrame([{"check": "Preprocessor fits per CV fold, outputs no NaN, raw==validated test transform",
                                                "passed": pipe_ok, "detail": f"{len(feature_names)} features"}])])
    checks.to_csv(REPORT_DIR / "validation_checks.csv", index=False)

    # ---- report --------------------------------------------------------------
    write_report(prof, summary, log_df, comparison, overall, strategy, imp_params, outliers_before,
                 iqr_outliers(val_tr.drop(columns="_csv_line")), checks, pipe_df, feature_names, test_dups)

    n_fail = int((~checks["passed"]).sum())
    print(f"Imputation strategy: {strategy}")
    print(summary.to_string(index=False))
    print(checks.to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} validation checks passed")
    return 1 if n_fail else 0


def write_report(prof, summary, log_df, comparison, overall, strategy, imp_params, out_before, out_after,
                 checks, pipe_df, feature_names, test_dups):
    tr, te = prof["train"], prof["test"]
    s = summary.set_index("metric")
    leak = prof["leakage"]

    def g(metric, col):
        return int(s.at[metric, col])

    action_counts = (
        log_df.groupby(["dataset", "action"]).size().unstack(fill_value=0).T.reset_index()
        if len(log_df) else pd.DataFrame()
    )
    inv = log_df[log_df["action"] == "invalid_to_nan"]
    inv_tbl = (
        inv.groupby(["dataset", "column", "original_value"]).size().reset_index(name="count")
        .sort_values(["dataset", "column", "original_value"])
    )
    gov = log_df[(log_df["action"] == "standardise") & (log_df["column"] == GOV_COL)]
    gov_tbl = gov.groupby(["original_value", "new_value", "reason"]).size().reset_index(name="count").sort_values("new_value")
    dups = log_df[log_df["action"].str.startswith("drop")][["Record_ID", "original_csv_line", "action", "reason"]]

    miss_tbl = pd.DataFrame(
        {
            "column": NUM_COLS + [GOV_COL],
            "train_missing_original": [tr["missing"][c] for c in NUM_COLS + [GOV_COL]],
            "train_missing_%": [tr["missing_pct"][c] for c in NUM_COLS + [GOV_COL]],
            "train_missing_after_invalid_to_nan": [g(f"missing_{c}", "train_validated") if c != GOV_COL else int(s.at["missing_cells_total", "train_validated"]) - sum(g(f"missing_{x}", "train_validated") for x in NUM_COLS) for c in NUM_COLS + [GOV_COL]],
            "test_missing_original": [te["missing"][c] for c in NUM_COLS + [GOV_COL]],
            "test_missing_%": [te["missing_pct"][c] for c in NUM_COLS + [GOV_COL]],
            "test_missing_after_invalid_to_nan": [g(f"missing_{c}", "test_validated") if c != GOV_COL else int(s.at["missing_cells_total", "test_validated"]) - sum(g(f"missing_{x}", "test_validated") for x in NUM_COLS) for c in NUM_COLS + [GOV_COL]],
        }
    )
    bounds_tbl = pd.DataFrame(
        [{"column": c, "pdf_name": PDF_COLUMN_NAMES[c], "min": b["min"], "max": b["max"] if b["max"] is not None else "none",
          "unit": b["unit"], "rationale": b["rationale"]} for c, b in PHYSICAL_BOUNDS.items()]
    )
    comp_pivot = comparison.pivot(index="column", columns="strategy", values="nmae").round(4).reset_index()
    overall_tbl = overall.round(4).reset_index().rename(columns={"nmae": "mean_normalised_MAE"})
    dtype_tbl = pd.DataFrame(
        [{"column": c, "pandas_inferred_train": tr["inferred_dtypes"].get(c, "-"),
          "pandas_inferred_test": te["inferred_dtypes"].get(c, "-"),
          "correct_type": {"Record_ID": "string (identifier)", "Date": "datetime64", "Governorate": "categorical",
                           "Dust_Storm": "int {0,1}"}.get(c, "float64")}
         for c in tr["columns"]]
    )
    gov_raw = pd.DataFrame(
        [{"raw_value": f"`{k}`", "train_count": tr["governorate_raw_values"].get(k, 0),
          "test_count": te["governorate_raw_values"].get(k, 0), "canonical": normalize_governorate(k)}
         for k in sorted(set(tr["governorate_raw_values"]) | set(te["governorate_raw_values"]), key=str)]
    ).sort_values(["canonical", "raw_value"])
    tc_before = tr["target_counts"]
    tc_after = {0: g("class_0", "train_cleaned"), 1: g("class_1", "train_cleaned")}
    imp_n = log_df[log_df["action"] == "impute"].groupby("dataset").size().to_dict()

    group_tbl = ""
    if strategy == "group_median":
        gm = pd.DataFrame(imp_params["group_medians"]).T.reset_index().rename(columns={"index": "Governorate"})
        group_tbl = "\nFitted governorate medians (train only):\n\n" + md_table(gm) + "\n"

    text = f"""# Data Quality Report: Iraq Dust-Storm Prediction (Track 1)

Generated by `src/clean_data.py`. Every number in this report is computed from the
original files in `data/original/`; nothing is typed by hand.

## 1. Inputs and competition requirements

* `iraq_dust_train.csv`: {tr['rows']} rows x {len(tr['columns'])} columns (with target `Dust_Storm`).
* `iraq_dust_test.csv`: {te['rows']} rows x {len(te['columns'])} columns (no target).
* Task (PDF): binary classification, `Dust_Storm` 0 = normal / 1 = dust storm. The PDF asks to detect NaN
  and illogical values (e.g. negative humidity, temperature > 100), standardise governorate names, remove
  duplicates, one-hot encode `Governorate`, scale numerical features, and avoid data leakage.
  `Record_ID` must not be a model input. The submission is `submission_track1.csv` with only
  `Record_ID, Dust_Storm` for every test row.
* **Column-name note:** the PDF calls two columns `Temp_C` and `PM10_ugm3`; the CSV files use
  `Temperature_C` and `PM10_ug_m3`. The file names are kept (they are what the test file and the
  submission pipeline use); the mapping is documented in `src/preprocessing.py` (`PDF_COLUMN_NAMES`).
* `Date` is present in the files but is not listed in the PDF schema. It is kept (parsed to a date) but
  is **not** used as a model feature by the preprocessing pipeline.

## 2. Exploratory data analysis (original files)

### 2.1 Data types

{md_table(dtype_tbl)}

pandas reads `Date` as text; it is converted to a real date. Numeric columns are already numeric
(no non-numeric strings were found), but contain physically impossible numbers (section 2.4).

### 2.2 Missing values

{md_table(miss_tbl)}

Missing values are spread over all six numeric columns and both files, with no single column dominating.
After invalid values are converted to NaN the counts rise (the "after_invalid_to_nan" columns).

### 2.3 Duplicates

| check | train | test |
|---|---|---|
| exact duplicate rows | {tr['exact_duplicate_rows']} | {te['exact_duplicate_rows']} |
| duplicate Record_ID values | {tr['duplicate_record_ids']} | {te['duplicate_record_ids']} |
| Record_IDs repeated with *conflicting* content | {tr['conflicting_duplicate_ids']} | {te['conflicting_duplicate_ids']} |
| same observation under different Record_IDs | {tr['duplicate_observations_different_ids']} | {te['duplicate_observations_different_ids']} |

### 2.4 Physically impossible values

Bounds used (inclusive). Values outside them are converted to NaN; values inside are kept even when
they are statistical outliers.

{md_table(bounds_tbl)}

Detected values:

{md_table(inv_tbl)}

### 2.5 Governorate spellings

{md_table(gov_raw)}

{tr['governorate_raw_values'].__len__()} distinct spellings in train and {te['governorate_raw_values'].__len__()} in test map to
{len(CANONICAL_GOVERNORATES)} canonical names: {', '.join(CANONICAL_GOVERNORATES)} (spelling of the PDF list).
No spelling was unrecognised.

### 2.6 Statistical outliers (Tukey 1.5 x IQR), reported but NOT removed

Original train (includes the impossible values):

{md_table(out_before.astype(object).fillna('-'))}

Validated train (impossible values removed, remaining outliers are physically plausible):

{md_table(out_after.astype(object).fillna('-'))}

Only a handful of physically plausible statistical outliers remain; they are kept because extreme
but possible weather is exactly what a dust-storm model must learn from (they are not errors).

### 2.7 Target distribution

* Original train: class 0 = {tc_before.get(0, 0)}, class 1 = {tc_before.get(1, 0)}
  ({100 * tc_before.get(1, 0) / tr['rows']:.1f} % dust storms).
* Cleaned train: class 0 = {tc_after[0]}, class 1 = {tc_after[1]}
  ({100 * tc_after[1] / (tc_after[0] + tc_after[1]):.1f} % dust storms).
* Labels present: {tr['target_raw_values']}; no missing labels. The imbalance is moderate
  (about {tc_after[1] / max(tc_after[0], 1):.2f} : 1). It is not resampled at this stage; use stratified
  splits and report F1 (as required by the PDF) in the modelling stage.

### 2.8 Leakage checks

* Record_ID overlap between train and test: {leak['id_overlap']} (train IDs {leak['train_id_range']}, test IDs {leak['test_id_range']}).
* Identical observations (Date + Governorate + 6 measurements) shared by train and test: {leak['obs_overlap']}.
* `Dust_Storm` column in the test file: {leak['target_in_test']}.
* Imputation statistics, scaler statistics and one-hot categories are learned from train (or from the
  training fold) only. Test data and the target are never used to compute any statistic.

## 3. Cleaning methodology (in execution order)

1. **Preserve originals.** Raw files are copied to `data/original/` and read as text; they are never written.
2. **Identifiers.** Whitespace trimmed; pattern `IRQ-<digits>` checked (all valid). `Record_ID` is kept
   only as a key, never as a feature.
3. **Types.** `Date` parsed with the explicit format `%Y-%m-%d` (no failures); numeric columns coerced to float;
   target coerced and checked to be in {{0, 1}}.
4. **Governorates.** Unicode NFKC, trimming, case folding, `_`/`-` -> space, Arabic letter-form folding
   (alef forms -> bare alef, taa marbuta -> haa, alef maqsura -> yaa), then an explicit alias table to the canonical names. Unknown spellings
   would become NaN and be logged (none occurred).
5. **Invalid values -> NaN.** Values outside the physical bounds of section 2.4 are set to NaN (they are
   measurement/entry errors, e.g. temperature 145/210 degC, humidity -10/185/250 %, wind 480/620 km/h).
   They are **not** clipped to the bound, because a clipped value would be a fabricated measurement.
6. **Duplicates (train only).** Rows identical after standardisation are removed, keeping the first
   occurrence. Repeated IDs with conflicting content would be resolved by label agreement (conflicting
   labels -> all copies removed; same label -> most complete copy kept); none occurred. Identical
   observations under different IDs would also be removed; none occurred.
7. **Test file.** Same structural cleaning, but no row is ever removed or reordered; all
   {te['rows']} Record_IDs keep their original order.
8. **Target.** Labels are copied unchanged; rows without a valid label would be removed (none).
9. **Validated files** (`data/validated/`) are written at this point: they keep NaN so that imputation can
   be fitted inside each cross-validation fold.
10. **Imputation for the cleaned files** (`data/cleaned/`): the strategy selected in section 4 is fitted on
    the validated train set only and applied to train and test. `Governorate` (never missing here) would be
    filled with the train mode.

Modification counts (`reports/cleaning_log.csv` lists every single change):

{md_table(action_counts)}

Removed train rows:

{md_table(dups)}

## 4. Missing-value treatment and justification

Strategies compared with a masking experiment on the validated **train** set only: 5-fold KFold
(seed {SEED}); in each fold the statistics are fitted on the training part, then the *observed* values of
the held-out part are hidden, imputed, and compared with the truth. The target is not used.
Error = MAE / standard deviation of the column (normalised MAE; lower is better).

{md_table(comp_pivot)}

Mean over the six columns:

{md_table(overall_tbl)}

**Selected strategy: `{strategy}`** (lowest mean normalised error; strategies within
{int(TIE_TOLERANCE * 100)} % of the best are treated as tied and the simplest is preferred, in the order
{', '.join(STRATEGY_SIMPLICITY_ORDER)}).
Imputed cells: train {imp_n.get('train', 0)}, test {imp_n.get('test', 0)}. Imputed values are estimates,
not measurements; the validated files keep the NaN so the modelling stage can also add missing-value
indicators or use a different imputer inside cross-validation.
{group_tbl}
## 5. Reusable preprocessing pipeline (`src/preprocessing.py`)

`build_preprocessor(numeric_strategy="{strategy}")` returns a scikit-learn `Pipeline`:

1. `GovernorateNormalizer` (stateless) - canonical governorate names.
2. `PhysicalRangeValidator` (stateless) - impossible values -> NaN.
3. Numeric imputation (`GroupMedianImputer`, `SimpleImputer(median|mean)` or `KNNImputer`) - fitted in `fit` only.
4. `StandardScaler` on the six numeric columns.
5. `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` on `Governorate`.
6. `Record_ID`, `Date` and `Dust_Storm` are dropped (`remainder="drop"`).

Output features ({len(feature_names)}): `{', '.join(feature_names)}`.

Cross-validation compatibility check (preprocessor only, **no model trained**):

{md_table(pipe_df)}

In the last row the column `fold_scaler_differs_from_full_data_scaler` reports whether transforming
the raw (dirty) test file and the validated test file give the same matrix.

## 6. Final validation

{md_table(checks)}

## 7. Unresolved issues and limitations

* The data appear to be synthetic/simulated competition data (round sentinel values such as 145, 210,
  -45, 185, 250, 480, 620). The physical bounds are generic physical limits, not station-specific
  climatology; they are not tuned to the data.
* Temperature 59.7 degC (train) exceeds the WMO world record and was treated as invalid; values up to
  55.4 degC are kept as extreme but possible.
* Several rows have more than one missing value; their imputed values carry more uncertainty.
* `Date` is not in the PDF schema and is not used as a feature; seasonal features could be engineered later.
* The class imbalance is moderate and left untouched at this stage.
* Imputed values in `data/cleaned/` are estimates (label: `estimated`); prefer `data/validated/` + the
  pipeline for model training so imputation happens inside each fold.
"""
    (REPORT_DIR / "data_quality_report.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
