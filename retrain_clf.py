# retrain_clf.py
"""
Retrain a CLEAN classification model for Good Investment prediction.

Key properties:
- No target leakage
- Good_Investment_clean label computed using city-level price percentiles from TRAIN SPLIT only
- Balanced classification using class weights
- Feature engineering: amenities binary, age_of_property, amenities_count, numeric fields, lowercase categorical
- Saves (dv, clf, amenity_vocab, features, meta) → Models/best_clf.pkl
"""

import os
import json
import pickle
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.ensemble import RandomForestClassifier

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False


# -------------------------------
# PATHS
# -------------------------------
ROOT = Path(".")
DATA_PATH = ROOT / "Data_file" / "india_housing_prices.csv"
MODELS_DIR = ROOT / "Models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = MODELS_DIR / "best_clf.pkl"
META_PATH = MODELS_DIR / "best_clf_meta.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
PCT_THRESHOLD = 0.40   # defines "good price" ≤ 40th percentile within city


# -------------------------------
# LOAD & CLEAN DATA
# -------------------------------
def load_clean_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # normalize column names
    df.columns = df.columns.str.strip().str.lower()

    # normalize strings to lowercase
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().str.lower()

    # canonicalize amenities list
    if "amenities" in df.columns:
        df["amenities"] = df["amenities"].fillna("").apply(
            lambda s: ", ".join(sorted({x.strip().lower() for x in s.split(",") if x.strip()}))
        )

    return df


# -------------------------------
# FEATURE ENGINEERING
# -------------------------------
def expand_amenities(df: pd.DataFrame):
    """Create amenity__token binary columns."""
    if "amenities" not in df.columns:
        return [], df

    all_am = set()
    for row in df["amenities"].dropna():
        for a in [x.strip().lower() for x in row.split(",") if x.strip()]:
            all_am.add(a)

    all_am = sorted(all_am)

    for amen in all_am:
        col = f"amenity__{amen.replace(' ', '_')}"
        df[col] = df["amenities"].apply(lambda s: 1 if amen in s.split(",") else 0)

    return all_am, df


def build_features(df: pd.DataFrame):
    """Build non-leaking numerical + categorical + amenity binary features"""

    # Numeric conversion
    numeric_cols = ["size_in_sqft", "bhk", "year_built", "floor_no", "total_floors"]
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # Age of property
    now = datetime.now().year
    df["age_of_property"] = df["year_built"].apply(
        lambda y: float(now - int(y)) if y > 0 else 0.0
    )

    # Amenities count
    df["amenities_count"] = df["amenities"].apply(
        lambda s: len([x for x in s.split(",") if x.strip()])
    )

    # Binary amenities
    amen_list, df = expand_amenities(df)

    base_features = [
        "state", "city", "locality",
        "property_type", "furnished_status",
        "size_in_sqft", "bhk", "year_built",
        "floor_no", "total_floors",
        "age_of_property", "amenities_count"
    ]
    
    amen_cols = [f"amenity__{a.replace(' ', '_')}" for a in amen_list]
    features = base_features + amen_cols

    X_dicts = df[features].to_dict(orient="records")

    return df, X_dicts, features, amen_list


# -------------------------------
# LABEL ENGINEERING (LEAKAGE FREE)
# -------------------------------
def build_label(train_df: pd.DataFrame, full_df: pd.DataFrame):
    """
    Creates Good_Investment_clean without leakage:

    Good price rule: price_in_lakhs <= city-level percentile (PCT_THRESHOLD),
    computed ONLY from training set.

    Multi rule: (good_price_rule) & (bhk >= 3 OR ready_to_move)
    """

    df = full_df.copy()

    # City percentile thresholds from TRAIN ONLY
    city_groups = train_df.groupby("city")["price_in_lakhs"]
    city_thresholds = city_groups.quantile(PCT_THRESHOLD)

    # Merge thresholds back
    df = df.merge(
        city_thresholds.rename("city_threshold"), 
        how="left",
        left_on="city",
        right_index=True
    )

    # Global fallback
    global_thresh = float(train_df["price_in_lakhs"].quantile(PCT_THRESHOLD))
    df["city_threshold"] = df["city_threshold"].fillna(global_thresh)

    # Price-based rule
    df["good_price_rule"] = (df["price_in_lakhs"] <= df["city_threshold"]).astype(int)

    # Extra signals
    df["ready_flag"] = df["availability_status"].astype(str).str.contains("ready", case=False, na=False).astype(int)
    df["bhk_flag"] = (df["bhk"] >= 3).astype(int)

    df["good_multi"] = (
        (df["good_price_rule"] == 1) &
        ((df["ready_flag"] == 1) | (df["bhk_flag"] == 1))
    ).astype(int)

    df["good_investment_clean"] = df["good_multi"].astype(int)

    return df["good_investment_clean"].values


# -------------------------------
# TRAINING
# -------------------------------
def main():

    print("\nLoading dataset...")
    df = load_clean_df(DATA_PATH)
    if "price_in_lakhs" not in df.columns:
        raise ValueError("Dataset missing target column 'price_in_lakhs'")

    # Train-test split BEFORE label generation
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    df_train_split = df.iloc[train_idx]
    df_test_split  = df.iloc[test_idx]

    print("Building leakage-free labels...")
    y_full = build_label(df_train_split, df)
    y = y_full

    print("Engineering features...")
    df_feat, X_dicts, features, amen_list = build_features(df)

    print("Encoding features with DictVectorizer...")
    dv = DictVectorizer(sparse=False)
    X = dv.fit_transform(X_dicts)

    # Match encoded train/test splits
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Compute class weights for imbalance
    print("Computing class weights...")
    classes = np.unique(y_train)
    cw_arr = compute_class_weight("balanced", classes=classes, y=y_train)
    cw = {int(cls): float(w) for cls, w in zip(classes, cw_arr)}
    print("Class weights:", cw)

    # Choose classifier
    if _HAS_XGB:
        print("Training XGBClassifier...")
        clf = XGBClassifier(
            n_estimators=350,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=RANDOM_STATE,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=cw.get(1, 1.0)
        )
    else:
        print("Training RandomForestClassifier...")
        clf = RandomForestClassifier(
            n_estimators=500,
            random_state=RANDOM_STATE,
            class_weight=cw,
            n_jobs=-1
        )

    clf.fit(X_train, y_train)

    # --------------------
    # EVALUATION
    # --------------------
    print("\nEvaluating classifier...")
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1  = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)

    print("\n--- CLASSIFIER METRICS ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # --------------------
    # SAVE PIPELINE
    # --------------------
    meta = {
        "n_rows": int(len(df)),
        "feature_count": int(X.shape[1]),
        "class_weights": cw,  # already JSON-safe
        "amenity_vocab_size": len(amen_list),
        "metrics": {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "roc_auc": float(auc)
        }
    }

    pipeline = {
        "dv": dv,
        "clf": clf,
        "features": features,
        "amenity_vocab": amen_list,
        "meta": meta
    }

    print(f"\nSaving classifier pipeline → {OUT_PATH}")
    with open(OUT_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Saving metadata → {META_PATH}")
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print("\nRetraining complete.\n")


# -------------------------------
# EXECUTE
# -------------------------------
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
