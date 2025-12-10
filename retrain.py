# retrain_kmeans.py
"""
Retrain pipeline with KMeans segmentation + per-cluster regressors.
Saves Models/kmeans_pipeline.pkl containing (dv, svd, kmeans, cluster_models, meta)
"""

import os
from pathlib import Path
from datetime import datetime
import pickle
import json
import math
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, silhouette_score
from sklearn.ensemble import RandomForestRegressor

# try xgboost
try:
    from xgboost import XGBRegressor
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

ROOT = Path(".")
DATA_PATH = ROOT / "Data_file" / "india_housing_prices.csv"
MODELS_DIR = ROOT / "Models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = MODELS_DIR / "kmeans_pipeline.pkl"
META_PATH = MODELS_DIR / "kmeans_pipeline_meta.json"

RANDOM_STATE = 42

# -------------------------
# Utility and feature functions (reuse the non-leaking feature engineering)
# -------------------------
def load_and_prepare_df(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p)
    # lowercase columns for consistency
    df.columns = df.columns.str.strip().str.lower()
    # standardize string columns and lowercase values (training uses lowercase)
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().str.lower()

    # canonicalize amenities
    if "amenities" in df.columns:
        df["amenities"] = df["amenities"].fillna("").apply(
            lambda s: ", ".join(sorted({p.strip().lower() for p in str(s).split(",") if p.strip()}))
        )
    return df

def expand_amenities_binary(df: pd.DataFrame):
    # get list of unique amenity tokens
    if "amenities" not in df.columns:
        return [], df
    all_amen = set()
    for row in df["amenities"].dropna().astype(str):
        for a in [p.strip().lower() for p in row.split(",") if p.strip()]:
            all_amen.add(a)
    all_amen = sorted(all_amen)
    # create amenity__<token> columns
    for amen in all_amen:
        col = f"amenity__{amen.replace(' ', '_')}"
        df[col] = df["amenities"].apply(lambda s: 1 if amen in str(s).split(",") else 0)
    return all_amen, df

def build_feature_dicts(df: pd.DataFrame):
    # numeric columns
    num_cols = ["size_in_sqft", "bhk", "year_built", "floor_no", "total_floors"]
    for c in num_cols:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # age_of_property
    cur_year = datetime.now().year
    df["age_of_property"] = df["year_built"].apply(lambda y: float(cur_year - int(y)) if (pd.notna(y) and float(y) > 0) else 0.0)

    # amenities_count
    if "amenities" in df.columns:
        df["amenities_count"] = df["amenities"].apply(lambda s: len([p for p in str(s).split(",") if p.strip()]))
    else:
        df["amenities_count"] = 0

    # expand amenity binaries
    amen_list, df = expand_amenities_binary(df)

    # chosen feature list (non-leaking)
    base_features = [
        "state", "city", "locality", "property_type", "furnished_status",
        "size_in_sqft", "bhk", "year_built", "floor_no", "total_floors",
        "age_of_property", "amenities_count"
    ]
    amen_cols = [f"amenity__{a.replace(' ', '_')}" for a in amen_list]
    features = base_features + amen_cols

    # build dicts for DV
    X_dicts = df[features].to_dict(orient="records")
    return df, X_dicts, features, amen_list

# -------------------------
# Main retraining flow
# -------------------------
def train_clustered_pipeline():
    print("Loading data...")
    df = load_and_prepare_df(DATA_PATH)
    if df.shape[0] == 0:
        raise SystemExit("No data found")

    if "price_in_lakhs" not in df.columns:
        raise SystemExit("Target 'price_in_lakhs' not present")

    y = df["price_in_lakhs"].astype(float).values

    # build features
    df_feat, X_dicts, features, amen_list = build_feature_dicts(df)
    print(f"Built features. Total features including amenity binaries: {len(features)}")

    # DictVectorizer encode
    dv = DictVectorizer(sparse=False)
    X = dv.fit_transform(X_dicts)
    print("Encoded X shape:", X.shape)

    # Reduce dimensionality for clustering
    n_components = min(50, max(10, X.shape[1] // 10))
    print(f"Using TruncatedSVD with n_components={n_components} for kmeans input")
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    X_reduced = svd.fit_transform(X)
    print("Reduced X shape:", X_reduced.shape)

    # choose k using silhouette (only if dataset not huge; subsample if needed)
    K_RANGE = list(range(3, 13))
    best_k = None
    best_sil = -1.0
    print("Evaluating k in", K_RANGE)
    # sample for silhouette scoring to save time
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_reduced), size=min(5000, len(X_reduced)), replace=False)
    X_sample = X_reduced[sample_idx]
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_sample)
        try:
            sil = silhouette_score(X_sample, labels)
        except Exception:
            sil = -1.0
        print(f"k={k} silhouette={sil:.4f}")
        if sil > best_sil:
            best_sil = sil
            best_k = k

    if best_k is None:
        best_k = 8  # fallback
    print(f"Selected k = {best_k} (silhouette={best_sil:.4f})")

    # train final kmeans on full reduced X
    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=20)
    cluster_labels = kmeans.fit_predict(X_reduced)
    print("KMeans fit; cluster counts:", np.bincount(cluster_labels))

    # split into train/test preserving distribution
    idx = np.arange(len(X))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=RANDOM_STATE, stratify=cluster_labels)

    # Baseline: global regressor for comparison
    print("Training global baseline regressor on full data for benchmark...")
    if _HAS_XGB:
        global_model = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE, verbosity=0, objective='reg:squarederror')
    else:
        global_model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    global_model.fit(X[train_idx], y[train_idx])
    global_preds = global_model.predict(X[test_idx])
    global_rmse = mean_squared_error(y[test_idx], global_preds, squared=False)
    print(f"Global baseline RMSE on test: {global_rmse:.4f} lakhs")

    # Train one model per cluster
    cluster_models = {}
    cluster_meta = {}
    per_cluster_rmse = []
    for c in range(best_k):
        # choose indices in train and test for this cluster
        train_c = train_idx[cluster_labels[train_idx] == c]
        test_c = test_idx[cluster_labels[test_idx] == c]
        n_train_c = len(train_c)
        n_test_c = len(test_c)
        cluster_meta[c] = {"n_train": n_train_c, "n_test": n_test_c}
        if n_train_c < 50:
            # too small, fallback to global model for this cluster
            cluster_models[c] = global_model
            cluster_meta[c]["used_global"] = True
            per_cluster_rmse.append(float(global_rmse))
            print(f"Cluster {c}: too small (n_train={n_train_c}), using global model")
            continue

        # train model on X[train_c]
        if _HAS_XGB:
            mdl = XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=6, random_state=RANDOM_STATE, verbosity=0, objective='reg:squarederror')
        else:
            mdl = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
        mdl.fit(X[train_c], y[train_c])
        cluster_models[c] = mdl
        # evaluate on cluster test set if available, else on global test fallback
        if n_test_c > 0:
            preds_c = mdl.predict(X[test_c])
            rmse_c = mean_squared_error(y[test_c], preds_c, squared=False)
            per_cluster_rmse.append(float(rmse_c))
            cluster_meta[c]["rmse_test"] = float(rmse_c)
            print(f"Cluster {c}: train={n_train_c} test={n_test_c} rmse={rmse_c:.4f}")
        else:
            # no test rows in cluster; evaluate on all test rows
            preds_all = mdl.predict(X[test_idx])
            rmse_all = mean_squared_error(y[test_idx], preds_all, squared=False)
            per_cluster_rmse.append(float(rmse_all))
            cluster_meta[c]["rmse_test"] = float(rmse_all)
            print(f"Cluster {c}: train={n_train_c} test=0  rmse_on_alltest={rmse_all:.4f}")

    # compute weighted average RMSE of cluster approach on test set
    # predict each test sample using its cluster model
    y_pred_cluster = np.zeros_like(y[test_idx], dtype=float)
    for i, tid in enumerate(test_idx):
        c = cluster_labels[tid]
        mdl = cluster_models[c]
        y_pred_cluster[i] = mdl.predict(X[tid].reshape(1, -1))[0]

    cluster_rmse = mean_squared_error(y[test_idx], y_pred_cluster, squared=False)
    print(f"Clustered-model RMSE on test: {cluster_rmse:.4f} lakhs")

    # Save pipeline
    pipeline = {
        "dv": dv,
        "svd": svd,
        "kmeans": kmeans,
        "cluster_models": cluster_models,  # dict: cluster_id -> model
        "global_model": global_model,
        "meta": {
            "best_k": int(best_k),
            "silhouette": float(best_sil),
            "global_rmse": float(global_rmse),
            "cluster_rmse": float(cluster_rmse),
            "n_rows": int(len(X)),
            "features": features,
            "amenities_vocab_size": len(amen_list)
        }
    }

    with open(OUT_PATH, "wb") as f:
        pickle.dump(pipeline, f)

    # Save meta json
    meta = pipeline["meta"]
    meta["cluster_meta"] = cluster_meta
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2, default=int)

    print("Saved pipeline to:", OUT_PATH)
    print("Done.")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    train_clustered_pipeline()
