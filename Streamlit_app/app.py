# app.py
"""
Streamlit app that uses the KMeans segmented pipeline saved by retrain_kmeans.py.
Expects Models/kmeans_pipeline.pkl to contain a dict with keys:
  - dv (DictVectorizer)
  - svd (TruncatedSVD)
  - kmeans (KMeans)
  - cluster_models (dict cluster_id -> model)
  - global_model
  - meta (metadata)
"""

from pathlib import Path
import pickle
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path("..")
DATA_PATH = ROOT / "Data_file" / "india_housing_prices.csv"
PIPELINE_PATH = ROOT / "Models" / "kmeans_pipeline.pkl"

st.set_page_config(layout="wide", page_title="REIA — KMeans Segmented Predict")

# -------------------------
# Helpers: data / pipeline loading
# -------------------------
@st.cache_data(show_spinner=False)
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize columns and lowercase categorical values to match training
    df.columns = df.columns.str.strip().str.lower()
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().str.lower()
    # canonicalize amenities (sorted, unique tokens)
    if "amenities" in df.columns:
        df["amenities"] = df["amenities"].fillna("").apply(
            lambda s: ", ".join(sorted({p.strip().lower() for p in str(s).split(",") if p.strip()}))
        )
    return df

def load_pipeline(path: Path):
    if not path.exists():
        return None
    with open(path, "rb") as f:
        pipeline = pickle.load(f)
    return pipeline

def available_amenities_from_df(df: pd.DataFrame, mask=None) -> List[str]:
    if "amenities" not in df.columns:
        return []
    if mask is None:
        rows = df["amenities"].dropna()
    else:
        rows = df.loc[mask, "amenities"].dropna()
    s = set()
    for r in rows:
        for a in [p.strip().lower() for p in str(r).split(",") if p.strip()]:
            s.add(a)
    return sorted(s)

def build_input_for_model(ui_tokens: Dict[str, Any], amenity_vocab: List[str]) -> Dict[str, Any]:
    """
    Build the exact feature dict used to call dv.transform([...])
    - ui_tokens: lowercased tokens / numerics from the UI (keys like 'state','city',...)
    - amenity_vocab: list of amenity tokens used in training (lowercased, tokens like 'gym')
    Returns a dict with keys exactly matching training feature names (lowercased).
    """
    d = {}
    # categorical fields (lowercased)
    for key in ("state", "city", "locality", "property_type", "furnished_status"):
        val = ui_tokens.get(key)
        if val and val != "(any)":
            d[key] = val  # training used lowercase tokens

    # numeric fields
    d["size_in_sqft"] = float(ui_tokens.get("size_in_sqft", 0.0))
    d["bhk"] = float(ui_tokens.get("bhk", 0.0))
    d["year_built"] = float(ui_tokens.get("year_built", 0.0))
    d["floor_no"] = float(ui_tokens.get("floor_no", 0.0))
    d["total_floors"] = float(ui_tokens.get("total_floors", 0.0))

    # age_of_property
    try:
        cur_year = datetime.now().year
        yb = int(ui_tokens.get("year_built", 0))
        d["age_of_property"] = float(cur_year - yb) if yb > 0 else 0.0
    except Exception:
        d["age_of_property"] = 0.0

    # amenities_count + amenity__<token> binaries
    selected_amenities = ui_tokens.get("amenities") or []
    if isinstance(selected_amenities, str):
        selected_amenities = [a.strip().lower() for a in selected_amenities.split(",") if a.strip()]
    else:
        selected_amenities = [str(a).strip().lower() for a in selected_amenities]

    d["amenities_count"] = float(len(selected_amenities))

    # add amenity binaries for every amenity seen in training
    for amen in amenity_vocab:
        colname = f"amenity__{amen.replace(' ', '_')}"
        d[colname] = 1.0 if amen in selected_amenities else 0.0

    return d

# -------------------------
# App start
# -------------------------
st.title("Real Estate Investment Advisor — KMeans segmented prediction")
st.markdown("Predict property price (lakhs) using k-means segmentation + per-cluster regressors.")
st.sidebar.header("Data & Pipeline")

# load data
if not DATA_PATH.exists():
    st.sidebar.error(f"Data file not found at {DATA_PATH}")
    st.stop()

df = load_data(DATA_PATH)
st.sidebar.success(f"Loaded data: {DATA_PATH.name} ({len(df):,} rows)")

pipeline = load_pipeline(PIPELINE_PATH)
if pipeline is None:
    st.sidebar.error(f"Pipeline not found: {PIPELINE_PATH}. Run retrain_kmeans.py first.")
    st.stop()

# extract pipeline pieces
dv = pipeline.get("dv")
svd = pipeline.get("svd")
kmeans = pipeline.get("kmeans")
cluster_models = pipeline.get("cluster_models", {})
global_model = pipeline.get("global_model")
meta = pipeline.get("meta", {})

st.sidebar.write("Pipeline meta:")
st.sidebar.json(meta)

# derive amenity_vocab used during training from dv feature names (amenity__*)
amenity_vocab = []
try:
    try:
        dv_feats = list(dv.get_feature_names_out())
    except Exception:
        dv_feats = list(dv.feature_names_)
    for fn in dv_feats:
        if fn.startswith("amenity__"):
            token = fn.replace("amenity__", "").replace("_", " ")
            amenity_vocab.append(token)
    amenity_vocab = sorted(set(amenity_vocab))
except Exception:
    amenity_vocab = []

# -------------------------
# UI Controls (hierarchical)
# -------------------------
st.header("Input — select location & property attributes")

# session-safe default lists
def safe_options(seq):
    return seq if seq is not None else []

states = sorted(df["state"].dropna().unique()) if "state" in df.columns else []
states = [s for s in states if s and str(s).strip()]

col1, col2 = st.columns([1, 1])
with col1:
    state_sel = st.selectbox("State", options=["(any)"] + states, index=0, key="ui_state")
with col2:
    # cities filtered by state
    city_opts = ["(any)"]
    if state_sel and state_sel != "(any)":
        city_opts = ["(any)"] + sorted(df.loc[df["state"] == state_sel, "city"].dropna().unique().tolist())
    city_sel = st.selectbox("City", options=city_opts, index=0, key="ui_city")

col3, col4 = st.columns([1, 1])
with col3:
    # localities filtered by state+city
    loc_opts = ["(any)"]
    mask = pd.Series(True, index=df.index)
    if state_sel and state_sel != "(any)":
        mask &= df["state"] == state_sel
    if city_sel and city_sel != "(any)":
        mask &= df["city"] == city_sel
    if "locality" in df.columns:
        loc_opts = ["(any)"] + sorted(df.loc[mask, "locality"].dropna().unique().tolist())
    locality_sel = st.selectbox("Locality", options=loc_opts, index=0, key="ui_locality")
with col4:
    # property type depends on mask
    prop_opts = ["(any)"]
    if "property_type" in df.columns:
        prop_opts = ["(any)"] + sorted(df.loc[mask, "property_type"].dropna().unique().tolist())
    prop_sel = st.selectbox("Property Type", options=prop_opts, index=0, key="ui_property_type")

col5, col6 = st.columns([1, 1])
with col5:
    furnish_opts = ["(any)"]
    if "furnished_status" in df.columns:
        furnish_opts = ["(any)"] + sorted(df.loc[mask, "furnished_status"].dropna().unique().tolist())
    furnish_sel = st.selectbox("Furnished Status", options=furnish_opts, index=0, key="ui_furnished_status")
with col6:
    # amenities depend on mask + selections; compute mask for amenities
    am_mask = mask.copy()
    if locality_sel and locality_sel != "(any)":
        am_mask &= df["locality"] == locality_sel
    if prop_sel and prop_sel != "(any)":
        am_mask &= df["property_type"] == prop_sel
    if furnish_sel and furnish_sel != "(any)":
        am_mask &= df["furnished_status"] == furnish_sel
    am_options = available_amenities_from_df(df, mask=am_mask)
    am_options = am_options or []  # ensure list
    sel_amenities = st.multiselect("Amenities (select multiple)", options=am_options, key="ui_amenities")

# numeric inputs
st.markdown("---")
st.subheader("Numeric / Other Inputs")
n1, n2, n3 = st.columns(3)
with n1:
    size_in_sqft = st.number_input("Area (sqft)", min_value=0.0, value=1000.0, step=1.0, key="ui_size")
    bhk = int(st.number_input("BHK", min_value=0, max_value=20, value=2, step=1, key="ui_bhk"))
with n2:
    year_built = int(st.number_input("Year_Built", min_value=1800, max_value=2100, value=2010, step=1, key="ui_year"))
with n3:
    floor_no = int(st.number_input("Floor_No", min_value=0, max_value=200, value=1, step=1, key="ui_floor"))
    total_floors = int(st.number_input("Total_Floors", min_value=0, max_value=200, value=5, step=1, key="ui_total_floors"))

# -------------------------
# Prediction
# -------------------------
st.markdown("")
predict_col1, predict_col2 = st.columns([1, 3])
with predict_col1:
    predict = st.button("Predict (kmeans pipeline)")

if predict:
    # if filtered rows are zero, warn and stop
    if am_mask.sum() == 0 and (state_sel != "(any)" or city_sel != "(any)" or locality_sel != "(any)"):
        st.warning("Selected filters return 0 rows in the dataset. Please choose different filters or select (any). Prediction aborted.")
    else:
        ui_tokens = {
            "state": None if state_sel == "(any)" else state_sel,
            "city": None if city_sel == "(any)" else city_sel,
            "locality": None if locality_sel == "(any)" else locality_sel,
            "property_type": None if prop_sel == "(any)" else prop_sel,
            "furnished_status": None if furnish_sel == "(any)" else furnish_sel,
            "amenities": sel_amenities or [],
            "size_in_sqft": size_in_sqft,
            "bhk": bhk,
            "year_built": year_built,
            "floor_no": floor_no,
            "total_floors": total_floors
        }

        # Build input dict consistent with training pipeline
        input_dict = build_input_for_model(ui_tokens, amenity_vocab)

        st.markdown("#### Final feature dict sent to DV (sample)")
        st.json({k: input_dict[k] for k in list(input_dict.keys())[:40]})  # show up to 40 keys

        # Transform via dv -> svd -> kmeans -> select model -> predict
        try:
            X_enc = dv.transform([input_dict])  # 2D
        except Exception as e:
            st.error(f"dv.transform failed: {e}")
            st.stop()

        # compute reduced vector for clustering
        try:
            X_reduced = svd.transform(X_enc)
        except Exception as e:
            st.error(f"svd.transform failed: {e}")
            st.stop()

        try:
            cluster_id = int(kmeans.predict(X_reduced)[0])
        except Exception as e:
            st.error(f"kmeans.predict failed: {e}")
            st.stop()

        # pick model for this cluster
        model = cluster_models.get(cluster_id, None)
        used_model_desc = f"cluster_models[{cluster_id}]"
        if model is None:
            model = global_model
            used_model_desc = "global_model (fallback)"

        # predict
        try:
            y_pred = float(model.predict(X_enc.reshape(1, -1))[0])
        except Exception as e:
            st.error(f"Model prediction failed: {e}")
            st.stop()

        st.success(f"Raw predicted value: {y_pred:.3f} lakhs")
        if y_pred < 0:
            st.warning("Raw prediction is negative (model output). Displaying clipped 0. Investigate model/pipeline if negatives persist.")
        clipped = max(0.0, y_pred)
        st.info(f"Displayed (clipped): {clipped:.3f} lakhs — ₹{clipped * 100_000:.0f}")

        # diagnostics
        st.markdown("---")
        st.write(f"Cluster id: {cluster_id} — selected model: {used_model_desc}")
        st.write("Pipeline meta (excerpt):")
        st.json({k: meta.get(k) for k in ["best_k", "silhouette", "global_rmse", "cluster_rmse", "n_rows"] if k in meta})

        # dataset percentile checks
        if "price_in_lakhs" in df.columns:
            try:
                q1 = float(df["price_in_lakhs"].quantile(0.01))
                q99 = float(df["price_in_lakhs"].quantile(0.99))
                st.write(f"Dataset 1st percentile: {q1:.3f} lakhs; 99th percentile: {q99:.3f} lakhs")
                if y_pred < q1 or y_pred > q99:
                    st.warning("Prediction outside 1-99% dataset range — possible OOD input or model bias.")
            except Exception:
                pass

        # show a few filtered rows for reference
        ref_mask = pd.Series(True, index=df.index)
        if ui_tokens["state"]: ref_mask &= df["state"] == ui_tokens["state"]
        if ui_tokens["city"]: ref_mask &= df["city"] == ui_tokens["city"]
        if ui_tokens["locality"]: ref_mask &= df["locality"] == ui_tokens["locality"]
        ref = df.loc[ref_mask]
        st.write(f"Filtered reference rows: {len(ref)}")
        if not ref.empty:
            st.dataframe(ref.head(10))

# End of app
