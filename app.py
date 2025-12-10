# app.py
import streamlit as st
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
from datetime import datetime

# ------------------------------------------
# PATHS
# ------------------------------------------
ROOT = Path(".")
DATA_PATH = ROOT / "Data_file" / "india_housing_prices.csv"
KMEANS_PATH = ROOT / "Models" / "kmeans_pipeline.pkl"
CLF_PATH = ROOT / "Models" / "best_clf.pkl"

st.set_page_config(page_title="Real Estate Investment Advisor", layout="wide")

# ------------------------------------------
# LOAD DATA
# ------------------------------------------
# @st.cache_data(show_spinner=False)
# def load_data():
#     df = pd.read_csv(DATA_PATH)
#     df.columns = df.columns.str.lower().str.strip()

#     for c in df.select_dtypes(include="object").columns:
#         df[c] = df[c].astype(str).str.strip().lower()

#     if "amenities" in df.columns:
#         df["amenities"] = df["amenities"].fillna("").apply(
#             lambda s: ", ".join(sorted({p.strip().lower() for p in s.split(",") if p.strip()}))
#         )

#     return df


@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.lower().str.strip()

    # fix: lower-case strings using .str.lower(), not .lower()
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().str.lower()

    # canonicalize amenities
    if "amenities" in df.columns:
        df["amenities"] = df["amenities"].fillna("").apply(
            lambda s: ", ".join(sorted({p.strip().lower() for p in s.split(",") if p.strip()}))
        )

    return df


# ------------------------------------------
# LOAD PIPELINES
# ------------------------------------------
def load_kmeans_pipeline():
    if not KMEANS_PATH.exists():
        return None
    return pickle.load(open(KMEANS_PATH, "rb"))


def load_clf_pipeline():
    if not CLF_PATH.exists():
        return None
    return pickle.load(open(CLF_PATH, "rb"))


# ------------------------------------------
# FEATURE ENGINEERING (shared for regression & classification)
# ------------------------------------------
def build_feature_dict(ui, amenity_vocab):
    """
    Build the SAME features used in training for both regression & classification.
    """
    d = {}

    # categorical
    for key in ("state", "city", "locality", "property_type", "furnished_status"):
        val = ui.get(key)
        if val and val != "(any)":
            d[key] = val.lower()

    # numeric
    d["size_in_sqft"] = float(ui["size_in_sqft"])
    d["bhk"] = float(ui["bhk"])
    d["year_built"] = float(ui["year_built"])
    d["floor_no"] = float(ui["floor_no"])
    d["total_floors"] = float(ui["total_floors"])

    # derived
    cur_year = datetime.now().year
    try:
        d["age_of_property"] = float(cur_year - int(ui["year_built"]))
    except:
        d["age_of_property"] = 0.0

    # amenities
    selected_am = ui.get("amenities", [])
    selected_am = [a.strip().lower() for a in selected_am]

    d["amenities_count"] = float(len(selected_am))

    # amenity binaries
    for amen in amenity_vocab:
        d[f"amenity__{amen.replace(' ', '_')}"] = 1.0 if amen in selected_am else 0.0

    return d


# ------------------------------------------
# UI: Sidebar Navigation
# ------------------------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to:",
    ["Price Prediction (KMeans Regression)", "Investment Classification (Good vs Not Good)"]
)

df = load_data()

# ------------------------------------------
# COMMON INPUT UI (reused for both pages)
# ------------------------------------------
def render_user_inputs(df):
    """Shared UI for selecting inputs."""
    st.subheader("Location & Property Attributes")

    # HIERARCHICAL SELECTIONS
    states = sorted(df["state"].unique())
    state = st.selectbox("State", ["(any)"] + states)

    mask = pd.Series(True, index=df.index)
    if state != "(any)":
        mask &= df["state"] == state

    cities = sorted(df.loc[mask, "city"].unique())
    city = st.selectbox("City", ["(any)"] + cities)

    if city != "(any)":
        mask &= df["city"] == city

    localities = sorted(df.loc[mask, "locality"].unique())
    locality = st.selectbox("Locality", ["(any)"] + localities)

    if locality != "(any)":
        mask &= df["locality"] == locality

    prop_types = sorted(df.loc[mask, "property_type"].unique())
    prop_type = st.selectbox("Property Type", ["(any)"] + prop_types)

    furn_opts = sorted(df.loc[mask, "furnished_status"].unique())
    furnish = st.selectbox("Furnished Status", ["(any)"] + furn_opts)

    # Amenity options filtered
    am_mask = mask.copy()
    if prop_type != "(any)":
        am_mask &= df["property_type"] == prop_type
    if furnish != "(any)":
        am_mask &= df["furnished_status"] == furnish

    am_options = set()
    for row in df.loc[am_mask, "amenities"]:
        for a in row.split(","):
            a = a.strip()
            if a:
                am_options.add(a)

    amenities = st.multiselect("Amenities", sorted(am_options))

    st.subheader("Numeric Inputs")
    size = st.number_input("Area (sqft)", min_value=0.0, step=1.0, value=1000.0)
    bhk = st.number_input("BHK", min_value=0, max_value=20, value=2)
    year = st.number_input("Year Built", min_value=1800, max_value=2100, value=2010)
    floor_no = st.number_input("Floor No", min_value=0, max_value=200, value=1)
    total_floors = st.number_input("Total Floors", min_value=0, max_value=200, value=5)

    return {
        "state": state,
        "city": city,
        "locality": locality,
        "property_type": prop_type,
        "furnished_status": furnish,
        "amenities": amenities,
        "size_in_sqft": size,
        "bhk": bhk,
        "year_built": year,
        "floor_no": floor_no,
        "total_floors": total_floors
    }


# ------------------------------------------
# PAGE 1 — KMEANS REGRESSION
# ------------------------------------------
if page == "Price Prediction (KMeans Regression)":

    st.title("🏡 Price Prediction — KMeans Regression Model")
    pipeline = load_kmeans_pipeline()

    if pipeline is None:
        st.error("KMeans pipeline not found. Run retrain_kmeans.py first.")
        st.stop()

    dv = pipeline["dv"]
    svd = pipeline["svd"]
    kmeans = pipeline["kmeans"]
    cluster_models = pipeline["cluster_models"]
    global_model = pipeline["global_model"]
    meta = pipeline["meta"]

    ui = render_user_inputs(df)

    st.markdown("---")
    if st.button("Predict Price"):
        amenity_vocab = []
        for f in dv.get_feature_names_out():
            if f.startswith("amenity__"):
                token = f.replace("amenity__", "").replace("_", " ")
                amenity_vocab.append(token)

        features = build_feature_dict(ui, amenity_vocab)

        X_enc = dv.transform([features])
        X_red = svd.transform(X_enc)

        cluster_id = int(kmeans.predict(X_red)[0])
        model = cluster_models.get(cluster_id, global_model)

        pred = float(model.predict(X_enc)[0])
        clipped = max(0.0, pred)

        st.success(f"Predicted Price: {clipped:.2f} lakhs (Cluster {cluster_id})")
        st.write(f"INR: ₹{clipped * 100000:,.0f}")


# ------------------------------------------
# PAGE 2 — CLASSIFICATION
# ------------------------------------------
if page == "Investment Classification (Good vs Not Good)":

    st.title("📈 Good Investment Classification (Machine Learning Model)")

    clf_pipeline = load_clf_pipeline()
    if clf_pipeline is None:
        st.error("Classifier pipeline not found. Run retrain_clf.py.")
        st.stop()

    dv_clf = clf_pipeline["dv"]
    clf = clf_pipeline["clf"]
    amenity_vocab = clf_pipeline["amenity_vocab"]

    ui = render_user_inputs(df)

    st.markdown("---")
    if st.button("Classify Investment"):

        input_dict = build_feature_dict(ui, amenity_vocab)

        X_enc = dv_clf.transform([input_dict])
        prob = clf.predict_proba(X_enc)[0, 1]
        pred = clf.predict(X_enc)[0]

        label = "GOOD INVESTMENT" if pred == 1 else "NOT GOOD"

        st.subheader("Prediction Result")
        st.success(f"Category: {label}")
        st.info(f"Probability of Good Investment: **{prob:.3f}**")

        if prob > 0.75:
            st.success("High-confidence Good Investment")
        elif prob > 0.50:
            st.warning("Moderate probability — further analysis recommended")
        else:
            st.error("Low probability — likely NOT a good investment")

        st.markdown("### Model Input Preview")
        st.json(input_dict)
