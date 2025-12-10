import os
import pickle
import pandas as pd
import numpy as np
import traceback

DATA_PATH = os.path.join( "Data_file", "india_housing_prices.csv")
MODELS_DIR = os.path.join( "Models")

print("\n==============================")
print(" REAL ESTATE MODEL DIAGNOSTIC ")
print("==============================\n")

# ----------------------------------------------------
# 1. Load dataset
# ----------------------------------------------------
print(">>> Loading dataset:", DATA_PATH)

try:
    df = pd.read_csv(DATA_PATH)
    orig_columns = list(df.columns)
    print("Dataset loaded successfully!")
    print("Original dataset columns:")
    print(orig_columns)

    # normalize column names
    df.columns = df.columns.str.strip().str.lower()
    print("\nNormalized dataset columns:")
    print(list(df.columns))

    print("\nDataset head (first 3 rows):")
    print(df.head(3))

except Exception as e:
    print("Failed to load dataset:", str(e))
    traceback.print_exc()
    exit()

# ----------------------------------------------------
# 2. Load Models
# ----------------------------------------------------
print("\n>>> Scanning Models directory:", MODELS_DIR)

if not os.path.isdir(MODELS_DIR):
    print("ERROR: Models directory not found.")
    exit()

model_files = [f for f in os.listdir(MODELS_DIR) if f.lower().endswith((".pkl", ".bin"))]
print("Found model files:", model_files)

if not model_files:
    print("ERROR: No model files found.")
    exit()

# Pick regression model heuristically
reg_file = None
for f in model_files:
    if "reg" in f.lower() or "xgb" in f.lower():
        reg_file = f
        break
if reg_file is None:
    reg_file = model_files[0]

MODEL_PATH = os.path.join(MODELS_DIR, reg_file)

print("\n>>> Loading regression model:", reg_file)

try:
    with open(MODEL_PATH, "rb") as f:
        model_obj = pickle.load(f)
    print("Model loaded successfully!")
except Exception as e:
    print("FAILED to load model:", str(e))
    traceback.print_exc()
    exit()

# ----------------------------------------------------
# 3. Inspect Model Structure
# ----------------------------------------------------
print("\n>>> Inspecting model object...\n")
print("Type of loaded model object:", type(model_obj))

is_tuple = isinstance(model_obj, tuple) and len(model_obj) == 2
if is_tuple:
    print("\nModel file contains a (dv, model) tuple.")
    dv, model = model_obj
    print(" - DictVectorizer type:", type(dv))
    print(" - Model type:", type(model))
else:
    print("\nModel file contains ONLY a model (no DictVectorizer).")
    dv = None
    model = model_obj

# ----------------------------------------------------
# 4. If DictVectorizer exists, inspect it
# ----------------------------------------------------
if dv is not None:
    print("\n>>> Inspecting DictVectorizer vocabulary...")

    try:
        try:
            feature_names = dv.get_feature_names_out()
        except:
            feature_names = dv.feature_names_
        print("Number of encoded features:", len(feature_names))
        print("Sample 20 features:", feature_names[:20])
    except Exception as e:
        print("Failed reading dv vocabulary:", str(e))

else:
    print("\nNO DictVectorizer found — model may require raw DataFrame or may be broken.")

# ----------------------------------------------------
# 5. Construct a safe test input
# ----------------------------------------------------
print("\n>>> Constructing test input for prediction...")

sample = {}

# Choose first valid rows for safe values:
first = df.iloc[0]

def safe_get(col, default="unknown"):
    return first[col] if col in df.columns else default

# Categorical fields
for col in ["state", "city", "locality", "property_type", "furnished_status"]:
    sample[col] = safe_get(col)

# Amenities (split first row)
if "amenities" in df.columns:
    am = str(first["amenities"]).split(",")
    am = [a.strip() for a in am if a.strip()]
    sample["amenities"] = ",".join(am[:2]) if am else ""

# Numeric fields
for col in ["size_in_sqft", "bhk", "year_built", "floor_no", "total_floors"]:
    sample[col] = float(safe_get(col, 0))

print("\nSample Input Dict:")
print(sample)

# ----------------------------------------------------
# 6. Run Prediction Test
# ----------------------------------------------------
print("\n>>> Running test prediction...")

try:
    if dv is not None:
        X = dv.transform([sample])
        print("Encoded vector shape:", X.shape)
        y_pred = model.predict(X)
    else:
        # Try direct DataFrame predict
        X_df = pd.DataFrame([sample])
        try:
            y_pred = model.predict(X_df)
        except:
            y_pred = model.predict([sample])

    pred_value = float(y_pred[0]) if hasattr(y_pred, "__len__") else float(y_pred)
    print("\nModel Prediction (raw):", pred_value)

except Exception as e:
    print("\nPrediction FAILED:")
    print(str(e))
    traceback.print_exc()

# ----------------------------------------------------
# 7. Dataset Target Range Check
# ----------------------------------------------------
if "price_in_lakhs" in df.columns:
    print("\n>>> Dataset price_in_lakhs range:")
    print(df["price_in_lakhs"].describe())
else:
    print("\nColumn 'price_in_lakhs' NOT FOUND in dataset!")

print("\n=============== END OF DIAGNOSTIC ===============\n")
