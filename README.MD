

# 🏠 Real Estate Investment Advisor

### Predicting Property Profitability & Future Value in the Indian Housing Market

---

## 📌 Project Description

This project focuses on building a **machine-learning powered house price prediction system** tailored for the Indian real estate market. Using a rich dataset containing **property features, amenities, location attributes, and construction details**, the system predicts **property prices in lakhs** and provides an API endpoint for real-time predictions.

An **XGBoost regression model** was trained, optimized, and deployed using Flask. The solution enables real-estate investors, brokers, home buyers, and analysts to assess property valuation accurately and instantly.

Dataset used: `india_housing_prices.csv`
Training code reference: 
Flask API reference: 

---

## ❗ Problem Statement

Real estate pricing in India varies significantly across cities, property types, amenities, building age, and multiple demographic factors. Manual estimation is inconsistent and often unreliable.

**The problem this project solves:**

> *Build an accurate and scalable model that predicts the selling price (in lakhs) of residential properties in India using historical and property-specific data.*

The goal is to:

* Predict home prices using machine learning
* Deploy a lightweight API for real-time predictions
* Enable fast decision-making for buyers, investors, and consultants

---

## 🛠️ Tech-Stack Used

### **Programming & ML**

* Python
* NumPy, Pandas
* Scikit-Learn
* XGBoost

### **Preprocessing & Feature Engineering**

* Ordinal Encoding
* DictVectorizer

### **Model Deployment**

* Flask API
* Waitress Production Server
* Requests (for prediction testing)

Reference: `requirements.txt` 

---

## 🔍 Methodology & Approach

### **1. Data Loading & Cleaning**

```python
df = pd.read_csv("data/india_housing_prices.csv")
```

Dataset was cleaned by removing irrelevant fields like **ID** and **Locality**.
(See full preprocessing: )

### **2. Encoding**

* Ordinal features such as `Property_Type`, `Furnished_Status`, `Facing`, etc., were encoded.
* Categorical variables were normalized to lowercase.

### **3. Feature Engineering**

* Numerical and categorical features were separated.
* DictVectorizer was used for one-hot encoding.

### **4. Train-Test Split & Sampling**

To optimize training performance, 40% of data was sampled:

```python
df_sampled = df.sample(frac=0.4, random_state=1)
```

### **5. Model Training (XGBoost)**

```python
xgb = XGBRegressor(
    n_estimators=100,
    max_depth=10,
    learning_rate=0.1,
    tree_method='hist',
    device='cuda',
    objective='reg:squarederror'
)
```

### **6. Model Evaluation**

Metrics computed:

* MAE
* MSE
* RMSE
* R² Score

XGBoost delivered the best performance.

### **7. Model Saving**

Model + vectorizer bundled into `model.bin`:

```python
pickle.dump((dv, xgb), file)
```

### **8. API Deployment**

A Flask server exposes a `/predict` endpoint:

```python
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    X_data = dv.transform(data)
    y_pred = model.predict(X_data)
```

(See deployment code: )

---

## 📊 Key Findings

### **1. Strong Predictive Power**

XGBoost provided high accuracy with low error metrics, proving suitable for real-estate prediction tasks.

### **2. Strong Price Correlations**

Top influential features found during EDA include:

* `Size_in_SqFt`
* `Price_per_SqFt`
* `BHK`
* `City`
* `Property_Type`
* `Year_Built`
* `Facing`
* `Furnished_Status`

### **3. Location Factors Matter**

Cities and states showed significant price variation, highlighting location sensitivity in Indian markets.

### **4. Amenities Influence Pricing**

Properties with amenities such as **garden, pool, clubhouse, gym** had noticeably higher valuations.

### **5. Older Properties Resist Depreciation**

Age of property does not drastically reduce value in many urban localities due to regional demand stability.

---

## 📝 Summary

This project successfully develops a **machine-learning model** capable of predicting property prices across India with high precision. The pipeline includes data cleaning, encoding, feature extraction, model training, evaluation, and deployment through a RESTful API.

The system is lightweight, scalable, and ready for integration into dashboards, mobile applications, or real-estate advisory tools.

---

## ✅ Conclusion

The Real Estate Investment Advisor system built in this project demonstrates how AI can significantly enhance decision-making in the property sector. By leveraging a rich dataset and robust modeling techniques, the project achieves:

* Accurate home price estimation
* Real-time prediction capability via API
* Practical use-cases for investors, home buyers, and analysts

The deployed model is efficient, reliable, and extendable for future enhancements such as:

* Rent prediction
* Profitability forecasting
* Automated investment scoring
* Geospatial feature integration

---
