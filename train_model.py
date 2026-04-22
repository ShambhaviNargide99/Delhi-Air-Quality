"""
train_model.py
Preprocessing and ML pipeline from eda_notebook_tyb18.py.
Trains a K-Nearest Neighbors classifier and saves model + artifacts as pickle files.
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -------------------------------------------------------------------
# Paths
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "final_dataset.csv")

# -------------------------------------------------------------------
# 1. Load Data
# -------------------------------------------------------------------
print("=" * 60)
print("  AQI CLASSIFICATION -- MODEL TRAINING PIPELINE")
print("=" * 60)

df = pd.read_csv(CSV_PATH)
print(f"\n[LOAD] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

# -------------------------------------------------------------------
# 2. Handle Missing Values (median imputation for numerics)
# -------------------------------------------------------------------
numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in numerical_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"   Imputed '{col}' with median: {median_val}")

# -------------------------------------------------------------------
# 3. Drop irrelevant columns & duplicates
# -------------------------------------------------------------------
irrelevant = ["Days"]
cols_to_drop = [c for c in irrelevant if c in df.columns]
if cols_to_drop:
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"\n[DROP] Dropped columns: {cols_to_drop}")

before = df.shape[0]
df.drop_duplicates(inplace=True)
print(f"   Removed {before - df.shape[0]} duplicate rows")

# -------------------------------------------------------------------
# 4. Create target variable
# -------------------------------------------------------------------
df["AQI_Category"] = df["AQI"].apply(lambda x: 1 if x > 100 else 0).astype(int)
print(f"\n[TARGET] AQI_Category: High={df['AQI_Category'].sum()}, Low={(df['AQI_Category'] == 0).sum()}")

# -------------------------------------------------------------------
# 5. Feature scaling
# -------------------------------------------------------------------
features_to_scale = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
for excl in ["AQI_Category", "AQI"]:
    if excl in features_to_scale:
        features_to_scale.remove(excl)

scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[features_to_scale] = scaler.fit_transform(df[features_to_scale])

# -------------------------------------------------------------------
# 6. Feature engineering
# -------------------------------------------------------------------
df_scaled["PM_Combined_Impact"] = df_scaled["PM2.5"] * df_scaled["PM10"]
epsilon = 1e-6
df_scaled["NO2_SO2_Ratio"] = df_scaled["NO2"] / (df_scaled["SO2"] + epsilon)
print("\n[ENG] Engineered features: PM_Combined_Impact, NO2_SO2_Ratio")

# -------------------------------------------------------------------
# 7. Prepare X, y
# -------------------------------------------------------------------
drop_cols = ["AQI_Category", "AQI"]
X = df_scaled.drop(columns=[c for c in drop_cols if c in df_scaled.columns])
y = df_scaled["AQI_Category"]

feature_columns = X.columns.tolist()
print(f"\n[FEATURES] ({len(feature_columns)}): {feature_columns}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# -------------------------------------------------------------------
# 8. Train KNN model
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("  KNN MODEL TRAINING & EVALUATION")
print("=" * 60)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
y_pred = knn_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"\n  >> K-Nearest Neighbors (k=5)")
print(f"     Accuracy : {acc:.4f}")
print(f"     Precision: {prec:.4f}")
print(f"     Recall   : {rec:.4f}")
print(f"     F1 Score : {f1:.4f}")

# -------------------------------------------------------------------
# 9. Save all artifacts
# -------------------------------------------------------------------
pickle.dump(knn_model, open(os.path.join(BASE_DIR, "aqi_model.pkl"), "wb"))
print("\n   [SAVE] aqi_model.pkl (KNN)")

pickle.dump(scaler, open(os.path.join(BASE_DIR, "scaler.pkl"), "wb"))
print("   [SAVE] scaler.pkl")

pickle.dump(feature_columns, open(os.path.join(BASE_DIR, "feature_columns.pkl"), "wb"))
print("   [SAVE] feature_columns.pkl")

pickle.dump(features_to_scale, open(os.path.join(BASE_DIR, "features_to_scale.pkl"), "wb"))
print("   [SAVE] features_to_scale.pkl")

print("\n[OK] KNN model trained and saved successfully!")
print(f"   Output directory: {BASE_DIR}")
