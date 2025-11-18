import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# -------------------------------------------------
# 1. Load hybrid features (generated earlier)
# -------------------------------------------------
print("📥 Loading hybrid_features.csv ...")
df = pd.read_csv("hybrid_features.csv")

# -------------------------------------------------
# 2. Load model
# -------------------------------------------------
print("📦 Loading model_fast_hybrid.joblib ...")
model_dict = joblib.load("model_fast_hybrid.joblib")
scaler = model_dict["scaler"]
pca = model_dict["pca"]
model = model_dict["model"]

# -------------------------------------------------
# 3. Split VAL rows
# -------------------------------------------------
print("🔍 Splitting TRAIN / VAL ...")

# Load original labels.csv to find which rows belong to VAL
df_labels = pd.read_csv("labels.csv")

# Keep only VAL rows
df_val_labels = df_labels[df_labels["split"] == "val"]

# Filter hybrid_features.csv to include only VAL rows
df_val = df[df.index.isin(df_val_labels.index)]

print(f"VAL samples found: {len(df_val)}")

# -------------------------------------------------
# 4. Prepare X and y
# -------------------------------------------------
X_val = df_val.drop(["label"], axis=1).values
y_true = df_val["label"].values

# -------------------------------------------------
# 5. Scale + PCA (same as training)
# -------------------------------------------------
X_scaled = scaler.transform(X_val)
X_pca = pca.transform(X_scaled)

# -------------------------------------------------
# 6. Predict
# -------------------------------------------------
print("🤖 Predicting...")
y_pred = model.predict(X_pca)

# -------------------------------------------------
# 7. Metrics
# -------------------------------------------------
print("\n🎯 VALIDATION ACCURACY:", accuracy_score(y_true, y_pred))

print("\n📊 CLASSIFICATION REPORT:")
print(classification_report(y_true, y_pred))

print("\n🧩 CONFUSION MATRIX:")
print(confusion_matrix(y_true, y_pred))

print("\n🔥 MACRO F1 SCORE:", f1_score(y_true, y_pred, average='macro'))
print("🔥 WEIGHTED F1 SCORE:", f1_score(y_true, y_pred, average='weighted'))
