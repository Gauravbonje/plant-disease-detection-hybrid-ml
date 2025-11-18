import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# --- 1. LOAD DATA ---
print("📥 Loading hybrid_features.csv...")
df = pd.read_csv("hybrid_features.csv")

# Separate Features and Labels
X_raw = df.drop(["label"], axis=1).values
y_raw = df["label"].values

print(f"📊 Total Dataset Size: {X_raw.shape}")

# --- 2. SPLIT DATA (CRITICAL STEP) ---
# We split BEFORE scaling or SMOTE to prevent leakage.
# Stratify ensures we get at least a few 'Potato' images in validation.
print("✂️  Splitting Data (80% Train, 20% Val)...")
X_train, X_val, y_train, y_val = train_test_split(
    X_raw, y_raw, test_size=0.2, stratify=y_raw, random_state=42
)

# --- 3. SCALING & PCA (Fit on Train, Transform Val) ---
print("⚖️  Scaling Features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val) # DO NOT FIT on Val

print("📉 Running PCA (95% Variance)...")
pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train_scaled)
X_val_pca = pca.transform(X_val_scaled) # DO NOT FIT on Val

# --- 4. SMOTE (Apply ONLY to Train) ---
# This fixes the Potato imbalance without cheating
print("🤖 Applying SMOTE to Training Data...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train_pca, y_train)

print(f"   Original Train Size: {len(X_train)}")
print(f"   Balanced Train Size: {len(X_train_balanced)}")

# --- 5. TRAIN MODEL ---
print("🚀 Training Stacking Ensemble (RF + KNN -> LogReg)...")

rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)

estimators = [('rf', rf), ('knn', knn)]
meta = LogisticRegression()

stack = StackingClassifier(
    estimators=estimators,
    final_estimator=meta,
    n_jobs=-1
)

stack.fit(X_train_balanced, y_train_balanced)

# --- 6. SAVE MODEL & VAL DATA ---
print("💾 Saving model and validation data...")

# Save the model pipeline components
model_bundle = {
    "scaler": scaler,
    "pca": pca,
    "model": stack
}
joblib.dump(model_bundle, "model_fast_hybrid.joblib")

# OPTIONAL: Save X_val and y_val to verify accuracy in the other script correctly
# (Or you can just print the accuracy right here)
print("\n--- QUICK ACCURACY CHECK ---")
val_acc = stack.score(X_val_pca, y_val)
print(f"✅ REAL VALIDATION ACCURACY: {val_acc * 100:.2f}%")