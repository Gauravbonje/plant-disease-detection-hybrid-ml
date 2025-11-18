import pandas as pd
import joblib
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import StackingClassifier
from balance_smote import apply_smote
from features_hybrid import extract_hybrid_features

df = pd.read_csv("labels.csv")

X = []
y = []

print("\nExtracting HYBRID features...")
for idx, row in tqdm(df.iterrows(), total=len(df)):
    feats = extract_hybrid_features(row['filename'])
    X.append(feats)
    y.append(row['label'])

import numpy as np
X = np.array(X)

# Standardize
sc = StandardScaler()
X_std = sc.fit_transform(X)

# PCA
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_std)

# SMOTE
X_bal, y_bal = apply_smote(X_pca, y)

# MODEL STACKING
estimators = [
    ('rf', RandomForestClassifier(n_estimators=200)),
    ('svm', SVC(kernel='rbf', probability=True)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]

model = StackingClassifier(
    estimators=estimators,
    final_estimator=RandomForestClassifier()
)

print("\nTraining Model...")
model.fit(X_bal, y_bal)

joblib.dump((sc, pca, model), "model_hybrid.pkl")
print("\n✅ Saved model_hybrid.pkl")
