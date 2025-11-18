import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from features_hybrid import extract_hybrid_features

sc, pca, model = joblib.load("model_hybrid.pkl")

print("\nTesting VAL dataset...")

files = []
labels = []

import glob
for f in glob.glob("val/**/*.jpg", recursive=True):
    files.append(f)
    labels.append(f.split("/")[-2])

X = []
for f in files:
    X.append(extract_hybrid_features(f))

X = np.array(X)
X_std = sc.transform(X)
X_pca = pca.transform(X_std)

pred = model.predict(X)

print("\nVALIDATION METRICS")
print(classification_report(labels, pred))
print("\nCONFUSION MATRIX:")
print(confusion_matrix(labels, pred))
