import os
import cv2
import numpy as np
import pandas as pd
from features_final import extract_final_features
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# -----------------------------------------
# Helper to process ONE IMAGE
# -----------------------------------------
def process_one(args):
    img_path, label = args
    try:
        feats = extract_final_features(img_path)
        return feats.tolist() + [label]
    except:
        return None

# -----------------------------------------
# MAIN
# -----------------------------------------
if __name__ == "__main__":
    print("🔍 Loading labels.csv ...")
    df = pd.read_csv("labels.csv")

    files = df["filename"].tolist()
    labels = df["label"].tolist()

    print("⚙ Creating job list for multiprocessing...")
    jobs = [(files[i], labels[i]) for i in range(len(files))]

    print(f"🚀 Extracting features using {cpu_count()} CPU cores ...")

    with Pool(cpu_count()) as p:
        results = list(tqdm(p.imap(process_one, jobs), total=len(jobs)))

    print("📝 Cleaning results...")
    clean = [r for r in results if r is not None]

    print("💾 Saving hybrid_features.csv ...")
    cols = [f"f{i}" for i in range(len(clean[0]) - 1)] + ["label"]
    out = pd.DataFrame(clean, columns=cols)
    out.to_csv("hybrid_features.csv", index=False)

    print("🎉 DONE — hybrid_features.csv created successfully!")
