# advanced_app.py
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from skimage.color import rgb2gray
from segmentation_lab_kmeans import segment_leaf_kmeans
from features_final import extract_final_features  # your hybrid extractor (must exist)
import base64
import os
import random

st.set_page_config(layout="wide", page_title="Advanced Plant Disease Detection", page_icon="🌱")

# ---------- Helpers ----------
@st.cache_resource
def load_model(path="model_fast_hybrid.joblib"):
    d = joblib.load(path)
    return d["scaler"], d["pca"], d["model"]

@st.cache_data
def load_samples_for_pca(hybrid_csv="hybrid_features.csv", labels_csv="labels.csv", n_samples=1000):
    # load a subset for PCA scatter visualization
    if not os.path.exists(hybrid_csv) or not os.path.exists(labels_csv):
        return None, None, None
    df = pd.read_csv(hybrid_csv)
    labels = pd.read_csv(labels_csv)
    # merge label column index alignment (our hybrid_features.csv rows correspond to labels.csv rows)
    # We assume same row order from extraction
    # We'll sample only VAL rows for clarity
    val_idx = labels[labels["split"] == "val"].index.to_list()
    val_idx = random.sample(val_idx, min(n_samples, len(val_idx)))
    df_sub = df.loc[val_idx].reset_index(drop=True)
    y = df_sub["label"].values
    X = df_sub.drop(["label"], axis=1).values
    return X, y, df_sub

def pil_from_cv2(img_bgr):
    # convert BGR to RGB for plotting
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def plot_hist_hsv(img_rgb, ax=None):
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    if ax is None:
        fig, ax = plt.subplots(1,1, figsize=(4,2.5))
    else:
        fig = ax.figure
    ax.plot(np.histogram(h.ravel(), bins=50, range=(0,255))[0], label='H', alpha=0.8)
    ax.plot(np.histogram(s.ravel(), bins=50, range=(0,255))[0], label='S', alpha=0.8)
    ax.plot(np.histogram(v.ravel(), bins=50, range=(0,255))[0], label='V', alpha=0.8)
    ax.set_title("HSV Histograms")
    ax.legend()
    plt.tight_layout()
    return fig

def compute_lbp_image(gray):
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    # normalize for display
    lbp_norm = (lbp - lbp.min()) / (lbp.max() - lbp.min() + 1e-8)
    lbp_img = (lbp_norm * 255).astype("uint8")
    return lbp_img

def compute_glcm_heatmap(gray):
    # produce a reduced-resolution GLCM heatmap for visualization
    img_small = cv2.resize(gray, (128,128))
    gl = graycomatrix(img_small, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    # compute contrast map across levels by reducing matrix
    props = {
        'contrast': graycoprops(gl, 'contrast')[0,0],
        'energy': graycoprops(gl, 'energy')[0,0],
        'homogeneity': graycoprops(gl, 'homogeneity')[0,0],
        'correlation': graycoprops(gl, 'correlation')[0,0]
    }
    # We'll make a small bar-like heat representation
    values = [props['contrast'], props['energy'], props['homogeneity'], props['correlation']]
    return props, values

def edge_and_corners(gray):
    edges = cv2.Canny(gray, 80, 180)
    # Harris corner
    gray_f = np.float32(gray)
    harris = cv2.cornerHarris(gray_f, 2, 3, 0.04)
    harris_norm = (harris - harris.min()) / (harris.max() - harris.min() + 1e-8)
    corners = (harris_norm > 0.02).astype("uint8") * 255
    return edges, corners

def model_feature_importances(stack_model, top_k=10):
    # Try to extract RF importances from stacking model; fallback to zeros
    try:
        # For sklearn StackingClassifier, named_estimators_ contains fitted estimators
        rf = stack_model.named_estimators_.get('rf', None)
        if rf is None:
            # maybe estimator named differently - take first estimator with feature_importances_
            for est in stack_model.named_estimators_.values():
                if hasattr(est, "feature_importances_"):
                    rf = est
                    break
        if rf is None:
            return None
        importances = rf.feature_importances_
        # we are operating in PCA space; label top components
        idx = np.argsort(importances)[::-1][:top_k]
        return idx, importances[idx]
    except Exception as e:
        return None

def make_downloadable_csv(df_report, filename="prediction_report.csv"):
    csv = df_report.to_csv(index=False).encode('utf-8')
    b64 = base64.b64encode(csv).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">📥 Download prediction report (CSV)</a>'
    return href

# ---------- Load model & light resources ----------
with st.spinner("Loading model & PCA..."):
    scaler, pca, stack = load_model("model_fast_hybrid.joblib")

# small UI header
st.title("🌱 Advanced Plant Disease Detection — Explainable Hybrid ML")
st.markdown(
    "Upload a leaf image (or sample from dataset). The app shows segmentation, multiple feature visualizations, "
    "PCA projection, prediction with confidence and model explanations."
)

col1, col2 = st.columns([1,2])

with col1:
    uploaded = st.file_uploader("Upload leaf image", type=["jpg","jpeg","png"])
    st.write("Or pick a sample image from Validation set (for reproducible demo):")
    if st.button("Use sample from VAL (random)"):
        # pick random val image
        labels_df = pd.read_csv("labels.csv")
        val_rows = labels_df[labels_df["split"]=="val"]
        sample_row = val_rows.sample(1).iloc[0]
        uploaded_path = sample_row["filename"]
        # read file
        if os.path.exists(uploaded_path):
            uploaded = open(uploaded_path, "rb")
            # convert to an object expected by st.file_uploader (workaround: read bytes)
            uploaded_bytes = uploaded.read()
            uploaded = BytesIO(uploaded_bytes)
        else:
            st.error("Sample image file path not found on disk: " + uploaded_path)
    st.write("")    
    threshold = st.slider("Confidence threshold (below which show 'Not sure')", 0.0, 1.0, 0.5, 0.01)

with col2:
    st.info("Model: `model_fast_hybrid.joblib` (Stacking: RF + KNN -> Meta LR)")

if uploaded is None:
    st.warning("Upload a leaf image to run detection.")
    st.stop()

# ---------- Read image ----------
file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
if img_bgr is None:
    st.error("Cannot read uploaded image. Try another one.")
    st.stop()

# Resize for display but keep copy for processing
disp = cv2.resize(img_bgr.copy(), (600, 600))
img_rgb = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)

# ---------- Segmentation & ROI ----------
with st.spinner("Running segmentation & preparing visuals..."):
    # segmentation on original (not resized) to preserve accuracy, then resize results for display
    full_input = cv2.imdecode(np.asarray(bytearray(file_bytes), dtype=np.uint8), cv2.IMREAD_COLOR)
    leaf_roi, mask = segment_leaf_kmeans(full_input)
    if leaf_roi is None or mask is None:
        leaf_roi = full_input
        mask = np.ones((full_input.shape[0], full_input.shape[1]), dtype="uint8")*255
    roi_disp = cv2.resize(leaf_roi, (400,400))
    mask_disp = cv2.resize(mask, (400,400))

    # compute excess green map for visualization (scaled)
    b,g,r = cv2.split(leaf_roi.astype("float"))
    exg = 2*g - r - b
    exg_norm = ((exg - exg.min()) / (exg.max() - exg.min() + 1e-8) * 255).astype("uint8")
    exg_disp = cv2.resize(exg_norm, (400,400))

    # grayscale for texture ops
    roi_gray = cv2.cvtColor(roi_disp, cv2.COLOR_BGR2GRAY)
    lbp_img = compute_lbp_image(roi_gray)
    props, glcm_vals = compute_glcm_heatmap(roi_gray)
    edges, corners = edge_and_corners(roi_gray)

# --------- LEFT: visuals ---------
vis_col1, vis_col2 = st.columns([1,1])

with vis_col1:
    st.subheader("Input & Segmentation")
    st.image(img_rgb, caption="Original (resized for display)", use_column_width=True)
    st.markdown("**Segmented leaf (ROI)**")
    st.image(cv2.cvtColor(roi_disp, cv2.COLOR_BGR2RGB), caption="Segmented leaf (roi)", width=350)
    st.markdown("**Segmentation mask**")
    st.image(mask_disp, caption="Mask", width=350)
    st.markdown("**Excess Green map (helps segmentation & lesion detection)**")
    st.image(exg_disp, caption="ExG", width=350)

with vis_col2:
    st.subheader("Texture & Edges")
    st.markdown("**Local Binary Pattern (LBP)**")
    st.image(lbp_img, caption="LBP image", width=350)
    st.markdown("**GLCM summary (contrast, energy, homogeneity, correlation)**")
    fig_glcm = plt.figure(figsize=(4,2.2))
    sns.barplot(x=list(props.keys()), y=list(props.values()), palette="viridis")
    plt.title("GLCM properties")
    plt.tight_layout()
    st.pyplot(fig_glcm)
    st.markdown("**Edges + Harris corners overlay**")
    # overlay edges and corners on ROI
    overlay = roi_disp.copy()
    overlay[edges>0] = [255,0,0]   # red edges
    overlay[corners>0] = [0,255,0] # green corners
    st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Edges (red) + Corners (green)", width=350)

# ---------- Feature extraction + prediction ----------
with st.spinner("Extracting features and predicting..."):
    # Save a temp image path for extractor which expects a path
    tmp_path = "temp_input.jpg"
    cv2.imwrite(tmp_path, full_input)
    feats = extract_final_features(tmp_path)  # returns numpy feature vector same as training
    # scale => pca => predict
    feats_scaled = scaler.transform([feats])
    feats_pca = pca.transform(feats_scaled)
    probs = stack.predict_proba(feats_pca)[0]
    pred = stack.predict(feats_pca)[0]
    top_prob = probs.max()
    # probabilities for top-5 classes
    class_names = stack.classes_
    probs_sorted_idx = np.argsort(probs)[::-1]
    top5_idx = probs_sorted_idx[:5]
    top5 = [(class_names[i], float(probs[i])) for i in top5_idx]

# ---------- Prediction card ----------
st.markdown("---")
pred_col1, pred_col2, pred_col3 = st.columns([1,1,1])

with pred_col1:
    st.subheader("🔍 Prediction")
    if top_prob < threshold:
        st.warning(f"❓ Not sure — Low confidence ({top_prob*100:.2f}%). Try a clearer image or plain background.")
    else:
        st.success(f"🌿 Detected: **{pred}**  •  Confidence: **{top_prob*100:.2f}%**")
    st.write("Top-5 model probabilities:")
    for name, p in top5:
        st.write(f"- **{name}**: {p*100:.2f}%")

with pred_col2:
    st.subheader("📊 Probability distribution")
    fig, ax = plt.subplots(figsize=(4,3))
    sns.barplot(x=[p*100 for p in probs[top5_idx]], y=[class_names[i] for i in top5_idx], orient='h')
    ax.set_xlabel("Probability (%)")
    plt.tight_layout()
    st.pyplot(fig)

with pred_col3:
    st.subheader("📈 Feature importance (RF)")
    imp = model_feature_importances(stack, top_k=10)
    if imp is None:
        st.info("Feature importances unavailable (stacking / model). Showing PCA component magnitudes instead.")
        # show PCA components magnitude for this sample
        comp = np.abs(feats_pca[0])
        top_pc_idx = np.argsort(comp)[::-1][:10]
        pcs = comp[top_pc_idx]
        fig2, ax2 = plt.subplots(figsize=(4,3))
        sns.barplot(x=pcs, y=[f"PC{int(i)}" for i in top_pc_idx], orient='h')
        ax2.set_xlabel("Absolute component value")
        plt.tight_layout()
        st.pyplot(fig2)
    else:
        idxs, values = imp
        # names are PC indices (since model trained on PCA space)
        labels = [f"PC{int(i)}" for i in idxs]
        fig2, ax2 = plt.subplots(figsize=(4,3))
        sns.barplot(x=values, y=labels, orient='h')
        ax2.set_xlabel("Importance (RF)")
        plt.tight_layout()
        st.pyplot(fig2)

# ---------- PCA projection (visual) ----------
st.markdown("---")
st.subheader("PCA projection (VAL samples vs. this input)")
pca_data = load_samples_for_pca(n_samples=800)
if pca_data is None:
    st.info("PCA scatter not available (missing hybrid_features.csv or labels.csv)")
else:
    X_samp, y_samp, df_sub = pca_data
    # scale + pca
    X_samp_scaled = scaler.transform(X_samp)
    X_samp_pca = pca.transform(X_samp_scaled)
    # take first 2 components
    comp_x = X_samp_pca[:,0]
    comp_y = X_samp_pca[:,1]
    # this input
    this_x = feats_pca[0,0]
    this_y = feats_pca[0,1]
    fig3, ax3 = plt.subplots(figsize=(6,4))
    # plot sample points colored by label (limited unique labels)
    uniq = np.unique(y_samp)
    # sample per-label to reduce overlap
    colors = plt.cm.tab20(np.linspace(0,1,min(len(uniq),20)))
    label_to_color = {lab: colors[i % len(colors)] for i,lab in enumerate(uniq)}
    for lab in uniq:
        mask = (y_samp == lab)
        ax3.scatter(comp_x[mask], comp_y[mask], s=8, c=[label_to_color[lab]], label=str(lab), alpha=0.5)
    ax3.scatter(this_x, this_y, s=120, c='black', marker='X', label='Input', edgecolors='white')
    ax3.set_xlabel("PC1")
    ax3.set_ylabel("PC2")
    ax3.legend(bbox_to_anchor=(1.01, 1.0), loc='upper left', fontsize='small', ncol=1)
    st.pyplot(fig3)

# ---------- Diagnostics & explanations ----------
st.markdown("---")
st.subheader("Diagnostics & Explanation")
st.write("**What the model used:**")
st.write("- Segmentation: LAB + KMeans (background removal).")
st.write("- Color features: HSV moments (mean, std, skew).")
st.write("- Texture features: GLCM (contrast, energy, homogeneity, correlation) + LBP histogram.")
st.write("- Shape & edges: Hu moments, contour area, perimeter, edge/corner density.")
st.write("- Frequency: FFT band energies.")
st.write("- Dimensionality reduction: PCA (95% variance).")
st.write("- Classifier: Stacking ensemble (RandomForest + KNN → meta LogisticRegression).")
st.write("")
st.write("**Why this result might be wrong:**")
st.write("- Blurry image, severe occlusion, or heavy background clutter.")
st.write("- Drastically different lighting than dataset (try using a plain background).")
st.write("- Very small leaf portion in the photo.")

# ---------- Produce downloadable report ----------
st.markdown("---")
st.subheader("Export / Save")
report_df = pd.DataFrame({
    "predicted_label":[pred],
    "confidence":[top_prob],
    "top1":[top5[0][0]],
    "top1_prob":[top5[0][1]],
    "top2":[top5[1][0]],
    "top2_prob":[top5[1][1]] if len(top5)>1 else [None],
    "notes":[ "" ]
})
# create csv download link
st.markdown(make_downloadable_csv(report_df, "prediction_report.csv"), unsafe_allow_html=True)

st.success("Done — all visualizations generated. Use these outputs in your report/viva.")
st.markdown("If you want, I can now: provide a printable PDF report, a PowerPoint slide deck of results, or a written project report. Tell me which one.")
