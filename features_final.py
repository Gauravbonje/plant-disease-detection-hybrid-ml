import cv2
import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from scipy.stats import skew
from segmentation_lab_kmeans import segment_leaf_kmeans

# -------------------------
# 1. COLOR FEATURES (HSV moments)
# -------------------------

def hsv_color_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    feats = [
        h.mean(), s.mean(), v.mean(),
        h.std(), s.std(), v.std(),
        skew(h.flatten()), skew(s.flatten()), skew(v.flatten())
    ]
    return feats


# -------------------------
# 2. TEXTURE (GLCM + LBP)
# -------------------------

def glcm_features(gray):
    gray = (gray / gray.max() * 255).astype("uint8")
    gl = graycomatrix(gray, distances=[1,2], angles=[0, np.pi/2], levels=256, symmetric=True, normed=True)
    feats = []

    for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
        feats.append(graycoprops(gl, prop).mean())

    return feats

def lbp_features(gray):
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=50, range=(0,50), density=True)
    return hist.tolist()


# -------------------------
# 3. EDGE + CORNERS
# -------------------------

def edge_corner_features(gray):
    edges = cv2.Canny(gray, 80, 180)
    harris = cv2.cornerHarris(gray, 3, 3, 0.05)

    return [
        edges.mean(),
        (harris > 0.01 * harris.max()).mean()
    ]


# -------------------------
# 4. SHAPE FEATURES (contour-based)
# -------------------------

def shape_features(mask):
    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cnts)==0:
        return [0]*8

    c = max(cnts, key=cv2.contourArea)

    area = cv2.contourArea(c)
    per = cv2.arcLength(c, True)
    hu = cv2.HuMoments(cv2.moments(c)).flatten()

    return [area, per] + hu.tolist()


# -------------------------
# 5. FFT (frequency texture)
# -------------------------

def fft_features(gray):
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)

    low = magnitude[:50,:50].mean()
    mid = magnitude[50:150, 50:150].mean()
    high = magnitude.mean()

    return [low, mid, high]


# -------------------------
# MAIN HYBRID FEATURE EXTRACTOR
# -------------------------

def extract_final_features(path):
    img = cv2.imread(path)
    if img is None:
        return np.zeros(200)

    img = cv2.resize(img, (256,256))
    leaf, mask = segment_leaf_kmeans(img)
    leaf = cv2.resize(leaf, (256,256))
    gray = cv2.cvtColor(leaf, cv2.COLOR_BGR2GRAY)

    feats = []
    feats += hsv_color_features(leaf)
    feats += glcm_features(gray)
    feats += lbp_features(gray)
    feats += edge_corner_features(gray)
    feats += shape_features(mask)
    feats += fft_features(gray)

    return np.array(feats, dtype=np.float32)
