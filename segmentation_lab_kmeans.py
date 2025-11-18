import cv2
import numpy as np

def segment_leaf_kmeans(img, k=2):
    """
    Segment leaf using LAB + KMeans (industry standard).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    h, w, _ = img.shape
    reshaped = lab.reshape((-1, 3))

    reshaped = np.float32(reshaped)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, labels, centers = cv2.kmeans(
        reshaped,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_RANDOM_CENTERS
    )

    labels = labels.reshape((h, w))
    mask = (labels == np.argmin(np.mean(centers, axis=1))).astype("uint8") * 255

    mask = cv2.medianBlur(mask, 11)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return img, mask

    c = max(contours, key=cv2.contourArea)
    x, y, w2, h2 = cv2.boundingRect(c)
    leaf = img[y:y+h2, x:x+w2]

    return leaf, mask
