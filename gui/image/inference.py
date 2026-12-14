import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern



IMAGE_SIZE = (128, 128)
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
HSV_BINS = 4
HSV_GRID = 2
LBP_RADIUS = 1
LBP_POINTS = 24
LBP_GRID = 4
EXPECTED_FEATURES = 2436


def extract_single_image_features(image):

    image = np.asarray(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected an RGB image with shape (height, width, 3); got {image.shape}"
        )

    # Notebook preprocessing: resize to 128x128, then scale to [0, 1].
    image = cv2.resize(image, IMAGE_SIZE)
    image = (image / 255.0).astype("float32")

    # 1. HOG: 9 orientations, 16x16 pixels/cell, 2x2 cells/block.
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hog_features = hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        feature_vector=True,
    )

    # 2. Spatial HSV: 2x2 grid, 4 bins per channel => 4 * 4^3 = 256.
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hsv_features = []

    for row in np.array_split(hsv, HSV_GRID, axis=0):
        for block in np.array_split(row, HSV_GRID, axis=1):
            hist = cv2.calcHist(
                [block],
                [0, 1, 2],
                None,
                [HSV_BINS, HSV_BINS, HSV_BINS],
                [0, 360.001, 0, 1.001, 0, 1.001],
            )
            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-7)
            hsv_features.extend(hist)

    # 3. LBP: radius=1, points=24, uniform => 26 bins per block;
    #    4x4 grid => 16 * 26 = 416 features.
    gray_uint8 = (gray * 255).astype("uint8")
    lbp = local_binary_pattern(
        gray_uint8,
        LBP_POINTS,
        LBP_RADIUS,
        method="uniform",
    )

    lbp_features = []
    lbp_bins = LBP_POINTS + 2

    for row in np.array_split(lbp, LBP_GRID, axis=0):
        for block in np.array_split(row, LBP_GRID, axis=1):
            hist, _ = np.histogram(
                block,
                bins=lbp_bins,
                range=(0, lbp_bins),
            )
            hist = hist / (hist.sum() + 1e-7)
            lbp_features.extend(hist)

    combined_features = np.hstack([
        hog_features,
        hsv_features,
        lbp_features,
    ]).astype(np.float32)

    if combined_features.size != EXPECTED_FEATURES:
        raise ValueError(
            f"Feature extraction produced {combined_features.size} features; "
            f"the notebook expects {EXPECTED_FEATURES}."
        )

    return combined_features.reshape(1, -1)

