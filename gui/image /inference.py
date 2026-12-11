
import cv2
import numpy as np

from skimage.feature import hog, local_binary_pattern


def extract_single_image_features(image):

    # Resize and normalize
    image = cv2.resize(image, (128, 128))
    image = (image / 255.0).astype("float32")

    # 1. HOG Features
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    # 2. Spatial HSV Features
    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2HSV
    )

    hsv_features = []

    rows = np.array_split(hsv, 2, axis=0)

    for row in rows:
        blocks = np.array_split(row, 2, axis=1)

        for block in blocks:

            hist = cv2.calcHist(
                [block],
                [0, 1, 2],
                None,
                [6, 6, 6],
                [0, 360.001, 0, 1.001, 0, 1.001]
            )

            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-7)

            hsv_features.extend(hist)

    # 3. LBP Features
    gray_uint8 = (gray * 255).astype("uint8")

    lbp = local_binary_pattern(
        gray_uint8,
        16,
        1,
        method="uniform"
    )

    lbp_features = []

    rows = np.array_split(lbp, 6, axis=0)

    for row in rows:
        blocks = np.array_split(row, 6, axis=1)

        for block in blocks:

            hist, _ = np.histogram(
                block,
                bins=18,
                range=(0, 18)
            )

            hist = hist / (hist.sum() + 1e-7)

            lbp_features.extend(hist)

    # Combine all features in the same training order
    combined_features = np.hstack([
        hog_features,
        hsv_features,
        lbp_features
    ])

    return combined_features.reshape(1, -1)
