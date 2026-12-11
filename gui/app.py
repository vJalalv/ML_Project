import streamlit as st
import numpy as np
import joblib

from PIL import Image
from pathlib import Path
from sklearn.preprocessing import normalize

from inference import extract_single_image_features


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Animal Species Classifier",
    page_icon="🐾",
    layout="centered"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #171717;
    color: white;
}

h1 {
    text-align: center;
    color: white;
}

.result-box {
    background-color: #263f31;
    padding: 20px;
    border-radius: 10px;
    margin-top: 20px;
    text-align: center;
}

.result-title {
    color: #8FE2AC;
    font-size: 16px;
}

.result-class {
    color: white;
    font-size: 32px;
    font-weight: bold;
}

.result-confidence {
    color: #B8DCC5;
    font-size: 16px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD SAVED MODELS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = BASE_DIR.parent

# Models directory
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODELS_DIR / "animal_classifier.pkl"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans.pkl"

@st.cache_resource
def load_models():

    artifacts = joblib.load(MODEL_PATH)
    kmeans_artifacts = joblib.load(KMEANS_MODEL_PATH)

    return artifacts, kmeans_artifacts


try:
    artifacts, kmeans_artifacts = load_models()

    scaler = artifacts["scaler"]
    pca = artifacts["pca"]

    logreg_model = artifacts["logistic_regression"]
    knn_model = artifacts["knn"]

    encoder = artifacts["encoder"]

    knn_n_components = artifacts["knn_n_components"]

    kmeans_model = kmeans_artifacts["model"]
    kmeans_mapping = kmeans_artifacts["mapping"]
    kmeans_n_components = kmeans_artifacts["n_components"]
    kmeans_normalize = kmeans_artifacts["normalize"]

except FileNotFoundError:
    st.error(
        "Model file not found! "
        "Please check the models folder."
    )
    st.stop()

except KeyError as e:
    st.error(f"Missing model artifact: {e}")
    st.stop()


# ==========================================
# 4. MODEL PREDICTION FUNCTION
# ==========================================

def get_aligned_probabilities(model, features, encoder):

    probabilities = model.predict_proba(features)[0]

    # Match model probability columns to encoder class order
    aligned = np.zeros(len(encoder.classes_))

    for i, class_id in enumerate(model.classes_):
        aligned[int(class_id)] = probabilities[i]

    return aligned


def predict_animal(image, selected_model):

    # Extract features from uploaded image
    features = extract_single_image_features(image)

    # Check feature dimensions
    if features.shape[1] != scaler.n_features_in_:
        raise ValueError(
            f"Feature mismatch: expected "
            f"{scaler.n_features_in_}, "
            f"got {features.shape[1]}"
        )

    # Apply the same preprocessing used during training
    scaled_features = scaler.transform(features)

    pca_features = pca.transform(scaled_features)

    if selected_model == "K-Means":
        kmeans_features = pca_features[:, :kmeans_n_components]
        if kmeans_normalize:
            kmeans_features = normalize(kmeans_features)

        # Convert distances to cluster affinities, then combine clusters
        # that map to the same class to get one score per animal class.
        distances = kmeans_model.transform(kmeans_features)[0]
        cluster_affinities = np.exp(-(distances - distances.min()))
        probabilities = np.zeros(len(encoder.classes_), dtype=float)

        for cluster_id, affinity in enumerate(cluster_affinities):
            class_id = int(kmeans_mapping[cluster_id])
            probabilities[class_id] += affinity

        probabilities /= probabilities.sum()

    elif selected_model == "Logistic Regression":

        probabilities = get_aligned_probabilities(
            logreg_model,
            pca_features,
            encoder
        )

    # --------------------------------------
    # KNN
    # --------------------------------------

    elif selected_model == "KNN":

        knn_features = pca_features[:, :knn_n_components]

        probabilities = get_aligned_probabilities(
            knn_model,
            knn_features,
            encoder
        )

    else:
        knn_features = pca_features[:, :knn_n_components]
        probabilities = get_aligned_probabilities(
            knn_model,
            knn_features,
            encoder
        )

    # Get final prediction
    predicted_index = np.argmax(probabilities)

    predicted_class = encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = probabilities[predicted_index] * 100

    return predicted_class, confidence, probabilities


# ==========================================
# 5. GUI HEADER
# ==========================================

st.title("🐾 Animal Species Classifier")

st.write(
    "Upload an animal image and choose a "
    "Machine Learning model to classify it."
)

st.divider()


# ==========================================
# 6. MODEL SELECTION
# ==========================================

selected_model = st.selectbox(
    "Choose Model",
    [
        "K-Means",
        "KNN",
        "Logistic Regression",
    ]
)


# ==========================================
# 7. IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload an Animal Image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 8. DISPLAY IMAGE AND PREDICT
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Animal Image",
        use_container_width=True
    )

    st.divider()

    if st.button("Predict", use_container_width=True):

        try:

            with st.spinner("Analyzing image..."):

                # Convert image to NumPy array
                image_array = np.array(image)

                # Get prediction
                prediction, confidence, probabilities = predict_animal(
                    image_array,
                    selected_model
                )

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-title">PREDICTION</div>
                    <div class="result-class">{prediction}</div>
                    <div class="result-confidence">Highest percentage: {confidence:.2f}%</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # ----------------------------------
            # MODEL INFORMATION
            # ----------------------------------

            st.caption(
                f"Model used: {selected_model}"
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()


