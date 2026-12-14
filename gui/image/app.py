import joblib
import numpy as np
import streamlit as st
from pathlib import Path
from PIL import Image

from inference import extract_single_image_features


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Animal Species Classifier",
    page_icon="🐾",
    layout="centered",
)


# =========================================================
# 2. PATHS AND MODEL LOADING
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

# Support both layouts:
#   project_root/app.py + project_root/models/image/
#   project_root/app/app.py + project_root/models/image/
MODEL_DIR_CANDIDATES = [
    BASE_DIR / "models" / "image",
   BASE_DIR.parent.parent / "models" / "image",
]
MODELS_DIR = next(
    (path for path in MODEL_DIR_CANDIDATES if path.is_dir()),
    MODEL_DIR_CANDIDATES[0],
)

MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.pkl",
    "KNN": MODELS_DIR / "knn.pkl",
    "K-Means": MODELS_DIR / "kmeans.pkl",
}


@st.cache_resource
def load_models(model_dir_string):
    model_dir = Path(model_dir_string)
    loaded = {}

    for model_name, filename in MODEL_FILES.items():
        path = model_dir / filename.name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {model_name} model: {path}"
            )
        loaded[model_name] = joblib.load(path)

    # All three notebook artifacts should share the same fitted preprocessing.
    reference = loaded["KNN"]
    for model_name, artifact in loaded.items():
        if not all(key in artifact for key in ("model", "scaler", "pca", "encoder", "n_components")):
            raise KeyError(
                f"{model_name} artifact is missing one of: "
                "model, scaler, pca, encoder, n_components"
            )
        if artifact["scaler"].n_features_in_ != 2436:
            raise ValueError(
                f"{model_name}: scaler expects "
                f"{artifact['scaler'].n_features_in_} features, not 2436."
            )
        if artifact["pca"].n_components_ != reference["pca"].n_components_:
            raise ValueError("The saved models do not share the same fitted PCA.")
    return loaded


try:
    artifacts_by_name = load_models(str(MODELS_DIR))
except Exception as exc:
    st.error(f"Could not load the trained models: {exc}")
    st.info(
        "Expected files: models/image/logistic_regression.pkl, "
        "models/image/knn.pkl, and models/image/kmeans.pkl."
    )
    st.stop()


# =========================================================
# 3. PREDICTION
# =========================================================
def aligned_probabilities(model, features, n_classes):
    raw_probabilities = model.predict_proba(features)[0]
    aligned = np.zeros(n_classes, dtype=float)

    for column, class_id in enumerate(model.classes_):
        aligned[int(class_id)] = raw_probabilities[column]

    return aligned


def predict_animal(image, selected_model):
    artifact = artifacts_by_name[selected_model]
    model = artifact["model"]
    scaler = artifact["scaler"]
    pca = artifact["pca"]
    encoder = artifact["encoder"]
    n_components = int(artifact["n_components"])

    features = extract_single_image_features(image)

    if features.shape[1] != scaler.n_features_in_:
        raise ValueError(
            f"Feature mismatch: scaler expects {scaler.n_features_in_}, "
            f"but inference produced {features.shape[1]}."
        )

    # Exactly the fitted training preprocessing: same StandardScaler and PCA.
    scaled_features = scaler.transform(features)
    pca_features = pca.transform(scaled_features)
    selected_features = pca_features[:, :n_components]

    if selected_model == "K-Means":
        if "mapping" not in artifact:
            raise KeyError("K-Means artifact is missing its cluster-to-class mapping.")

        cluster_distances = model.transform(selected_features)[0]
        predicted_cluster = int(np.argmin(cluster_distances))
        class_id = int(artifact["mapping"][predicted_cluster])

        # This is a distance-derived display score, not a calibrated probability.
        affinities = np.exp(-(cluster_distances - cluster_distances.min()))
        class_scores = np.zeros(len(encoder.classes_), dtype=float)
        for cluster_id, affinity in enumerate(affinities):
            mapped_class = int(artifact["mapping"][cluster_id])
            class_scores[mapped_class] += affinity
        class_scores /= class_scores.sum()
        score = float(class_scores[class_id])
        score_label = "Cluster affinity score"
    else:
        class_scores = aligned_probabilities(
            model,
            selected_features,
            len(encoder.classes_),
        )
        class_id = int(np.argmax(class_scores))
        score = float(class_scores[class_id])
        score_label = "Model probability"

    predicted_label = encoder.inverse_transform([class_id])[0]
    return predicted_label, score, score_label


# =========================================================
# 4. USER INTERFACE
# =========================================================
st.title("🐾 Animal Species Classifier")
st.write(
    "Upload an animal image and choose a machine-learning model "
    "to classify it."
)

st.caption(f"Models loaded from: {MODELS_DIR}")
st.divider()

selected_model = st.selectbox(
    "Choose Model",
    ["K-Means", "KNN", "Logistic Regression"],
)

uploaded_file = st.file_uploader(
    "Upload an Animal Image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(
            image,
            caption="Uploaded Animal Image",
            use_container_width=True,
        )

        if st.button("Predict", use_container_width=True):
            with st.spinner("Analyzing image..."):
                prediction, score, score_label = predict_animal(
                    np.asarray(image),
                    selected_model,
                )

            st.success(f"Prediction: {prediction}")
            st.metric(score_label, f"{score * 100:.2f}%")
            st.caption(f"Model used: {selected_model}")

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.divider()
