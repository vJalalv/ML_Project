from pathlib import Path

import joblib
import streamlit as st

from preprocess import clean_text

# ../models relative to this file, so it works no matter where you run it from
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@st.cache_resource
def load():
    tfidf = joblib.load(MODELS_DIR / "tfidf.pkl")
    models = {
        "Logistic Regression": joblib.load(MODELS_DIR / "lr.pkl"),
        "Linear SVM": joblib.load(MODELS_DIR / "svm.pkl"),
    }
    return tfidf, models


tfidf, models = load()

st.title("SMS Spam Detector")

model_name = st.selectbox("Choose model", list(models))
text = st.text_area("Enter the message", height=150)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter a message first.")
    else:
        X = tfidf.transform([clean_text(text)])
        model = models[model_name]

        if model.predict(X)[0] == 1:
            st.error("Spam")
        else:
            st.success("Ham (not spam)")

        if hasattr(model, "predict_proba"):
            st.write(f"Spam probability: {model.predict_proba(X)[0][1]:.2%}")
        else:
            score = model.decision_function(X)[0]
            st.write(f"Decision score: {score:.2f} (positive = spam, negative = ham)")
