"""
Numerical Data Prediction GUI (Medical Insurance Cost - Regression)
===================================================================

Standalone Streamlit module. Run on its own for testing:

    streamlit run gui/numerical/numerical_gui.py

Or import it from the future main application:

    from numerical_gui import render_numerical_gui
    render_numerical_gui()

It only LOADS the artifacts saved by numerical/main_with_markdown.ipynb:
    models/numerical/preprocessor.pkl       (ColumnTransformer: scaler + one-hot)
    models/numerical/linear_regression.pkl  (LinearRegression)
    models/numerical/knn_model.pkl          (KNeighborsRegressor, k=4)
Nothing is retrained here.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------------
# <repo>/gui/numerical/numerical_gui.py  ->  parents[2] == <repo>
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models" / "numerical"
DATA_PATH = PROJECT_ROOT / "numerical" / "data" / "raw.csv"

PREPROCESSOR_FILE = "preprocessor.pkl"
MODEL_FILES = {
    "Linear Regression": "linear_regression.pkl",
    "K-Nearest Neighbors (KNN)": "knn_model.pkl",
}

TARGET_NAME = "charges"
TARGET_LABEL = "Predicted Medical Insurance Charges"
# The dataset does not state a currency; change this symbol if yours differs.
CURRENCY_SYMBOL = "$"

# Display text for the real dataset columns. Columns not listed here still
# render (with a generic label), so the form never depends on this table.
FEATURE_INFO = {
    "age": ("Age", "Age of the primary beneficiary (years)."),
    "sex": ("Sex", "Gender of the insurance contractor."),
    "bmi": ("BMI", "Body Mass Index (kg/m²). Roughly 18.5–24.9 is considered normal."),
    "children": ("Number of children", "Children / dependents covered by the insurance."),
    "smoker": ("Smoker", "Whether the beneficiary smokes."),
    "region": ("Region", "Residential area of the beneficiary."),
}
# Logical grouping of the form (only columns that really exist are shown).
FORM_GROUPS = [
    ("Personal details", ["age", "sex", "bmi"]),
    ("Family & lifestyle", ["children", "smoker"]),
    ("Location", ["region"]),
]


class ArtifactError(Exception):
    """Raised with a user-friendly message when a model file cannot be used."""


# ----------------------------------------------------------------------------
# 2. Loading the existing trained artifacts (cached, never retrained)
# ----------------------------------------------------------------------------
def _load_pickle(path: Path, description: str):
    if not path.exists():
        raise ArtifactError(
            f"The {description} file was not found at `{path}`. "
            "Run the numerical notebook (numerical/main_with_markdown.ipynb) "
            "to generate it."
        )
    try:
        return joblib.load(path)
    except Exception as exc:  # corrupted file, incompatible scikit-learn, ...
        raise ArtifactError(
            f"The {description} file `{path.name}` could not be loaded "
            f"({type(exc).__name__}). It may be corrupted or saved with an "
            "incompatible scikit-learn version."
        ) from exc


@st.cache_resource(show_spinner="Loading trained models...")
def load_artifacts() -> dict:
    """Load the preprocessor and both trained models, and sanity-check them."""
    preprocessor = _load_pickle(MODELS_DIR / PREPROCESSOR_FILE, "preprocessor")
    if not hasattr(preprocessor, "feature_names_in_") or not hasattr(preprocessor, "transformers_"):
        raise ArtifactError("The preprocessor is not a fitted ColumnTransformer.")

    n_expected = len(preprocessor.get_feature_names_out())
    models = {}
    for label, filename in MODEL_FILES.items():
        model = _load_pickle(MODELS_DIR / filename, label)
        if getattr(model, "n_features_in_", n_expected) != n_expected:
            raise ArtifactError(
                f"{label} expects {model.n_features_in_} features but the "
                f"preprocessor produces {n_expected}. The files do not match."
            )
        models[label] = model
    return {"preprocessor": preprocessor, "models": models}


def build_schema(preprocessor) -> dict:
    """Read the feature schema from the fitted preprocessor (not hard-coded).

    Returns {"order": [...columns in training order...],
             "numeric": [...], "categorical": {column: [categories]}}.
    """
    numeric, categorical = [], {}
    for _, transformer, columns in preprocessor.transformers_:
        if transformer == "drop" or transformer == "passthrough":
            continue
        if hasattr(transformer, "categories_"):  # OneHotEncoder
            for col, cats in zip(columns, transformer.categories_):
                categorical[col] = [str(c) for c in cats]
        else:  # StandardScaler
            numeric.extend(columns)
    return {
        "order": list(preprocessor.feature_names_in_),
        "numeric": numeric,
        "categorical": categorical,
    }


@st.cache_data(show_spinner=False)
def load_numeric_stats(columns: tuple) -> dict:
    """Min / max / median / integer-ness of numeric features from the dataset.

    The dataset is only READ (never modified). If it is unavailable we return
    an empty dict and the form falls back to generic non-negative limits.
    """
    if not DATA_PATH.exists():
        return {}
    try:
        df = pd.read_csv(DATA_PATH).drop_duplicates()
        return {
            col: {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "median": float(df[col].median()),
                "is_int": bool(pd.api.types.is_integer_dtype(df[col])),
            }
            for col in columns
            if col in df.columns
        }
    except Exception:
        return {}


# ----------------------------------------------------------------------------
# 3. Input widgets
# ----------------------------------------------------------------------------
def _label_and_help(col: str) -> tuple[str, str]:
    return FEATURE_INFO.get(col, (col.replace("_", " ").title(), ""))


def _render_feature(col: str, schema: dict, stats: dict):
    """Draw the right widget for one feature and return its raw value."""
    label, help_text = _label_and_help(col)

    if col in schema["categorical"]:
        return st.selectbox(
            label,
            options=schema["categorical"][col],
            index=None,                      # force an explicit choice
            placeholder="Select an option",
            help=help_text or None,
            key=f"num_gui_{col}",
        )

    # Numerical fields are unrestricted: no min/max bounds. The dataset is only
    # used to pick a starting value (median) and whether the feature is an integer.
    s = stats.get(col)
    if s is not None and s["is_int"]:
        return st.number_input(label, value=int(round(s["median"])), step=1, format="%d",
                               help=help_text or None, key=f"num_gui_{col}")
    default = round(s["median"], 1) if s is not None else 0.0
    return st.number_input(label, value=float(default), step=0.1, format="%.2f",
                           help=help_text or None, key=f"num_gui_{col}")


# ----------------------------------------------------------------------------
# 4. Validation and prediction
# ----------------------------------------------------------------------------
def validate_inputs(values: dict, schema: dict) -> list[str]:
    """Validate categorical fields only. Numerical fields are not validated."""
    problems = []
    for col, options in schema["categorical"].items():
        label, _ = _label_and_help(col)
        value = values.get(col)
        if value is None:
            problems.append(f"**{label}** is required. Please select an option.")
        elif str(value) not in options:
            problems.append(f"**{label}**: '{value}' is not an available option.")
    return problems


def predict(values: dict, model_name: str, artifacts: dict, schema: dict) -> tuple[float, pd.DataFrame]:
    """Build the input DataFrame, preprocess exactly as in training, predict."""
    row = {}
    for col in schema["order"]:
        row[col] = float(values[col]) if col in schema["numeric"] else str(values[col])
    # Same column names and order as the training data.
    input_df = pd.DataFrame([row], columns=schema["order"])

    processed = artifacts["preprocessor"].transform(input_df)  # scaler + one-hot
    model = artifacts["models"][model_name]
    return float(model.predict(processed)[0]), input_df


# ----------------------------------------------------------------------------
# 5. Public entry point
# ----------------------------------------------------------------------------
def render_numerical_gui() -> None:
    """Render the whole Numerical Data Prediction page."""
    st.title("Numerical Data Prediction")
    st.write(
        "Estimate **medical insurance charges** from personal and lifestyle "
        "information. Enter the details below, choose a trained regression "
        "model, and click **Predict**."
    )

    # --- Load artifacts (clear message instead of a traceback) --------------
    try:
        artifacts = load_artifacts()
    except ArtifactError as err:
        st.error(f"Cannot start the prediction module. {err}")
        return
    except Exception:
        st.error("Unexpected problem while loading the models. "
                 "Please check the files in `models/numerical/`.")
        return

    schema = build_schema(artifacts["preprocessor"])
    stats = load_numeric_stats(tuple(schema["numeric"]))
    if not stats:
        st.warning(f"Dataset `{DATA_PATH.name}` could not be read, so numerical "
                   "fields start at 0 instead of typical values. Predictions are still valid.")

    # --- Input form ----------------------------------------------------------
    values: dict = {}
    with st.form("numerical_prediction_form"):
        st.subheader("1. Choose a model")
        model_name = st.radio(
            "Regression model",
            options=list(artifacts["models"]),
            horizontal=True,
            label_visibility="collapsed",
            key="num_gui_model",
        )

        st.subheader("2. Enter the features")
        groups = [(t, [c for c in cols if c in schema["order"]]) for t, cols in FORM_GROUPS]
        leftovers = [c for c in schema["order"] if not any(c in cols for _, cols in groups)]
        if leftovers:  # any feature not in FORM_GROUPS is still displayed
            groups.append(("Other features", leftovers))

        for title, cols in groups:
            if not cols:
                continue
            st.markdown(f"**{title}**")
            columns = st.columns(len(cols))
            for container, col in zip(columns, cols):
                with container:
                    values[col] = _render_feature(col, schema, stats)

        submitted = st.form_submit_button("Predict", type="primary")

    # --- Results -------------------------------------------------------------
    st.subheader("3. Prediction result")
    if not submitted:
        st.info("Fill in the form and click **Predict** to see the result.")
        return

    problems = validate_inputs(values, schema)
    if problems:
        st.error("Please correct the following before predicting:")
        for p in problems:
            st.markdown(f"- {p}")
        return

    try:
        prediction, input_df = predict(values, model_name, artifacts, schema)
    except Exception:
        st.error("The prediction could not be completed. Please check that the "
                 "values you entered are valid and try again.")
        return

    with st.container(border=True):
        left, right = st.columns([2, 1])
        sign = "-" if prediction < 0 else ""
        left.metric(TARGET_LABEL, f"{sign}{CURRENCY_SYMBOL}{abs(prediction):,.2f}")
        right.metric("Model used", model_name)

    if prediction < 0:
        st.warning("The linear model returned a negative value, which is not a "
                   "meaningful insurance charge. The inputs are probably at an "
                   "extreme of the training data; try the KNN model for comparison.")
    else:
        st.success("Prediction completed successfully.")

    with st.expander("Show the input record sent to the model"):
        st.dataframe(input_df, hide_index=True)


# ----------------------------------------------------------------------------
# 6. Standalone mode
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # set_page_config belongs to the host app when this module is embedded,
    # so it is only called when running this file directly.
    st.set_page_config(page_title="Numerical Data Prediction", page_icon="📊", layout="centered")
    render_numerical_gui()
