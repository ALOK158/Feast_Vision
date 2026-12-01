import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
import streamlit as st
from PIL import Image

from api.class_names import CLASS_NAMES

# Streamlit UI
st.set_page_config(page_title="Image Classifier", layout="centered")  # Set this first

MODEL_PATH = Path(__file__).resolve().parent / "food_classifier_model" / "food_classifier.onnx"


def get_api_url():
    try:
        secret_url = st.secrets.get("FEASTAI_API_URL")
    except Exception:
        secret_url = None
    return (
        os.getenv("FEASTAI_API_URL", secret_url or "")
        .strip()
        .rstrip("/")
    )


@st.cache_resource
def load_local_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"ONNX model not found: {MODEL_PATH}")
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"],
    )
    return session, session.get_inputs()[0].name


def predict_locally(uploaded_file):
    uploaded_file.seek(0)
    image = Image.open(uploaded_file).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    input_tensor = np.asarray(image, dtype=np.float32)[np.newaxis, ...]
    session, input_name = load_local_model()
    probabilities = np.asarray(
        session.run(None, {input_name: input_tensor})[0],
        dtype=np.float32,
    ).reshape(-1)
    top_indices = np.argsort(probabilities)[-5:][::-1]
    return [
        {
            "label": CLASS_NAMES[index],
            "confidence": float(probabilities[index]),
        }
        for index in top_indices
    ]


API_URL = get_api_url()

# Streamlit UI
st.title("🔍 Image Classification App")
st.write("Upload an image to see the top 5 class predictions from the trained model.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Classify image", type="primary"):
        with st.spinner("Classifying..."):
            predictions = None
            if API_URL:
                try:
                    uploaded_file.seek(0)
                    response = requests.post(
                        f"{API_URL}/predict",
                        params={"top_k": 5},
                        files={"image": (uploaded_file.name, uploaded_file, uploaded_file.type)},
                        timeout=30,
                    )
                    if not response.ok:
                        try:
                            detail = response.json().get("detail", response.text)
                        except requests.exceptions.JSONDecodeError:
                            detail = response.text
                        st.warning(
                            f"API error ({response.status_code}): {detail}. "
                            "Using the bundled model instead."
                        )
                    else:
                        predictions = response.json().get("predictions", [])
                        if not predictions:
                            st.warning("The API did not return predictions. Using the bundled model.")
                except requests.exceptions.RequestException as exc:
                    st.warning(f"API unavailable: {exc}. Using the bundled model instead.")

            if predictions is None:
                try:
                    predictions = predict_locally(uploaded_file)
                except Exception as exc:
                    st.error(f"Could not run local prediction: {exc}")

            if predictions:
                st.subheader("Top 5 Predictions:")
                for prediction in predictions:
                    st.write(
                        f"🔹 **{prediction['label']}** — "
                        f"Confidence: `{prediction['confidence']:.4f}`"
                    )
