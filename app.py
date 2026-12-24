"""Streamlit app that predicts the Iris species from four flower measurements."""

from pathlib import Path

import joblib
import streamlit as st

MODEL_PATH = Path("iris_model.pkl")
CLASSES = ["Setosa", "Versicolor", "Virginica"]

st.set_page_config(page_title="Iris Flower Prediction")
st.title("Iris Flower Prediction")

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train_model.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=5.8)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, value=3.0)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=4.3)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, value=1.3)

if st.button("Predict"):
    features = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(features)[0]
    confidence = model.predict_proba(features).max()
    st.success(f"Prediction: {CLASSES[prediction]} (confidence {confidence:.0%})")
