import html
import re
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from scipy.sparse import hstack

MODEL_PATH = Path(__file__).parent / "sarcasm_model.joblib"
if not MODEL_PATH.exists():
    MODEL_PATH = Path(__file__).parent.parent / "models" / "sarcasm_model.joblib"

artifact = joblib.load(MODEL_PATH)


def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


st.set_page_config(page_title="Sarcasm Detector", layout="centered")
st.title("Sarcasm Detector for News Headlines")
st.write("AIC354 Assignment 4 — tuned Logistic Regression on word + character TF-IDF features.")

headline = st.text_area("Enter a news headline", height=100)
if st.button("Predict"):
    if not headline.strip():
        st.warning("Please enter a headline.")
    else:
        cleaned = [clean_text(headline)]
        matrix = hstack([
            artifact["word_vectorizer"].transform(cleaned),
            artifact["char_vectorizer"].transform(cleaned),
        ]).tocsr()
        model = artifact["model"]
        label = int(model.predict(matrix)[0])
        if hasattr(model, "predict_proba"):
            probability = float(model.predict_proba(matrix)[0, 1])
        elif hasattr(model, "decision_function"):
            probability = float(1.0 / (1.0 + np.exp(-model.decision_function(matrix)[0])))
        else:
            probability = float(label)
        st.subheader(artifact["label_names"][label])
        st.write(f"Probability of sarcasm: {probability:.4f}")
