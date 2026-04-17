import streamlit as st
import joblib
import numpy as np
from lime.lime_text import LimeTextExplainer
from newspaper import Article

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="🧠",
    layout="wide"
)

# -----------------------------
# TITLE
# -----------------------------
st.title("🧠 AI Fake News Detection System")
st.markdown("Detect whether a news article is **REAL or FAKE** using Machine Learning")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("📌 About Project")
st.sidebar.info("""
This project uses NLP and ML models to classify news articles.
Includes:
- Logistic Regression
- Explainable AI (LIME)
- URL-based news detection
""")

# -----------------------------
# LOAD MODELS
# -----------------------------
@st.cache_resource
def load_models():
    model = joblib.load("outputs/model.joblib")
    vectorizer = joblib.load("outputs/vectorizer.joblib")
    return model, vectorizer

model, vectorizer = load_models()

# -----------------------------
# INPUT TYPE
# -----------------------------
option = st.radio("Choose Input Type:", ["Text Input", "URL Input"])

input_text = ""

# -----------------------------
# TEXT INPUT
# -----------------------------
if option == "Text Input":
    input_text = st.text_area("Enter News Text")

# -----------------------------
# URL INPUT
# -----------------------------
elif option == "URL Input":
    url = st.text_input("Enter News URL")

    if url:
        try:
            article = Article(url)
            article.download()
            article.parse()
            input_text = article.text
            st.write("### Extracted Article:")
            st.write(input_text[:500] + "...")
        except:
            st.error("Unable to fetch article. Try another URL.")

# -----------------------------
# PREDICT BUTTON
# -----------------------------
if st.button("🔍 Analyze News"):

    if input_text.strip() == "":
        st.warning("Please enter some text or URL")
    else:
        # Transform input
        transformed = vectorizer.transform([input_text])

        # Prediction
        prediction = model.predict(transformed)[0]
        proba = model.predict_proba(transformed)[0]

        # Results
        if prediction == 1:
            st.error("🚨 FAKE NEWS DETECTED")
        else:
            st.success("✅ REAL NEWS")

        # Confidence
        st.subheader("📊 Confidence Score")
        st.write(f"Real: {proba[0]:.2f}")
        st.write(f"Fake: {proba[1]:.2f}")

        # Progress bars
        st.progress(int(proba[1] * 100))

        # -----------------------------
        # EXPLAINABLE AI (LIME)
        # -----------------------------
        st.subheader("🔍 Why this prediction?")

        explainer = LimeTextExplainer(class_names=["Real", "Fake"])

        exp = explainer.explain_instance(
            input_text,
            model.predict_proba,
            num_features=10
        )

        explanation = exp.as_list()

        for word, score in explanation:
            st.write(f"{word} : {score:.3f}")

# -----------------------------
# DASHBOARD SECTION
# -----------------------------
st.sidebar.subheader("📊 Model Performance")

try:
    st.sidebar.image("outputs/confusion_matrix.png")
    st.sidebar.image("outputs/roc_curve.png")
except:
    st.sidebar.write("Run training to generate charts")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("Developed as MSc AI Final Year Project")