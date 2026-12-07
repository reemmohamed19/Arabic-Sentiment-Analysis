
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.finetune import (
    load_demo_model,
    predict_texts as predict_arabert
)

from src.baseline import (
    load_baseline_model,
    predict_texts as predict_bilstm
)


# =====================================
# 1. Paths
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent

ARABERT_DIR = PROJECT_ROOT / "results" / "arabert" / "model"
BILSTM_DIR = PROJECT_ROOT / "results" / "baseline"

COMPARISON_FILE = (
    PROJECT_ROOT / "results" / "evaluation" / "model_comparison.csv"
)


# =====================================
# 2. AraBERT preprocessing
# =====================================

DIACRITICS = re.compile(r'[\u064B-\u065F\u0670]')
TATWEEL = '\u0640'


def light_clean(text):
    text = str(text)
    text = DIACRITICS.sub('', text)
    text = text.replace(TATWEEL, '')
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# =====================================
# 3. Load models once
# =====================================

@st.cache_resource
def load_arabert():
    return load_demo_model(ARABERT_DIR)


@st.cache_resource
def load_bilstm():
    return load_baseline_model(BILSTM_DIR)


# =====================================
# 4. Prediction helper
# =====================================

def format_prediction(probabilities):

    negative_prob = float(probabilities[0])
    positive_prob = float(probabilities[1])

    prediction = (
        "Positive"
        if positive_prob >= negative_prob
        else "Negative"
    )

    confidence = max(negative_prob, positive_prob)

    return {
        "prediction": prediction,
        "confidence": confidence,
        "negative": negative_prob,
        "positive": positive_prob
    }


# =====================================
# 5. Page configuration
# =====================================

st.set_page_config(
    page_title="Arabic Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

st.markdown(
    """
    <style>
    :root {
        --navy: #101a2d;
        --navy-light: #19263d;
        --navy-card: #1d2b43;
        --red: #d94352;
        --red-hover: #bd3342;
        --text: #f3f5f8;
        --muted: #b7c1d1;
    }

    .stApp {
        background: var(--navy);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(16, 26, 45, 0.9);
    }

    [data-testid="stAppViewContainer"] .main .block-container {
        color: var(--text);
        padding-top: 2rem;
    }

    h1, h2, h3 {
        color: var(--text);
    }

    h1 {
        border-bottom: 3px solid var(--red);
        padding-bottom: 0.5rem;
    }

    p, label, [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }

    [data-testid="stTextArea"] textarea {
        background: var(--navy-light);
        color: var(--text);
        border: 1px solid #40516b;
        border-radius: 0.6rem;
    }

    [data-testid="stTextArea"] textarea:focus {
        border-color: var(--red);
        box-shadow: 0 0 0 1px var(--red);
    }

    .stButton > button {
        background: var(--red);
        color: #ffffff;
        border: 1px solid var(--red);
        border-radius: 0.6rem;
        font-weight: 600;
    }

    .stButton > button:hover {
        background: var(--red-hover);
        border-color: var(--red-hover);
        color: #ffffff;
    }

    [data-testid="stMetric"] {
        background: var(--navy-card);
        border-left: 4px solid var(--red);
        border-radius: 0.5rem;
        padding: 1rem;
    }

    [data-testid="stProgressBar"] > div > div {
        background-color: var(--red);
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Arabic Sentiment Analysis")
st.write(
    "Compare AraBERT and BiLSTM predictions "
    "for Arabic hotel reviews."
)

st.markdown("---")


# =====================================
# 6. Review input
# =====================================

review = st.text_area(
    "Enter your Arabic hotel review:",
    placeholder="اكتب تجربتك مع الفندق هنا...",
    height=180
)


# =====================================
# 7. Run both models
# =====================================

if st.button("Compare Models", use_container_width=True):

    if not review.strip():

        st.warning("Please enter a review first.")

    else:

        try:

            with st.spinner("Loading models and analyzing review..."):

                # Load both models
                arabert_model, arabert_tokenizer, arabert_meta = (
                    load_arabert()
                )

                bilstm_model, bilstm_vocab, bilstm_cfg = (
                    load_bilstm()
                )

                # AraBERT prediction
                arabert_text = light_clean(review)

                start = time.perf_counter()

                arabert_probs = predict_arabert(
                    arabert_model,
                    arabert_tokenizer,
                    [arabert_text],
                    arabert_meta
                )

                arabert_time = time.perf_counter() - start

                # BiLSTM prediction
                start = time.perf_counter()

                bilstm_probs = predict_bilstm(
                    bilstm_model,
                    bilstm_vocab,
                    [review],
                    bilstm_cfg
                )

                bilstm_time = time.perf_counter() - start

                # Format results
                arabert_result = format_prediction(
                    arabert_probs[0]
                )

                bilstm_result = format_prediction(
                    bilstm_probs[0]
                )

            # =====================================
            # 8. Display predictions
            # =====================================

            st.markdown("---")
            st.header("Model Predictions")

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("AraBERT")

                if arabert_result["prediction"] == "Positive":
                    st.success("Positive Sentiment")
                else:
                    st.error("Negative Sentiment")

                st.metric(
                    "Confidence",
                    f"{arabert_result['confidence'] * 100:.2f}%"
                )

                st.write(
                    f"Negative: {arabert_result['negative'] * 100:.2f}%"
                )

                st.progress(arabert_result["negative"])

                st.write(
                    f"Positive: {arabert_result['positive'] * 100:.2f}%"
                )

                st.progress(arabert_result["positive"])

                st.caption(
                    f"Inference time: {arabert_time:.4f} seconds"
                )

            with col2:

                st.subheader("BiLSTM")

                if bilstm_result["prediction"] == "Positive":
                    st.success("Positive Sentiment")
                else:
                    st.error("Negative Sentiment")

                st.metric(
                    "Confidence",
                    f"{bilstm_result['confidence'] * 100:.2f}%"
                )

                st.write(
                    f"Negative: {bilstm_result['negative'] * 100:.2f}%"
                )

                st.progress(bilstm_result["negative"])

                st.write(
                    f"Positive: {bilstm_result['positive'] * 100:.2f}%"
                )

                st.progress(bilstm_result["positive"])

                st.caption(
                    f"Inference time: {bilstm_time:.4f} seconds"
                )

            # =====================================
            # 9. Compare predictions
            # =====================================

            st.markdown("---")
            st.header("Comparison")

            if (
                arabert_result["prediction"]
                == bilstm_result["prediction"]
            ):

                st.success(
                    f"Both models agree: "
                    f"{arabert_result['prediction']}"
                )

            else:

                st.warning(
                    "The models disagree on this review."
                )

            comparison_df = pd.DataFrame({
                "Model": ["AraBERT", "BiLSTM"],
                "Prediction": [
                    arabert_result["prediction"],
                    bilstm_result["prediction"]
                ],
                "Confidence (%)": [
                    arabert_result["confidence"] * 100,
                    bilstm_result["confidence"] * 100
                ],
                "Inference Time (seconds)": [
                    arabert_time,
                    bilstm_time
                ]
            })

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

        except Exception as e:

            st.error(f"An error occurred: {e}")


# =====================================
# 10. Overall test-set comparison
# =====================================

st.markdown("---")
st.header("Overall Test Performance")

if COMPARISON_FILE.exists():

    metrics_df = pd.read_csv(COMPARISON_FILE)

    display_columns = [
        "Model",
        "Test Samples",
        "Accuracy",
        "Macro F1"
    ]

    display_df = metrics_df[display_columns].copy()

    display_df["Accuracy"] = (
        display_df["Accuracy"] * 100
    ).map(lambda x: f"{x:.2f}%")

    display_df["Macro F1"] = (
        display_df["Macro F1"] * 100
    ).map(lambda x: f"{x:.2f}%")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Metrics calculated on the shared test dataset."
    )

else:

    st.info("Overall evaluation results are not available.")
