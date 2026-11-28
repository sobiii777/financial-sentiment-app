"""
Financial News Sentiment Predictor - Streamlit Web App
-------------------------------------------------------
AIC354 Machine Learning Fundamentals - Assignment 4 (Semester Project)
Developer: Soban Farooq (FA24-BED-067)

Loads the TF-IDF vectorizer and the best model saved by the notebook
(Financial_News_Sentiment_Analysis.ipynb) and predicts whether a financial
news sentence is Positive, Negative or Neutral for an investor.

The clean_text() function below is EXACTLY the same as in Step 3 of the
notebook, so the app prepares user input the same way the training data was.
"""

import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

st.set_page_config(page_title="Financial News Sentiment Predictor", page_icon="📈", layout="centered")

APP_DIR = Path(__file__).parent

# ---------------------------------------------------------------------------
# Same text cleaning as the notebook (Step 3)
# ---------------------------------------------------------------------------
finance_keep_words = {
    'up', 'down', 'not', 'no', 'nor', 'never', 'cannot', 'without', 'against',
    'less', 'least', 'more', 'most', 'few', 'over', 'under', 'above', 'below',
    'off', 'only', 'still', 'further', 'back', 'top', 'bottom',
}
stop_words = set(ENGLISH_STOP_WORDS) - finance_keep_words


def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)          # remove symbols and numbers
    text = text.lower()                               # lowercase
    return ' '.join(w for w in text.split() if w not in stop_words)   # remove stopwords


# ---------------------------------------------------------------------------
# Load the trained files (same files the notebook produced)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_files():
    vectorizer = joblib.load(APP_DIR / "tfidf_vectorizer.pkl")
    model = joblib.load(APP_DIR / "best_model.pkl")
    return vectorizer, model


vectorizer, model = load_files()

LABEL_STYLE = {
    "positive": ("📈 POSITIVE", "Good news for investors: likely to push the stock price up.", st.success),
    "negative": ("📉 NEGATIVE", "Bad news for investors: likely to push the stock price down.", st.error),
    "neutral":  ("➖ NEUTRAL",  "Information only: no clear effect on the stock price.", st.info),
}

EXAMPLES = [
    "Operating profit rose to EUR 13.1 mn from EUR 8.7 mn in the corresponding period in 2007.",
    "The company reported a net loss and announced layoffs of 300 employees.",
    "The annual general meeting will be held in Helsinki on 15 March.",
    "Sales decreased by 12 % due to weak demand in Europe.",
]

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("📈 Financial News Sentiment Predictor")
st.markdown(
    """
    Type a sentence from **financial or economic news**. The model tells you whether
    the news is **Positive**, **Negative** or **Neutral** from an investor's point of view.

    *Model: TF-IDF (words + word pairs) + Logistic Regression (class_weight='balanced'),
    trained on the full Financial PhraseBank dataset (4,846 sentences).*
    """
)

st.divider()

example = st.selectbox("Try an example (or write your own below):", ["(write my own)"] + EXAMPLES)
default_text = "" if example == "(write my own)" else example
user_sentence = st.text_area("News sentence", value=default_text, height=110,
                             placeholder="e.g. Net sales increased by 15 % to EUR 120 million.")

if st.button("Predict Sentiment", type="primary", use_container_width=True):
    if not user_sentence.strip():
        st.warning("Please write a sentence first.")
    else:
        cleaned = clean_text(user_sentence)
        features = vectorizer.transform([cleaned])

        if features.nnz == 0:
            st.warning("None of the words in this sentence were seen during training, "
                       "so the model cannot judge it. Try a sentence about sales, profit, "
                       "contracts, layoffs, shares, etc.")
        else:
            prediction = model.predict(features)[0]
            title, meaning, box = LABEL_STYLE[prediction]
            st.divider()
            box(f"### {title}\n{meaning}")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(features)[0]
                prob_df = pd.DataFrame({"Sentiment": [c.capitalize() for c in model.classes_],
                                        "Probability": probs})
                st.markdown("**How sure is the model?**")
                st.bar_chart(prob_df, x="Sentiment", y="Probability", horizontal=True)

            with st.expander("See what the model received (cleaned text)"):
                st.write("**Cleaned text:**", cleaned if cleaned else "(empty)")
                st.write("**Number of non-zero TF-IDF features:**", features.nnz)

st.divider()
st.caption(
    "AIC354 Machine Learning Fundamentals – Assignment 4 · Developed by Soban Farooq (FA24-BED-067), "
    "COMSATS University Islamabad, Lahore Campus. Data: Financial PhraseBank v1.0 (Malo et al., 2014), "
    "CC BY-NC-SA 3.0, used for education only. Predictions can be wrong; this is not investment advice."
)
