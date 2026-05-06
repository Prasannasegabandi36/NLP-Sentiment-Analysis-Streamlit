import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Download NLTK Resources
# -----------------------------
@st.cache_resource
def download_nltk_data():
    nltk.download("punkt")
    nltk.download("punkt_tab")
    nltk.download("stopwords")
    nltk.download("wordnet")
    nltk.download("omw-1.4")

download_nltk_data()

# -----------------------------
# Load Model Files
# -----------------------------
@st.cache_resource
def load_files():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    encoder = joblib.load("label_encoder.pkl")
    return model, vectorizer, encoder

try:
    model, vectorizer, encoder = load_files()
except Exception as e:
    st.error("Model files are missing. Please add sentiment_model.pkl, tfidf_vectorizer.pkl, and label_encoder.pkl in the same folder as app.py.")
    st.stop()

# -----------------------------
# Text Cleaning Functions
# -----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    text = re.sub(r"\s+", " ", text).strip()
    return text

def process_text(text):
    stop_words = set(stopwords.words("english")) - {"not", "no", "never"}
    lemmatizer = WordNetLemmatizer()

    tokens = text.split()
    processed_words = []

    for word in tokens:
        if word not in stop_words and len(word) > 1:
            processed_words.append(lemmatizer.lemmatize(word))

    return " ".join(processed_words)
def simple_sentiment_correction(text, sentiment):
    text = text.lower()

    negative_words = [
        "worst", "bad", "waste", "poor", "terrible", "horrible",
        "awful", "useless", "broken", "hate", "disappointed",
        "not good", "not satisfied", "refund"
    ]

    positive_words = [
        "good", "great", "excellent", "amazing", "best",
        "love", "useful", "perfect", "happy", "satisfied"
    ]

    for word in negative_words:
        if word in text:
            return "Negative"

    for word in positive_words:
        if word in text:
            return "Positive"

    return sentiment
def predict_sentiment(text):
    cleaned = clean_text(text)
    processed = process_text(cleaned)
    vectorized = vectorizer.transform([processed])

    prediction = model.predict(vectorized)[0]
    sentiment = encoder.inverse_transform([prediction])[0]
    sentiment = simple_sentiment_correction(text, sentiment)

    confidence = None
    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vectorized)[0]
        confidence = np.max(probabilities) * 100

    return sentiment, confidence, probabilities, processed

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #1f2937;
        text-align: center;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 18px;
        color: #6b7280;
        text-align: center;
        margin-bottom: 30px;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc, #eef2ff);
        padding: 20px;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.05);
    }
    .info-box {
        background-color: #f9fafb;
        padding: 18px;
        border-radius: 14px;
        border-left: 5px solid #6366f1;
        margin-bottom: 15px;
    }
    .positive {
        background-color: #dcfce7;
        color: #166534;
        padding: 20px;
        border-radius: 16px;
        font-size: 24px;
        font-weight: 700;
        text-align: center;
    }
    .negative {
        background-color: #fee2e2;
        color: #991b1b;
        padding: 20px;
        border-radius: 16px;
        font-size: 24px;
        font-weight: 700;
        text-align: center;
    }
    .neutral {
        background-color: #e0f2fe;
        color: #075985;
        padding: 20px;
        border-radius: 16px;
        font-size: 24px;
        font-weight: 700;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("💬 Sentiment Dashboard")
st.sidebar.write("NLP + Machine Learning Project")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "🔍 Single Text Prediction",
        "📂 Batch CSV Analysis",
        "📊 Project Explanation",
        "🎤 Interview Preparation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write("### Tools Used")
st.sidebar.write("Python")
st.sidebar.write("Pandas")
st.sidebar.write("NLTK")
st.sidebar.write("TF-IDF")
st.sidebar.write("Scikit-learn")
st.sidebar.write("Streamlit")

# -----------------------------
# Home Page
# -----------------------------
if page == "🏠 Home":
    st.markdown("<div class='main-title'>💬 Sentiment Analysis Using NLP</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-title'>A creative machine learning dashboard to classify text sentiment as Positive, Negative, or Neutral.</div>",
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class='metric-card'>
            <h3>🧹 Text Cleaning</h3>
            <p>Removes punctuation, numbers, links, and unwanted spaces.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class='metric-card'>
            <h3>🧠 NLP Processing</h3>
            <p>Uses tokenization, stopword removal, and lemmatization.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class='metric-card'>
            <h3>🤖 ML Prediction</h3>
            <p>Uses TF-IDF and trained machine learning model for sentiment prediction.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("## 📌 Project Objective")
    st.info(
        """
        The objective of this project is to analyze customer reviews or user text and classify the sentiment into 
        Positive, Negative, or Neutral. This type of project is useful in customer feedback analysis, product review 
        monitoring, social media analysis, and business decision-making.
        """
    )

    st.markdown("## 🔄 Project Workflow")

    workflow_data = pd.DataFrame({
        "Step": [
            "1. Input Text",
            "2. Text Cleaning",
            "3. NLP Preprocessing",
            "4. TF-IDF Vectorization",
            "5. ML Model Prediction",
            "6. Sentiment Output"
        ],
        "Description": [
            "User enters review or feedback text",
            "Remove noise, punctuation, links, and numbers",
            "Tokenization, stopword removal, lemmatization",
            "Convert text into numerical features",
            "Model predicts sentiment category",
            "Positive, Negative, or Neutral result"
        ]
    })

    st.dataframe(workflow_data, use_container_width=True)

    st.markdown("## 💡 Real-Time Use Cases")
    use1, use2 = st.columns(2)

    with use1:
        st.success("✅ Customer review analysis")
        st.success("✅ Product feedback monitoring")
        st.success("✅ Social media opinion mining")

    with use2:
        st.info("✅ Brand reputation tracking")
        st.info("✅ Support ticket prioritization")
        st.info("✅ Business decision support")

# -----------------------------
# Single Prediction Page
# -----------------------------
elif page == "🔍 Single Text Prediction":
    st.markdown("<div class='main-title'>🔍 Live Sentiment Prediction</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Enter any review or sentence and analyze its sentiment.</div>", unsafe_allow_html=True)

    sample_text = st.selectbox(
        "Try sample text",
        [
            "",
            "This product is amazing and very useful.",
            "The quality is poor and I am not satisfied.",
            "The product is okay, not too good and not too bad.",
            "I love the design and performance of this item.",
            "Worst experience, waste of money."
        ]
    )

    user_text = st.text_area(
        "Enter your review/text here:",
        value=sample_text,
        height=160,
        placeholder="Example: This product is really good and useful..."
    )

    if st.button("Analyze Sentiment 🚀"):
        if user_text.strip() == "":
            st.warning("Please enter some text first.")
        else:
            sentiment, confidence, probabilities, processed_text = predict_sentiment(user_text)

            st.markdown("## 🎯 Prediction Result")

            if str(sentiment).lower() == "positive":
                st.markdown(f"<div class='positive'>😊 Positive Sentiment</div>", unsafe_allow_html=True)
            elif str(sentiment).lower() == "negative":
                st.markdown(f"<div class='negative'>😞 Negative Sentiment</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='neutral'>😐 Neutral Sentiment</div>", unsafe_allow_html=True)

            col1, col2 = st.columns(2)

            with col1:
                if confidence is not None:
                    st.metric("Model Confidence", f"{confidence:.2f}%")
                else:
                    st.metric("Model Confidence", "Not available")

                st.markdown("### 🧹 Processed Text")
                st.code(processed_text)

            with col2:
                if probabilities is not None:
                    class_names = encoder.inverse_transform(np.arange(len(probabilities)))
                    prob_df = pd.DataFrame({
                        "Sentiment": class_names,
                        "Probability": probabilities
                    })

                    fig = px.bar(
                        prob_df,
                        x="Sentiment",
                        y="Probability",
                        title="Prediction Probability by Sentiment",
                        text=prob_df["Probability"].round(2)
                    )
                    fig.update_layout(yaxis_tickformat=".0%")
                    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Batch CSV Page
# -----------------------------
elif page == "📂 Batch CSV Analysis":
    st.markdown("<div class='main-title'>📂 Batch Sentiment Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Upload a CSV file and analyze sentiment for multiple reviews.</div>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        st.markdown("### Preview of Uploaded Data")
        st.dataframe(df.head(), use_container_width=True)

        text_column = st.selectbox("Select the text/review column", df.columns)

        if st.button("Analyze CSV Sentiments 📊"):
            results = []

            for text in df[text_column]:
                sentiment, confidence, probabilities, processed_text = predict_sentiment(str(text))
                results.append({
                    "Original_Text": text,
                    "Processed_Text": processed_text,
                    "Predicted_Sentiment": sentiment,
                    "Confidence": round(confidence, 2) if confidence is not None else None
                })

            result_df = pd.DataFrame(results)

            st.markdown("## ✅ Sentiment Results")
            st.dataframe(result_df, use_container_width=True)

            sentiment_counts = result_df["Predicted_Sentiment"].value_counts().reset_index()
            sentiment_counts.columns = ["Sentiment", "Count"]

            col1, col2 = st.columns(2)

            with col1:
                fig_bar = px.bar(
                    sentiment_counts,
                    x="Sentiment",
                    y="Count",
                    title="Sentiment Distribution",
                    text="Count"
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with col2:
                fig_pie = px.pie(
                    sentiment_counts,
                    names="Sentiment",
                    values="Count",
                    title="Sentiment Share"
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            csv = result_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Result CSV",
                data=csv,
                file_name="sentiment_predictions.csv",
                mime="text/csv"
            )

# -----------------------------
# Project Explanation Page
# -----------------------------
elif page == "📊 Project Explanation":
    st.markdown("<div class='main-title'>📊 Detailed Project Explanation</div>", unsafe_allow_html=True)

    st.markdown("## 1. Problem Statement")
    st.markdown(
        """
        Businesses receive a large number of customer reviews, feedback messages, and social media comments.
        Manually reading all of them is time-consuming. This project solves that problem by automatically 
        classifying text into Positive, Negative, or Neutral sentiment.
        """
    )

    st.markdown("## 2. Data Preprocessing")
    st.markdown(
        """
        Text data is usually unstructured. Before giving it to a machine learning model, we clean and preprocess it.
        """
    )

    st.markdown(
        """
        <div class='info-box'>
        <b>Cleaning steps used:</b><br>
        • Convert text to lowercase<br>
        • Remove URLs<br>
        • Remove numbers<br>
        • Remove punctuation<br>
        • Remove extra spaces<br>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("## 3. NLP Processing")
    st.markdown(
        """
        NLP preprocessing helps the machine understand the text better.
        """
    )

    st.markdown(
        """
        <div class='info-box'>
        <b>NLP steps used:</b><br>
        • Tokenization: Breaking sentences into words<br>
        • Stopword removal: Removing common words<br>
        • Lemmatization: Converting words to base form<br>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("## 4. Feature Extraction using TF-IDF")
    st.markdown(
        """
        Machine learning models cannot directly understand text. So we convert text into numerical format.
        TF-IDF gives importance to meaningful words and reduces the importance of very common words.
        """
    )

    st.markdown("## 5. Model Prediction")
    st.markdown(
        """
        After converting text into numerical features, the trained machine learning model predicts the sentiment.
        The output is then converted back into readable labels using the label encoder.
        """
    )

    st.markdown("## 6. Why This Project Is Useful")
    st.success(
        """
        This project is useful for companies to understand customer satisfaction, detect negative feedback early,
        improve product quality, and make data-driven decisions.
        """
    )

# -----------------------------
# Interview Preparation Page
# -----------------------------
elif page == "🎤 Interview Preparation":
    st.markdown("<div class='main-title'>🎤 Interview Preparation Notes</div>", unsafe_allow_html=True)

    st.markdown("## ✅ How to Explain This Project")
    st.info(
        """
        I developed a Sentiment Analysis project using Natural Language Processing and Machine Learning.
        The goal of this project is to classify customer reviews or text feedback into Positive, Negative, or Neutral sentiment.
        I cleaned the text data, applied NLP preprocessing such as tokenization and lemmatization, converted the text into numerical features using TF-IDF, and used a trained machine learning model to predict sentiment.
        I also created a Streamlit dashboard where users can enter text manually or upload a CSV file for batch sentiment analysis.
        """
    )

    st.markdown("## Common Interview Questions")

    with st.expander("1. What is Sentiment Analysis?"):
        st.write(
            """
            Sentiment Analysis is an NLP technique used to identify whether a text expresses a positive, negative, or neutral opinion.
            """
        )

    with st.expander("2. What is NLP?"):
        st.write(
            """
            NLP stands for Natural Language Processing. It helps computers understand and process human language like reviews, comments, and messages.
            """
        )

    with st.expander("3. Why did you use TF-IDF?"):
        st.write(
            """
            TF-IDF converts text into numerical features and gives more importance to meaningful words.
            This helps the machine learning model understand which words are important for prediction.
            """
        )

    with st.expander("4. What is text preprocessing?"):
        st.write(
            """
            Text preprocessing means cleaning raw text before giving it to the model.
            It includes removing punctuation, numbers, links, stopwords, and converting words to their base form.
            """
        )

    with st.expander("5. What is the real-time use of this project?"):
        st.write(
            """
            This project can be used for customer feedback analysis, product review analysis, social media monitoring,
            support ticket analysis, and brand reputation tracking.
            """
        )
