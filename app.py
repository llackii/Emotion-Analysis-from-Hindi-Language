import streamlit as st
import pandas as pd
import nltk
import re
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download tokenizer (run once)
nltk.download('punkt')

# ================= LOAD DATA ================= #
df = pd.read_csv('emotions.csv')

# ================= LOAD STOPWORDS ================= #
with open('hindi_stopwords.txt', 'r', encoding='utf-8') as file:
    hindi_stop_words = [word.strip() for word in file.readlines()]

# ================= PREPROCESS FUNCTION ================= #
def preprocess_text(text):
    text = str(text)
    text = re.sub(r'[^\w\s\u0900-\u097F]', '', text)
    words = word_tokenize(text)
    words = [word for word in words if word not in hindi_stop_words]
    return ' '.join(words)

# ================= TRAIN MODEL ================= #
df['processed_text'] = df['sentence'].apply(preprocess_text)

tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X = tfidf_vectorizer.fit_transform(df['processed_text'])
y = df['Label']

model = LogisticRegression(max_iter=200)
model.fit(X, y)

# ================= STREAMLIT UI ================= #
st.title("🎯 Emotion Detection from Text (NLP Project)")

st.write("Enter a sentence in Hindi or English to detect emotion")

user_input = st.text_input("Type your sentence here:")

emotion_emojis = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😡",
    "neutral": "😐"
}

if st.button("Predict Emotion"):
    if user_input.strip() == "":
        st.warning("Please enter a sentence")
    else:
        processed = preprocess_text(user_input)

        if len(processed.strip()) == 0:
            st.error("Could not understand input. Try a meaningful sentence.")
        else:
            vector = tfidf_vectorizer.transform([processed])
            prediction = model.predict(vector)[0]

            st.success(f"Predicted Emotion: {prediction} {emotion_emojis.get(prediction, '')}")

# ================= EXTRA INFO ================= #
st.markdown("---")
st.write("⚠️ Note: Short or unclear sentences may give inaccurate results.")