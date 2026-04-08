import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Download tokenizer (run once)
nltk.download('punkt')

# ================= LOAD DATA ================= #
df = pd.read_csv('BDA PBL/emotions.csv')

# ================= LOAD STOPWORDS ================= #
with open('BDA PBL/hindi_stopwords.txt', 'r', encoding='utf-8') as file:
    hindi_stop_words = [word.strip() for word in file.readlines()]

# ================= PREPROCESS FUNCTION ================= #
import re

def preprocess_text(text):
    text = str(text)
    
    # Keep Hindi + English words
    text = re.sub(r'[^\w\s\u0900-\u097F]', '', text)
    
    words = word_tokenize(text)
    
    # Remove stopwords only
    words = [word for word in words if word not in hindi_stop_words]
    
    return ' '.join(words)

# Apply preprocessing
df['processed_text'] = df['sentence'].apply(preprocess_text)

# ================= TRAIN TEST SPLIT ================= #
X_train, X_test, y_train, y_test = train_test_split(
    df['processed_text'], df['Label'], test_size=0.2, random_state=42
)

# ================= TF-IDF ================= #
tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# ================= MODEL ================= #
model = LogisticRegression(max_iter=200)
model.fit(X_train_tfidf, y_train)

# ================= PREDICTION ================= #
y_pred = model.predict(X_test_tfidf)

# ================= EVALUATION ================= #
accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {accuracy:.2f}")

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

print("\n📊 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ================= CONFUSION MATRIX PLOT ================= #
labels = df['Label'].unique()
cm = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# ================= TRAIN DATA DISTRIBUTION ================= #
plt.figure(figsize=(8,5))
sns.countplot(x=y_train)
plt.title("Training Data Distribution")
plt.show()

# ================= TEST DATA DISTRIBUTION ================= #
plt.figure(figsize=(8,5))
sns.countplot(x=y_test)
plt.title("Test Data Distribution")
plt.show()

# ================= PIE CHART ================= #
emotion_counts = y_test.value_counts()

plt.figure(figsize=(6,6))
plt.pie(emotion_counts, labels=emotion_counts.index, autopct='%1.1f%%')
plt.title("Emotion Distribution (Test Set)")
plt.show()

# ================= PREDICTION VS ACTUAL ================= #
results_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})

plt.figure(figsize=(10,6))
sns.countplot(x='Actual', hue='Predicted', data=results_df)
plt.title("Predicted vs Actual")
plt.show()

# ================= USER INPUT SYSTEM ================= #
print("\n🎯 Emotion Prediction System Ready!")

emotion_emojis = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😡",
    "neutral": "😐"
}

while True:
    user_input = input("\nEnter a sentence (or type 'exit' to quit): ")

    if user_input.lower() == 'exit':
        print("Exiting program...")
        break

    processed_input = preprocess_text(user_input)

    if len(processed_input.strip()) == 0:
        print("⚠️ Invalid input after preprocessing")
        continue

    input_vector = tfidf_vectorizer.transform([processed_input])
    prediction = model.predict(input_vector)[0]

    print(f"👉 Predicted Emotion: {prediction} {emotion_emojis.get(prediction, '')}")