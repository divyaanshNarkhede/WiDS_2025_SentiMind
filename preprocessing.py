import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import os

INPUT_FILE = "Reviews.csv"
OUTPUT_DIR = "outputs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "cleaned_data.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

nltk.download('stopwords')

print("--- Loading Data ---")
df = pd.read_csv('Reviews.csv', nrows=50000) 

print(f"Dataset shape: {df.shape}")
print(df.head(3))

print("\nMissing values:\n", df.isnull().sum())
df.dropna(subset=['Text', 'Score'], inplace=True)

def map_sentiment(score):
    if score >= 4:
        return 'Positive'
    elif score <= 2:
        return 'Negative'
    else:
        return 'Neutral'

df['Sentiment'] = df['Score'].apply(map_sentiment)

print("\nClass Distribution:")
print(df['Sentiment'].value_counts())

stop_words = set(stopwords.words('english'))
stemmer = SnowballStemmer("english")

def clean_text(text):
    # 1. Lowercase
    text = text.lower()
    # 2. Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # 3. Remove punctuation and special characters
    text = re.sub(r'[^\w\s]', '', text)
    # 4. Remove stopwords and stem (optional but recommended for BoW/TF-IDF)
    words = [stemmer.stem(w) for w in text.split() if w not in stop_words]
    return " ".join(words)

print("\n--- Cleaning Text (this may take a moment) ---")
df['Cleaned_Text'] = df['Text'].apply(clean_text)
print("Sample Cleaned Text:", df['Cleaned_Text'].iloc[0])

cleaned_df = df[["Cleaned_Text", "Sentiment"]]

cleaned_df.to_csv(OUTPUT_FILE, index=False)

print("\n Preprocessing completed successfully.")
print(f"Saved cleaned data to: {OUTPUT_FILE}")
