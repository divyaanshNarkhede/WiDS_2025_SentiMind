import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

INPUT_FILE = "outputs/cleaned_data.csv"
OUTPUT_DIR = "outputs"

X_TRAIN_FILE = os.path.join(OUTPUT_DIR, "X_train_tfidf.npy")
X_TEST_FILE = os.path.join(OUTPUT_DIR, "X_test_tfidf.npy")
Y_TRAIN_FILE = os.path.join(OUTPUT_DIR, "y_train.npy")
Y_TEST_FILE = os.path.join(OUTPUT_DIR, "y_test.npy")
VECTORIZER_FILE = os.path.join(OUTPUT_DIR, "tfidf_vectorizer.pkl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("--- Loading Cleaned Data ---")
df = pd.read_csv(INPUT_FILE)

print(f"Dataset shape: {df.shape}")

print("\n--- Feature Extraction (TF-IDF) ---")

X = df["Cleaned_Text"]
y = df["Sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"Shape of TF-IDF Train matrix: {X_train_tfidf.shape}")

np.save(X_TRAIN_FILE, X_train_tfidf.toarray())
np.save(X_TEST_FILE, X_test_tfidf.toarray())
np.save(Y_TRAIN_FILE, y_train.values)
np.save(Y_TEST_FILE, y_test.values)

with open(VECTORIZER_FILE, "wb") as f:
    pickle.dump(tfidf, f)

print("\n Feature extraction completed.")
print(f"Saved X_train to: {X_TRAIN_FILE}")
print(f"Saved X_test to: {X_TEST_FILE}")
print(f"Saved y_train to: {Y_TRAIN_FILE}")
print(f"Saved y_test to: {Y_TEST_FILE}")
print(f"Saved TF-IDF vectorizer to: {VECTORIZER_FILE}")
