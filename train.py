import pandas as pd
import pickle
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from preprocess import preprocess

# Load data
df = pd.read_csv('data/spam.csv', encoding='latin-1')
df = df.iloc[:, :2]
df.columns = ['label', 'message']

print("✅ Data loaded:", df.shape)
print(df['label'].value_counts())

# Preprocess
df['cleaned'] = df['message'].apply(preprocess)

# Features & Labels
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['cleaned']).toarray()
y = (df['label'] == 'spam').astype(int)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train
model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# ✅ Create models/ folder automatically if missing
os.makedirs('models', exist_ok=True)

# Save model & vectorizer
with open('models/spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('models/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

# Save test data
np.save('models/X_test.npy', X_test)
np.save('models/y_test.npy', y_test)

print("✅ Model trained and saved successfully!")