import pickle
from preprocess import preprocess

# Load saved model & vectorizer
with open('models/spam_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

def predict_spam(message):
    cleaned = preprocess(message)
    vectorized = tfidf.transform([cleaned]).toarray()
    result = model.predict(vectorized)
    return "🚨 SPAM" if result[0] == 1 else "✅ HAM (Not Spam)"

# Test it
if __name__ == "__main__":
    msg = input("Enter a message to check: ")
    print("Prediction:", predict_spam(msg))