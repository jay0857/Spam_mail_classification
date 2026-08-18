import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# 1. Sample Dataset Creation
data = {
    'text': [
        'Free money now! Click here to win cash prize',
        'Hey, are we still meeting for lunch today?',
        'URGENT: Your account has been compromised. Verify now',
        'Don\'t forget to send the project report by evening.',
        'Congratulations! You have won a free iPhone. Claim now!',
        'Can you please review the attached document?'
    ],
    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham']
}

df = pd.DataFrame(data)

# 2. Text Vectorization using TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['text'])
y = df['label']

# 3. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# 4. Model Training (Naive Bayes)
model = MultinomialNB()
model.fit(X_train, y_test)

# 5. Model Evaluation
y_pred = model.predict(X_test)
print("--- Spam Classifier Model Performance ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 6. Test with a New Custom Message
new_message = ["Win a free trip to Hawaii now! Reply YES"]
new_msg_vector = vectorizer.transform(new_message)
prediction = model.predict(new_msg_vector)
print(f"\nTest Message: '{new_message[0]}'")
print(f"Prediction: {prediction[0].upper()}")