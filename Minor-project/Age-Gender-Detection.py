import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    "review": [
        "I love this movie",
        "This movie is amazing",
        "Very good acting",
        "Excellent story",
        "Fantastic film",
        "I hate this movie",
        "Worst movie ever",
        "Bad acting",
        "Terrible story",
        "Not worth watching"
    ],
    "sentiment": [
        "positive",
        "positive",
        "positive",
        "positive",
        "positive",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and Labels
X = df["review"]
y = df["sentiment"]

# Convert text to numbers
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

# User input
review = input("\nEnter a movie review: ")

# Convert input text
review_vector = vectorizer.transform([review])

# Predict sentiment
prediction = model.predict(review_vector)

print("Predicted Sentiment:", prediction[0])
