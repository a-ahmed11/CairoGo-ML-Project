import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


# 1. Load the labelled reviews
DATA_FILE = Path(__file__).with_name("reviews_labelled.csv")
OUTPUT_FILE = Path(__file__).with_name("results.json")
df = pd.read_csv(DATA_FILE)

# 2. Separate the review text (X) from its rating (y)
X = df["text"].fillna("")
y = df["rating_label"]

# 3. Split the data into training and testing parts
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# 4. Convert the reviews into TF-IDF features
vectorizer = TfidfVectorizer(stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Train the Naive Bayes model
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)

# 6. Train the Linear SVM model
svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_tfidf, y_train)

# 7. Predict the ratings of the test reviews
nb_predictions = nb_model.predict(X_test_tfidf)
svm_predictions = svm_model.predict(X_test_tfidf)

# 8. Collect the test reviews and both predictions
results = df.loc[X_test.index, ["review_id", "text"]].copy()
results["nb_pred"] = nb_predictions
results["svm_pred"] = svm_predictions

# 9. Keep only reviews where the two models disagree
# Choose reviews that are long enough to explain but still easy to read.
disagreements = results[
    results["nb_pred"] != results["svm_pred"]
].copy()
disagreements["word_count"] = disagreements["text"].str.split().str.len()
disagreements = disagreements[
    disagreements["word_count"].between(15, 60)
]

# 10. Use simple positive and negative word lists to explain each review
positive_words = {
    "amazing", "best", "delicious", "excellent", "fresh", "friendly",
    "good", "great", "love", "perfect", "tasty", "wonderful", "yummy",
}
negative_words = {
    "awful", "bad", "disappointed", "disgusting", "hate", "horrible",
    "poor", "terrible", "worst",
}

selected_reviews = []
for review in disagreements.itertuples():
    words = [word.strip(".,!?;:()\"'").lower() for word in review.text.split()]
    positive_found = list(dict.fromkeys(word for word in words if word in positive_words))
    negative_found = list(dict.fromkeys(word for word in words if word in negative_words))

    if positive_found and negative_found:
        explanation = (
            f"This review contains positive words like {', '.join(positive_found[:2])} "
            f"and negative words like {', '.join(negative_found[:2])}; "
            "the two models interpret these mixed signals differently."
        )
    elif positive_found:
        explanation = (
            f"This review uses positive words like {', '.join(positive_found[:3])}; "
            f"the models give these words different importance, so their predictions differ."
        )
    elif negative_found:
        explanation = (
            f"This review uses negative words like {', '.join(negative_found[:3])}; "
            f"the models give these words different importance, so their predictions differ."
        )
    else:
        explanation = (
            "The review contains several text features that the models weigh differently, "
            "which leads them to predict two different rating labels."
        )

    selected_reviews.append(
        {
            "review_id": str(review.review_id),
            "nb_pred": str(review.nb_pred),
            "svm_pred": str(review.svm_pred),
            "why": explanation,
        }
    )

    if len(selected_reviews) == 5:
        break

# 11. Make sure that at least five disagreements were found
if len(selected_reviews) < 5:
    raise ValueError(
        f"Only {len(selected_reviews)} readable disagreements were found; at least 5 are required."
    )

# 12. Save the required Task 7 output as JSON
output_data = {"review_disagreements": selected_reviews}
with open(OUTPUT_FILE, "w", encoding="utf-8") as output_file:
    json.dump(output_data, output_file, indent=2, ensure_ascii=False)

# 13. Display the selected reviews and confirm the output file
print("Five selected disagreements:")
for review in selected_reviews:
    print(
        f"Review ID: {review['review_id']} | "
        f"NB: {review['nb_pred']} | SVM: {review['svm_pred']}"
    )
    print(f"Why: {review['why']}\n")

print(f"Results saved to: {OUTPUT_FILE.name}")
