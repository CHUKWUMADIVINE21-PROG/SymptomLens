from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Symptom2Disease.csv"


def preprocess_text(text: str) -> str:
    words = word_tokenize(text.lower(), preserve_line=True)
    words = [word for word in words if word.isalpha() and word not in STOP_WORDS]
    return " ".join(words)


data = pd.read_csv(DATA_PATH)
required_columns = {"label", "text"}
if not required_columns.issubset(data.columns):
    raise ValueError(f"{DATA_PATH.name} must contain 'label' and 'text' columns.")

STOP_WORDS = set(stopwords.words("english"))
training_text = data["text"].astype(str).apply(preprocess_text)
tfidf_vectorizer = TfidfVectorizer(max_features=1500)
tfidf_features = tfidf_vectorizer.fit_transform(training_text).toarray()

knn_classifier = KNeighborsClassifier(n_neighbors=5)
knn_classifier.fit(tfidf_features, data["label"])

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    error = None
    symptoms = ""

    if request.method == "POST":
        symptoms = request.form.get("symptoms", "").strip()
        if not symptoms:
            error = "Enter a description of your symptoms."
        else:
            cleaned_symptoms = preprocess_text(symptoms)
            if not cleaned_symptoms:
                error = "Enter symptoms using words, not only numbers or common words."
            else:
                features = tfidf_vectorizer.transform([cleaned_symptoms]).toarray()
                prediction = str(knn_classifier.predict(features)[0])

    return render_template(
        "predict.html",
        prediction=prediction,
        error=error,
        symptoms=symptoms,
    )


if __name__ == "__main__":
    app.run(debug=False)