"""
Flask backend for the News Desk HTML interface.

Serves the HTML page and a JSON prediction API.

Run with:
    python server.py
Then open http://127.0.0.1:5000 in your browser.

Falls back to a pretrained zero-shot classifier if no trained model is found
in models/ yet (same behavior as app.py, the Streamlit version).
"""
import os
import traceback
import joblib
from flask import Flask, render_template, request, jsonify
import webbrowser
from threading import Timer

from summarizer import extractive_summary

app = Flask(__name__)

MODEL_DIR = "models"
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "svm_classifier.joblib")

ZERO_SHOT_LABELS = [
    "POLITICS", "BUSINESS", "SPORTS", "TECH", "ENTERTAINMENT",
    "WORLD NEWS", "SCIENCE", "HEALTH", "CRIME", "EDUCATION",
]

_vectorizer = None
_classifier = None
_zero_shot_pipeline = None


def has_trained_models() -> bool:
    return os.path.exists(VECTORIZER_PATH) and os.path.exists(CLASSIFIER_PATH)


def get_trained_model():
    global _vectorizer, _classifier
    if _vectorizer is None:
        _vectorizer = joblib.load(VECTORIZER_PATH)
        _classifier = joblib.load(CLASSIFIER_PATH)
    return _vectorizer, _classifier


def get_zero_shot_pipeline():
    global _zero_shot_pipeline
    if _zero_shot_pipeline is None:
        from transformers import pipeline
        _zero_shot_pipeline = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    return _zero_shot_pipeline


@app.route("/")
def index():
    return render_template("index.html", trained=has_trained_models())


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}
        text = (data.get("text") or "").strip()

        try:
            sentence_count = max(1, min(6, int(data.get("sentence_count", 3))))
        except (TypeError, ValueError):
            sentence_count = 3

        try:
            top_k = max(1, min(8, int(data.get("top_k", 5))))
        except (TypeError, ValueError):
            top_k = 5

        if not text:
            return jsonify({"error": "No article text provided."}), 400

        if has_trained_models():
            vectorizer, clf = get_trained_model()
            vec = vectorizer.transform([text])
            probs = clf.predict_proba(vec)[0]
            top_idx = probs.argsort()[::-1][:top_k]
            categories = [{"label": str(clf.classes_[i]), "score": round(float(probs[i]), 4)} for i in top_idx]
            mode = "trained"
        else:
            classifier = get_zero_shot_pipeline()
            result = classifier(text, candidate_labels=ZERO_SHOT_LABELS)
            categories = [
                {"label": str(label), "score": round(float(score), 4)}
                for label, score in zip(result["labels"][:top_k], result["scores"][:top_k])
            ]
            mode = "zero_shot"

        summary = extractive_summary(text, sentence_count=sentence_count)

        return jsonify({
            "mode": mode,
            "predicted_category": categories[0]["label"],
            "categories": categories,
            "summary": summary,
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Server prediction error: {e}"}), 500


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    Timer(1, lambda: webbrowser.open(url)).start()
    app.run(debug=False, port=5000)