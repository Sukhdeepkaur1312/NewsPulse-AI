"""
End-to-end inference: raw article text -> predicted category + summary.

Usage:
    python predict.py --text "Full article text here..."
    python predict.py --file path/to/article.txt
"""
import argparse
import joblib
from summarizer import extractive_summary


def load_classifier(model_dir: str):
    vectorizer = joblib.load(f"{model_dir}/tfidf_vectorizer.joblib")
    clf = joblib.load(f"{model_dir}/svm_classifier.joblib")
    return vectorizer, clf


def predict(text: str, model_dir: str = "models", top_k: int = 3, sentence_count: int = 3):
    vectorizer, clf = load_classifier(model_dir)
    vec = vectorizer.transform([text])

    probs = clf.predict_proba(vec)[0]
    top_idx = probs.argsort()[::-1][:top_k]
    top_categories = [(clf.classes_[i], round(float(probs[i]), 3)) for i in top_idx]

    summary = extractive_summary(text, sentence_count=sentence_count)

    return {
        "predicted_category": top_categories[0][0],
        "summary": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", help="Raw article text")
    parser.add_argument("--file", help="Path to a .txt file containing the article")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--top-k", type=int, default=10, help="How many category probabilities to show")
    args = parser.parse_args()

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            article_text = f.read()
    elif args.text:
        article_text = args.text
    else:
        raise SystemExit("Provide either --text or --file")

    result = predict(article_text, model_dir=args.model_dir, top_k=args.top_k)
    print("--- PREDICTION RESULTS ---")
    print("Predicted category:", result["predicted_category"])
    print("Summary:")
    print(" ", result["summary"])