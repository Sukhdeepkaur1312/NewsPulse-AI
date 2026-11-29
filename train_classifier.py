import argparse
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix


def main(data_path: str, out_dir: str):
    # 1. Setup
    os.makedirs(out_dir, exist_ok=True)

    # 2. Load data
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "category"])
    df["text"] = df["text"].astype(str)
    print(f"Training on {len(df)} rows across {df['category'].nunique()} categories.")

    # 3. Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.15, random_state=42, stratify=df["category"]
    )

    # 4. Vectorization: word n-grams + character n-grams
    #    (no stop-word removal: words like "how", "why", "best" carry category signal in headlines)
    print("Vectorizing text with TF-IDF (word + char n-grams)...")
    vectorizer = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300000),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=300000),
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 5. Train: LinearSVC wrapped in CalibratedClassifierCV so predict_proba() works
    #    (predict.py and server.py both use predict_proba)
    print("Training calibrated LinearSVC classifier (this may take a few minutes)...")
    clf = CalibratedClassifierCV(
        LinearSVC(C=0.5, class_weight="balanced"),
        cv=3,
    )
    clf.fit(X_train_vec, y_train)

    # 6. Evaluation
    print("Evaluating model...")
    preds = clf.predict(X_test_vec)
    print("\nClassification Report:")
    print(classification_report(y_test, preds))
    print(f"Accuracy : {accuracy_score(y_test, preds):.4f}")
    print(f"Macro F1 : {f1_score(y_test, preds, average='macro'):.4f}")

    # Confusion matrix -> CSV (open in Excel to see which classes get confused)
    labels = sorted(df["category"].unique())
    cm = confusion_matrix(y_test, preds, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_path = os.path.join(out_dir, "confusion_matrix.csv")
    cm_df.to_csv(cm_path)
    print(f"Saved confusion matrix to {cm_path}")

    # Top confused pairs (true -> predicted)
    pairs = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], true_label, pred_label))
    pairs.sort(reverse=True)
    print("\nTop 10 confusions (count: true -> predicted):")
    for count, t, p in pairs[:10]:
        print(f"  {count:4d}: {t} -> {p}")

    # 7. Save artifacts (same filenames, so predict.py / server.py work unchanged)
    joblib.dump(vectorizer, os.path.join(out_dir, "tfidf_vectorizer.joblib"))
    joblib.dump(clf, os.path.join(out_dir, "svm_classifier.joblib"))
    print(f"Saved model artifacts to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train News Category Classifier")
    parser.add_argument("--data", required=True, help="Path to cleaned CSV from data_prep.py")
    parser.add_argument("--out", required=True, help="Directory to save model artifacts")
    args = parser.parse_args()
    main(args.data, args.out)
