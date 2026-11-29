"""
Usage:
    python data_prep.py --input data/News_Category_Dataset_v3.json --output data/clean.csv
"""
import argparse
import re
import pandas as pd

# Merge similar / overlapping category names.
# Targets are FINAL names (no chained mapping needed, but resolve() handles chains too).
CATEGORY_MERGE_MAP = {
    "THE WORLDPOST": "WORLD NEWS",
    "WORLDPOST": "WORLD NEWS",
    "ARTS & CULTURE": "ENTERTAINMENT",
    "CULTURE & ARTS": "ENTERTAINMENT",
    "ARTS": "ENTERTAINMENT",
    "COMEDY": "ENTERTAINMENT",
    "MEDIA": "ENTERTAINMENT",
    "STYLE": "STYLE & BEAUTY",
    "TASTE": "FOOD & DRINK",
    "PARENTING": "PARENTS",
    "HEALTHY LIVING": "WELLNESS",
    "FIFTY": "WELLNESS",
    "COLLEGE": "EDUCATION",
    "GREEN": "ENVIRONMENT",
    "U.S. NEWS": "POLITICS",
    "MONEY": "BUSINESS",
    "DIVORCE": "RELATIONSHIPS",
    "WEDDINGS": "RELATIONSHIPS",
    "GOOD NEWS": "MISC",
    "WEIRD NEWS": "MISC",
    "WOMEN": "IMPACT",
}

# Remove these categories (too vague / overlapping with everything)
DROP_CATEGORIES = {"MISC", "IMPACT"}


def resolve(cat: str) -> str:
    """Follow the merge map until the category stops changing."""
    seen = set()
    while cat in CATEGORY_MERGE_MAP and cat not in seen:
        seen.add(cat)
        cat = CATEGORY_MERGE_MAP[cat]
    return cat


# Clean article text
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", " ", text)               # Remove URLs
    text = re.sub(r"[^A-Za-z0-9.,!?'\s]", " ", text)   # Remove special characters
    text = re.sub(r"\s+", " ", text).strip()           # Remove extra spaces
    return text


def main(input_path: str, output_path: str, min_samples_per_class: int = 200, max_samples_per_class: int = 12000):
    print(f"Loading {input_path} ...")
    df = pd.read_json(input_path, lines=True)

    # Merge categories, then drop unwanted ones
    df["category"] = df["category"].map(resolve)
    df = df[~df["category"].isin(DROP_CATEGORIES)]

    # headline + short_description -> one article-like text field
    df["text"] = (df["headline"].fillna("") + ". " + df["short_description"].fillna("")).apply(clean_text)
    df = df[df["text"].str.len() > 20]

    # drop very small classes
    counts = df["category"].value_counts()
    keep_classes = counts[counts >= min_samples_per_class].index
    df = df[df["category"].isin(keep_classes)]

    # cap dominant classes (undersampling); class_weight="balanced" in training handles the rest
    capped_frames = []
    for category, group in df.groupby("category"):
        n = min(len(group), max_samples_per_class)
        capped_frames.append(group.sample(n=n, random_state=42))
    df = pd.concat(capped_frames, ignore_index=True)

    out = df[["text", "category"]].dropna().drop_duplicates()
    out.to_csv(output_path, index=False)
    print(f"Saved {len(out)} rows across {out['category'].nunique()} categories to {output_path}")
    print(out["category"].value_counts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to raw Kaggle JSON-lines file")
    parser.add_argument("--output", required=True, help="Path to write cleaned CSV")
    parser.add_argument("--min-samples-per-class", type=int, default=200)
    parser.add_argument("--max-samples-per-class", type=int, default=12000,
                        help="Cap on rows per category, to reduce imbalance from dominant classes like POLITICS")
    args = parser.parse_args()
    main(args.input, args.output, args.min_samples_per_class, args.max_samples_per_class)
