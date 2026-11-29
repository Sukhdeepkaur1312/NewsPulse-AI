"""
Summarization for a news article.

Public function used by server.py and predict.py (unchanged):
    extractive_summary(text, sentence_count=3)

How it works now:
1. If USE_ABSTRACTIVE is True, a BART model writes a NEW summary in its own words
   (it does not copy lines from the input).
2. If the model is not installed / cannot load, it falls back to TextRank, which picks the
   most important sentences, and which now always returns FEWER sentences than the input.

Install for abstractive mode:
    pip install transformers torch sentencepiece
The first run downloads the model (~1.6 GB for bart-large-cnn) and the first request is slow.
"""
import re

# ---------------- Settings ----------------
USE_ABSTRACTIVE = False
# Faster / smaller alternative: "sshleifer/distilbart-cnn-12-6"
ABSTRACTIVE_MODEL = "facebook/bart-large-cnn"
TOKENS_PER_SENTENCE = 40        # slider "sentences" -> approximate summary length
CHUNK_WORDS = 600               # long articles are summarized in chunks of about this size
MIN_WORDS_FOR_ABSTRACTIVE = 25  # below this a summary is pointless


def _split_sentences(text: str):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def _fallback_summary(text: str, sentence_count: int = 3) -> str:
    sentences = _split_sentences(text.strip())
    if not sentences:
        return text.strip()
    limit = max(1, min(sentence_count, max(1, len(sentences) // 2 if len(sentences) > 1 else 1)))
    return " ".join(sentences[:limit])


# ---------------- Extractive (TextRank) ----------------
def textrank_summary(text: str, sentence_count: int = 3) -> str:
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.text_rank import TextRankSummarizer

    sentences = _split_sentences(text)
    n = len(sentences)
    if n <= 1:
        return text.strip()

    # Never return the whole input: keep at most about half of the sentences.
    target = max(1, min(sentence_count, n // 2))

    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = TextRankSummarizer()
    picked = summarizer(parser.document, target)
    return " ".join(str(s) for s in picked)


# ---------------- Abstractive (BART) ----------------
_tokenizer = None
_model = None
_device = None


def _load_model():
    global _tokenizer, _model, _device
    if _model is None:
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _tokenizer = AutoTokenizer.from_pretrained(ABSTRACTIVE_MODEL)
        _model = AutoModelForSeq2SeqLM.from_pretrained(ABSTRACTIVE_MODEL).to(_device)
        _model.eval()
    return _tokenizer, _model, _device


def _generate(piece: str, target_tokens: int) -> str:
    import torch

    tokenizer, model, device = _load_model()
    inputs = tokenizer(piece, return_tensors="pt", truncation=True, max_length=1024).to(device)
    input_tokens = inputs["input_ids"].shape[1]

    # The summary must be clearly shorter than the input.
    max_len = max(20, min(target_tokens + 10, int(input_tokens * 0.6)))
    min_len = max(10, min(int(max_len * 0.5), max_len - 5))

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=max_len,
            min_length=min_len,
            num_beams=4,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


def _chunks(text: str, max_words: int):
    sentences = _split_sentences(text)
    chunk, count, result = [], 0, []
    for s in sentences:
        w = len(s.split())
        if chunk and count + w > max_words:
            result.append(" ".join(chunk))
            chunk, count = [], 0
        chunk.append(s)
        count += w
    if chunk:
        result.append(" ".join(chunk))
    return result


def abstractive_summary(text: str, sentence_count: int = 3) -> str:
    words = len(text.split())
    if words < MIN_WORDS_FOR_ABSTRACTIVE:
        return textrank_summary(text, sentence_count)

    target = TOKENS_PER_SENTENCE * sentence_count
    pieces = _chunks(text, CHUNK_WORDS)

    if len(pieces) == 1:
        return _generate(pieces[0], target)

    # Long article: summarize each chunk, then summarize the combined result.
    partial = [_generate(p, 90) for p in pieces]
    combined = " ".join(partial)
    return _generate(combined, target)


# ---------------- Function used by server.py / predict.py ----------------
def extractive_summary(text: str, sentence_count: int = 3) -> str:
    """Kept under this name so server.py and predict.py need no changes."""
    if USE_ABSTRACTIVE:
        try:
            return abstractive_summary(text, sentence_count)
        except Exception as e:  # missing library, no internet for first download, etc.
            print(f"[summarizer] Abstractive model unavailable ({e}). Falling back to TextRank.")

    try:
        return textrank_summary(text, sentence_count)
    except Exception as e:
        print(f"[summarizer] TextRank unavailable ({e}). Using sentence fallback.")
        return _fallback_summary(text, sentence_count)


if __name__ == "__main__":
    sample = (
        "The city council voted on Tuesday to approve a new public transit line connecting "
        "the downtown area to the airport. Officials say the project, funded by a mix of "
        "federal grants and local bonds, will begin construction next spring and is expected "
        "to reduce commute times by up to 40 percent. Critics have raised concerns about the "
        "cost overruns seen in similar projects in other cities, while supporters argue the "
        "long-term economic benefits will outweigh the upfront investment."
    )
    print("TextRank   :", textrank_summary(sample, 2))
    print("Abstractive:", extractive_summary(sample, 2))
