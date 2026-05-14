"""
sentiment.py — Sentiment & tone analysis using HuggingFace RoBERTa.

Uses cardiffnlp/twitter-roberta-base-sentiment-latest for:
  - Overall meeting sentiment (positive/neutral/negative + confidence)
  - Time-series sentiment analysis by splitting transcript into chunks
"""


def analyze_sentiment(text: str) -> dict:
    """
    Analyze the overall sentiment of a text.

    Args:
        text: Raw meeting transcript or any text.

    Returns:
        Dictionary with 'label', 'score', and 'all_scores'.
    """
    try:
        from transformers import pipeline

        classifier = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            device=-1,
            top_k=None  # return all label scores
        )

        # RoBERTa has a 512 token limit; truncate for overall analysis
        truncated = text[:1500]
        results = classifier(truncated)

        if results and isinstance(results[0], list):
            scores = results[0]
        else:
            scores = results

        # Find top label
        top = max(scores, key=lambda x: x["score"])

        return {
            "label": top["label"],
            "score": round(top["score"], 4),
            "all_scores": {s["label"]: round(s["score"], 4) for s in scores}
        }
    except Exception as e:
        return {"label": "error", "score": 0.0, "all_scores": {}, "error": str(e)}


def analyze_sentiment_over_time(text: str, chunk_size: int = 3) -> list:
    """
    Analyze sentiment across chunks of the transcript for time-series plotting.

    Splits the transcript into groups of `chunk_size` sentences and
    analyzes each chunk independently.

    Args:
        text: Raw meeting transcript.
        chunk_size: Number of sentences per chunk.

    Returns:
        List of dicts: [{"chunk_index": int, "text_preview": str,
                         "label": str, "score": float}, ...]
    """
    try:
        from transformers import pipeline
        import re

        classifier = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            device=-1,
            top_k=None
        )

        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        if not sentences:
            return []

        chunks = []
        for i in range(0, len(sentences), chunk_size):
            chunk_text = " ".join(sentences[i:i + chunk_size])
            chunks.append(chunk_text)

        results = []
        for idx, chunk in enumerate(chunks):
            # Truncate each chunk to model limit
            truncated = chunk[:512]
            scores = classifier(truncated)

            if scores and isinstance(scores[0], list):
                scores = scores[0]

            top = max(scores, key=lambda x: x["score"])

            results.append({
                "chunk_index": idx + 1,
                "text_preview": chunk[:80] + ("..." if len(chunk) > 80 else ""),
                "label": top["label"],
                "score": round(top["score"], 4)
            })

        return results
    except Exception as e:
        return [{"chunk_index": 0, "label": "error", "score": 0.0, "error": str(e)}]
