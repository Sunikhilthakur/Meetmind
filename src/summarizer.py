"""
summarizer.py — Multi-model summarization pipeline.

Three approaches:
  1. Extractive (TextRank/LexRank via sumy)
  2. Abstractive local (facebook/bart-large-cnn via HuggingFace)
  3. Abstractive cloud (LLaMA via GROQ API)
"""

import os
import json


# ─────────────────────────────────────────────
# 1. Extractive — TextRank (LexRank via sumy)
# ─────────────────────────────────────────────

def summarize_textrank(text: str, sentence_count: int = 5) -> str:
    """
    Extractive summarization using LexRank (TextRank family) from sumy.

    Args:
        text: Raw meeting transcript.
        sentence_count: Number of sentences in the summary.

    Returns:
        Extractive summary string.
    """
    try:
        from sumy.parsers.plaintext import PlaintextParser
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.summarizers.lex_rank import LexRankSummarizer
        import nltk

        # Ensure punkt tokenizer data is available
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        parser = PlaintextParser.from_string(text, Tokenizer("english"))
        summarizer = LexRankSummarizer()
        summary_sentences = summarizer(parser.document, sentence_count)

        return " ".join(str(s) for s in summary_sentences)
    except Exception as e:
        return f"[TextRank Error] {str(e)}"


# ─────────────────────────────────────────────
# 2. Abstractive Local — BART (HuggingFace)
# ─────────────────────────────────────────────

def summarize_bart(text: str, max_length: int = 150, min_length: int = 40) -> str:
    """
    Abstractive summarization using facebook/bart-large-cnn.

    Args:
        text: Raw meeting transcript.
        max_length: Maximum summary token length.
        min_length: Minimum summary token length.

    Returns:
        Abstractive summary string.
    """
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        model_name = "facebook/bart-large-cnn"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        # BART has a 1024 token limit; truncate input if needed
        max_input_chars = 3000
        truncated = text[:max_input_chars] if len(text) > max_input_chars else text

        inputs = tokenizer(truncated, max_length=1024, return_tensors="pt", truncation=True)
        summary_ids = model.generate(
            inputs["input_ids"], 
            max_length=max_length, 
            min_length=min_length, 
            do_sample=False
        )
        return tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    except Exception as e:
        return f"[BART Error] {str(e)}"


# ─────────────────────────────────────────────
# 3. Abstractive Cloud — GROQ (LLaMA 3.1)
# ─────────────────────────────────────────────

def summarize_groq(text: str, api_key: str = None) -> str:
    """
    Abstractive summarization using GROQ API with LLaMA 3.1-8b.

    Args:
        text: Raw meeting transcript.
        api_key: GROQ API key. Falls back to GROQ_API_KEY env var.

    Returns:
        Abstractive summary string.
    """
    try:
        from groq import Groq

        key = api_key or os.getenv("GROQ_API_KEY")
        if not key:
            return "[GROQ Error] No API key provided. Set GROQ_API_KEY in .env"

        client = Groq(api_key=key)

        system_prompt = (
            "You are an assistant that turns raw meeting transcripts into clear, "
            "structured summaries.\n"
            "Rules:\n"
            "- Be concise. Use bullet points and headings when appropriate.\n"
            "- Highlight action items with assignees and due dates if mentioned.\n"
            "- If the transcript lacks info, say so briefly."
        )

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Summarize the following meeting transcript:\n\n{text}"}
            ],
            temperature=0.2,
            max_tokens=1200
        )

        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[GROQ Error] {str(e)}"


# ─────────────────────────────────────────────
# Combined Pipeline
# ─────────────────────────────────────────────

def summarize_all(text: str, api_key: str = None) -> dict:
    """
    Run all three summarization models and return results.

    Args:
        text: Raw meeting transcript.
        api_key: GROQ API key (optional, reads from env).

    Returns:
        Dictionary with keys: 'textrank', 'bart', 'groq'
    """
    return {
        "textrank": summarize_textrank(text),
        "bart": summarize_bart(text),
        "groq": summarize_groq(text, api_key)
    }
