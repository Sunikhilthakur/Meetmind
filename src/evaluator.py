"""
evaluator.py — ROUGE-based evaluation for comparing multiple summaries.

Uses the rouge-score library to compute ROUGE-1, ROUGE-2, and ROUGE-L
scores between all pairs of generated summaries.
"""


def evaluate_rouge(summaries: dict) -> dict:
    """
    Compute pairwise ROUGE scores between all summaries.

    Args:
        summaries: Dictionary of model_name -> summary_text.
                   e.g. {"textrank": "...", "bart": "...", "groq": "..."}

    Returns:
        Dictionary keyed by pair names with ROUGE-1, ROUGE-2, ROUGE-L scores.
        e.g. {"textrank_vs_bart": {"rouge1": ..., "rouge2": ..., "rougeL": ...}, ...}
    """
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True
        )

        # Filter out error messages
        valid = {
            k: v for k, v in summaries.items()
            if v and not v.startswith("[") and len(v) > 10
        }

        if len(valid) < 2:
            return {"error": "Need at least 2 valid summaries to compare."}

        results = {}
        model_names = list(valid.keys())

        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                name_a = model_names[i]
                name_b = model_names[j]
                pair_key = f"{name_a}_vs_{name_b}"

                scores = scorer.score(valid[name_a], valid[name_b])

                results[pair_key] = {
                    "rouge1": {
                        "precision": round(scores["rouge1"].precision, 4),
                        "recall": round(scores["rouge1"].recall, 4),
                        "f1": round(scores["rouge1"].fmeasure, 4)
                    },
                    "rouge2": {
                        "precision": round(scores["rouge2"].precision, 4),
                        "recall": round(scores["rouge2"].recall, 4),
                        "f1": round(scores["rouge2"].fmeasure, 4)
                    },
                    "rougeL": {
                        "precision": round(scores["rougeL"].precision, 4),
                        "recall": round(scores["rougeL"].recall, 4),
                        "f1": round(scores["rougeL"].fmeasure, 4)
                    }
                }

        return results
    except Exception as e:
        return {"error": f"ROUGE evaluation failed: {str(e)}"}
