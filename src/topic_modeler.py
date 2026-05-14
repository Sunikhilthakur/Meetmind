"""
topic_modeler.py — LDA Topic Modeling for meeting transcripts.

Uses sklearn's LatentDirichletAllocation with CountVectorizer to extract
topics and their keyword distributions. Optionally generates pyLDAvis
interactive visualization.
"""


def extract_topics(text: str, n_topics: int = 3, n_words: int = 5) -> list:
    """
    Extract topics from text using LDA.

    Args:
        text: Raw meeting transcript.
        n_topics: Number of topics to extract.
        n_words: Number of top keywords per topic.

    Returns:
        List of dicts: [{"topic": int, "keywords": [{"word": str, "weight": float}]}]
    """
    try:
        from sklearn.decomposition import LatentDirichletAllocation
        from sklearn.feature_extraction.text import CountVectorizer

        # Split text into sentences/lines as pseudo-documents
        documents = [line.strip() for line in text.split("\n") if line.strip()]
        if len(documents) < 2:
            # Not enough documents for meaningful LDA
            documents = [text[i:i+200] for i in range(0, len(text), 200)]

        vectorizer = CountVectorizer(
            max_df=0.95,
            min_df=1,
            stop_words="english",
            max_features=1000
        )
        doc_term_matrix = vectorizer.fit_transform(documents)
        feature_names = vectorizer.get_feature_names_out()

        lda = LatentDirichletAllocation(
            n_components=min(n_topics, len(documents)),
            random_state=42,
            max_iter=20
        )
        lda.fit(doc_term_matrix)

        topics = []
        for idx, topic_dist in enumerate(lda.components_):
            top_indices = topic_dist.argsort()[-n_words:][::-1]
            keywords = [
                {
                    "word": feature_names[i],
                    "weight": round(float(topic_dist[i]), 4)
                }
                for i in top_indices
            ]
            topics.append({
                "topic": idx + 1,
                "keywords": keywords
            })

        return topics
    except Exception as e:
        return [{"topic": 0, "keywords": [], "error": str(e)}]


def get_pyldavis_html(text: str, n_topics: int = 3) -> str:
    """
    Generate pyLDAvis interactive visualization as HTML string.

    Args:
        text: Raw meeting transcript.
        n_topics: Number of topics.

    Returns:
        HTML string for embedding, or error message.
    """
    try:
        from sklearn.decomposition import LatentDirichletAllocation
        from sklearn.feature_extraction.text import CountVectorizer
        import pyLDAvis
        import pyLDAvis.sklearn

        documents = [line.strip() for line in text.split("\n") if line.strip()]
        if len(documents) < 2:
            documents = [text[i:i+200] for i in range(0, len(text), 200)]

        vectorizer = CountVectorizer(
            max_df=0.95,
            min_df=1,
            stop_words="english",
            max_features=1000
        )
        doc_term_matrix = vectorizer.fit_transform(documents)

        lda = LatentDirichletAllocation(
            n_components=min(n_topics, len(documents)),
            random_state=42,
            max_iter=20
        )
        lda.fit(doc_term_matrix)

        vis_data = pyLDAvis.sklearn.prepare(lda, doc_term_matrix, vectorizer)
        return pyLDAvis.prepared_data_to_html(vis_data)

    except ImportError:
        return "<p>pyLDAvis is not installed. Run: pip install pyLDAvis</p>"
    except Exception as e:
        return f"<p>Error generating LDA visualization: {str(e)}</p>"
