"""
Vector search over document chunks.

Run from the project folder:
    python -m src.retriever
Builds the index (first run downloads a ~90 MB embedding model) and
prints top results for a sample question.
"""

import os

import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunking import load_chunks
from src.config import EMBEDDING_MODEL

INDEX_PATH = os.path.join("index", "embeddings.npy")

_model = None


def _get_model():
    """Load the embedding model once."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed(texts):
    """Return L2-normalized embeddings, so a dot product equals cosine similarity."""
    vectors = _get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype="float32")


class Retriever:
    """Holds the chunks and their embeddings, and answers search queries."""

    def __init__(self, rebuild=False):
        self.chunks = load_chunks()
        if os.path.exists(INDEX_PATH) and not rebuild:
            self.vectors = np.load(INDEX_PATH)
            if len(self.vectors) != len(self.chunks):  # corpus changed
                rebuild = True
        else:
            rebuild = True
        if rebuild:
            # The source and section are included, they help matching
            texts = [f"{c.source} - {c.section}: {c.text}" for c in self.chunks]
            self.vectors = embed(texts)
            os.makedirs("index", exist_ok=True)
            np.save(INDEX_PATH, self.vectors)

    def search(self, query, k=4):
        """Return the k most similar chunks as (chunk, score) pairs."""
        scores = self.vectors @ embed([query])[0]
        best = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


if __name__ == "__main__":
    retriever = Retriever(rebuild=True)
    print(f"Indexed {len(retriever.chunks)} chunks, vector size {retriever.vectors.shape[1]}")
    question = "Which threshold was chosen for fraud detection?"
    print(f"\nQuestion: {question}")
    for chunk, score in retriever.search(question, k=3):
        print(f"  {score:.2f} [{chunk.source} / {chunk.section}] {chunk.text[:90]!r}")