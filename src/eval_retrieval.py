"""
Measure retrieval quality on the evaluation questions.

Run from the project folder:
    python -m src.eval_retrieval
"""

from src.eval_set import EVAL_SET
from src.retriever import Retriever


def evaluate(retriever, k=3):
    """Return Hit@1, Hit@k, MRR (by source) and keyword hit rate in the top k."""
    hit1 = hitk = kw = 0
    reciprocal = []
    misses = []
    for item in EVAL_SET:
        results = retriever.search(item["q"], k=k)
        sources = [chunk.source for chunk, _ in results]
        hit1 += sources[0] == item["source"]
        hitk += item["source"] in sources
        reciprocal.append(1 / (sources.index(item["source"]) + 1)
                          if item["source"] in sources else 0)
        found = any(item["keyword"] in chunk.text for chunk, _ in results)
        kw += found
        if not found:
            misses.append(item["q"])
    n = len(EVAL_SET)
    return hit1 / n, hitk / n, sum(reciprocal) / n, kw / n, misses


if __name__ == "__main__":
    h1, hk, mrr, kw, misses = evaluate(Retriever())
    print(f"Questions: {len(EVAL_SET)}")
    print(f"Hit@1 (right document first): {h1:.0%}")
    print(f"Hit@3 (right document in top 3): {hk:.0%}")
    print(f"MRR: {mrr:.2f}")
    print(f"Keyword found in top 3 chunks: {kw:.0%}")
    for q in misses:
        print(f"  MISS: {q}")