"""
Retrieval-augmented answering with citations.

Run from the project folder:
    python -m src.rag
"""

from src.llm import ask
from src.retriever import Retriever

SYSTEM = (
    "You answer questions about a data science portfolio using ONLY the "
    "numbered context passages. Cite the passages you used like [1] or [2][3]. "
    "If the passages do not contain the answer, reply exactly: "
    "\"I could not find this in the documents.\" Never use outside knowledge. "
    "Be concise (1-3 sentences)."
)


def build_prompt(question, results):
    """Format retrieved chunks as numbered context followed by the question."""
    context = "\n\n".join(
        f"[{i}] ({chunk.source} / {chunk.section})\n{chunk.text}"
        for i, (chunk, _) in enumerate(results, start=1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def answer(question, retriever, k=4):
    """Return a dict with the answer text and the chunks it was based on."""
    results = retriever.search(question, k=k)
    text = ask(build_prompt(question, results), system=SYSTEM, temperature=0.0)
    return {"question": question, "answer": text, "results": results}


if __name__ == "__main__":
    retriever = Retriever()
    questions = [
        "What top-1 accuracy did the best CIFAR-100 model reach?",
        "Why was accuracy not used for fraud detection?",
        "Which database does the retail dashboard use?",  # not in the documents
    ]
    for q in questions:
        out = answer(q, retriever)
        print(f"\nQ: {q}\nA: {out['answer']}")
        print("Sources:", [f"{c.source}/{c.section}" for c, _ in out["results"]])