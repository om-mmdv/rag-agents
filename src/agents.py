"""
Agent orchestration: Router -> Retriever/Answerer -> Critic (with retries).

Run from the project folder:
    python -m src.agents

Every step is recorded in a trace, so the work of the agents is visible.
"""

import json
import re

from src.llm import ask
from src.rag import SYSTEM, build_prompt
from src.retriever import Retriever

MAX_ATTEMPTS = 3  # first try + 2 retries
NOT_FOUND = "I could not find this in the documents."


def parse_json(text, default):
    """Extract the first JSON object from an LLM reply, or return a default."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else default
    except json.JSONDecodeError:
        return default


def router(question):
    """Classify a question: 'search', 'chat' or 'out_of_scope'."""
    prompt = (
        "Classify the user message for an assistant that answers questions about "
        "a data science portfolio (7 projects: image classification, house prices, "
        "A/B test, retail dashboard, fraud detection, review sentiment, sales "
        "forecast). Reply with JSON only: {\"route\": \"search\" | \"chat\" | "
        "\"out_of_scope\"}. 'chat' = greetings or thanks, 'out_of_scope' = "
        "unrelated to the portfolio.\n\nMessage: " + question
    )
    result = parse_json(ask(prompt, temperature=0.0), {"route": "search"})
    return result.get("route", "search") if result.get("route") in (
        "search", "chat", "out_of_scope") else "search"


def critic(question, answer_text, results):
    """
    Check an answer. Returns (ok, reason).
    Cheap rule first: a real answer must cite at least one passage.
    Then the LLM checks that the answer is supported by the passages.
    """
    if answer_text.strip().startswith(NOT_FOUND):
        # A refusal is honest only if the search found nothing close.
        best_score = results[0][1] if results else 0.0
        if best_score >= 0.45:
            return False, f"refused although a similar passage exists (score {best_score:.2f})"
        return True, "honest 'not found' answer"
    if not re.search(r"\[\d+\]", answer_text):
        return False, "no citations"
    context = "\n".join(f"[{i}] {c.text}" for i, (c, _) in enumerate(results, 1))
    prompt = (
        "Check whether every claim in the ANSWER is supported by the CONTEXT. "
        "Reply with JSON only: {\"supported\": true | false, \"reason\": \"...\"}.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER: {answer_text}"
    )
    verdict = parse_json(ask(prompt, temperature=0.0), {"supported": True})
    return bool(verdict.get("supported", True)), str(verdict.get("reason", ""))


def rewrite_query(question, reason):
    """Ask the LLM for a better search query after a failed attempt."""
    prompt = (
        f"The search for this question failed ({reason}). Write one better "
        f"search query (keywords, no explanation).\nQuestion: {question}"
    )
    return ask(prompt, temperature=0.3).strip().strip('"') or question


def run(question, retriever, k=4):
    """Run the whole pipeline. Returns the final answer, sources and the trace."""
    trace = []
    route = router(question)
    trace.append({"agent": "Router", "result": route})

    if route == "chat":
        text = ask(question, system="Reply briefly and politely. You help with "
                   "questions about a data science portfolio.")
        return {"answer": text, "results": [], "trace": trace}
    if route == "out_of_scope":
        trace.append({"agent": "Answerer", "result": "refused: out of scope"})
        return {"answer": "I can only answer questions about the portfolio projects.",
                "results": [], "trace": trace}

    query, text, results = question, "", []
    for attempt in range(1, MAX_ATTEMPTS + 1):
        results = retriever.search(query, k=k + 2 * (attempt - 1))
        trace.append({"agent": "Retriever", "attempt": attempt, "query": query,
                      "result": [f"{c.source}/{c.section}" for c, _ in results]})
        text = ask(build_prompt(question, results), system=SYSTEM, temperature=0.0)
        trace.append({"agent": "Answerer", "attempt": attempt, "result": text})

        ok, reason = critic(question, text, results)
        trace.append({"agent": "Critic", "attempt": attempt, "ok": ok, "reason": reason})
        if ok:
            break
        if attempt < MAX_ATTEMPTS:
            query = rewrite_query(question, reason)

    if not ok:
        text = NOT_FOUND + " (verification failed)"
    return {"answer": text, "results": results, "trace": trace}


if __name__ == "__main__":
    retriever = Retriever()
    for q in ["Hello!", "What is the capital of France?",
              "What was the best model for forecasting store sales?",
              "Which database does the retail dashboard use?"]:
        out = run(q, retriever)
        print(f"\nQ: {q}\nA: {out['answer']}")
        for step in out["trace"]:
            print("   ", {k: (str(v)[:70]) for k, v in step.items()})