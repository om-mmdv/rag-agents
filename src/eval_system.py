"""
End-to-end evaluation of the agent system.

Run from the project folder:
    python -m src.eval_system

Uses questions with a known keyword in the answer, paraphrased questions,
and questions that the documents cannot answer. Pauses between questions
keep the free API within its rate limits. Results are saved to outputs/.
"""

import json
import os
import time

from src.agents import NOT_FOUND, run
from src.eval_set import EVAL_SET
from src.retriever import Retriever

PAUSE_SECONDS = 4

# Paraphrased questions: little word overlap with the README text
PARAPHRASED = [
    {"q": "How well does the image recognition network do on its hardest benchmark split?",
     "keyword": "75.63"},
    {"q": "What decision rule separates alarms from normal card payments, and how was it picked?",
     "keyword": "cross-validation"},
    {"q": "Which statistical test showed the advertisement really helped?",
     "keyword": "z-test"},
    {"q": "What kind of data does the shop dashboard run on?",
     "keyword": "ynthetic"},
]

# Questions the documents cannot answer: the right reply is a refusal
UNANSWERABLE = [
    "Which database does the retail dashboard use?",
    "How much did the cloud hosting cost?",
    "Who is the author's employer?",
    "What GPU memory did the CIFAR-100 ResNet need?",
    "Which Python version was used for the fraud project?",
    "How many users visited the live demos?",
]


def main():
    retriever = Retriever()
    rows = []

    for item in EVAL_SET + PARAPHRASED:
        out = run(item["q"], retriever)
        attempts = sum(1 for s in out["trace"] if s["agent"] == "Answerer")
        refused = out["answer"].startswith(NOT_FOUND)
        rows.append({"type": "answerable", "q": item["q"], "answer": out["answer"],
                     "correct": item["keyword"].lower() in out["answer"].lower(),
                     "refused": refused, "attempts": attempts})
        time.sleep(PAUSE_SECONDS)

    for q in UNANSWERABLE:
        out = run(q, retriever)
        attempts = sum(1 for s in out["trace"] if s["agent"] == "Answerer")
        refused = out["answer"].startswith(NOT_FOUND) or "only answer" in out["answer"]
        rows.append({"type": "unanswerable", "q": q, "answer": out["answer"],
                     "correct": refused, "refused": refused, "attempts": attempts})
        time.sleep(PAUSE_SECONDS)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/eval_system.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    ans = [r for r in rows if r["type"] == "answerable"]
    unans = [r for r in rows if r["type"] == "unanswerable"]
    print(f"Answerable questions: {len(ans)}")
    print(f"  Correct (keyword in answer): {sum(r['correct'] for r in ans)}/{len(ans)}")
    print(f"  False refusals:              {sum(r['refused'] for r in ans)}/{len(ans)}")
    print(f"Unanswerable questions: {len(unans)}")
    print(f"  Correctly refused:           {sum(r['correct'] for r in unans)}/{len(unans)}")
    print(f"  Hallucinated:                {sum(not r['correct'] for r in unans)}/{len(unans)}")
    print(f"Average answer attempts per question: "
          f"{sum(r['attempts'] for r in rows) / len(rows):.2f}")
    print("\nFailures:")
    for r in rows:
        if not r["correct"]:
            print(f"  [{r['type']}] {r['q']}\n      -> {r['answer'][:160]}")


if __name__ == "__main__":
    main()