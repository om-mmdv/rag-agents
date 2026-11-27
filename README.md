# Portfolio Assistant: RAG with Agents

**Live demo:** https://rag-agents-x.streamlit.app/

A question-answering assistant over the READMEs of seven data science projects. Retrieval-augmented generation (RAG) with four cooperating agents, citations and an agent trace, built in plain Python (no agent framework) with Gemini as the LLM.

## How it works

    question -> Router -> Retriever -> Answerer -> Critic -> answer + sources
                  |                                  |
                  |                       retry with a rewritten query
                  +-> chat / out of scope (no search)

- Router: classifies the message as search, chat or out of scope.
- Retriever: local embeddings (all-MiniLM-L6-v2) and cosine search over 41 chunks.
- Answerer: answers only from numbered passages and cites them like [1].
- Critic: rejects answers without citations or unsupported by the context, and also rejects false refusals (the answer says "not found" although a similar passage exists). On failure the query is rewritten and the search widened, up to 3 attempts.
- Every step is recorded in a trace shown in the app.

## Evaluation

Retrieval (10 questions written for the corpus, so optimistic): Hit@1 100%, Hit@3 100%, MRR 1.00, keyword in top 3 chunks 90%.

End-to-end (20 questions, automatic keyword check):

| Metric | Result |
|---|---|
| Answerable, correct | 12 of 14 (13 of 14 counting a correct answer written as LaTeX that the keyword check missed) |
| False refusals | 1 of 14 |
| Unanswerable, correctly refused | 6 of 6 |
| Hallucinated | 0 of 6 |
| Average answer attempts per question | 1.35 |

The Critic fixed a real false refusal: for "What was the best model for forecasting store sales?" the first attempt said "not found", the Critic rejected it, the query was rewritten and the second attempt answered correctly.

## Project structure

    src/
      config.py          settings (.env locally, Streamlit secrets in the cloud)
      llm.py             the only file that knows about Gemini
      chunking.py        Markdown splitting by headings
      retriever.py       embeddings and vector search
      rag.py             prompt with numbered context and citations
      agents.py          Router, Critic and the orchestration loop
      eval_set.py        evaluation questions
      eval_retrieval.py  retrieval metrics
      eval_system.py     end-to-end evaluation
    docs/                the seven README files (the corpus)
    app.py               Streamlit chat

## Installation

    git clone https://github.com/om-mmdv/rag-agents.git
    cd rag-agents
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

Create a .env file with GEMINI_API_KEY and GEMINI_MODEL (free key from Google AI Studio), then run: streamlit run app.py

## Limitations

- Small corpus (41 chunks): retrieval is easier than on real document collections.
- Evaluation sets are tiny and the keyword check is crude; percentages are rough.
- Vector search struggles with heavily paraphrased questions and with tables of numbers.
- The free Gemini tier has rate limits and occasional overload (429, 503); the code retries but can still fail.
- Model names change quickly; the model is configured through GEMINI_MODEL.

## Possible improvements

- Hybrid search (BM25 plus embeddings) and a reranker
- Larger and independently written evaluation set
- Compare chunk sizes and the number of retrieved passages
- Swap the LLM provider by editing only src/llm.py
