"""
Portfolio assistant: RAG with agents (Streamlit chat).

Run from the project folder:
    streamlit run app.py
"""

import re

import streamlit as st

from src.agents import run
from src.retriever import Retriever

st.set_page_config(page_title="Portfolio assistant", page_icon="🤖", layout="wide")


@st.cache_resource
def get_retriever():
    return Retriever()


def cited_chunks(answer, results):
    """Return only the chunks the answer cites, e.g. [1] [3]."""
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return [(i, results[i - 1][0]) for i in sorted(numbers) if 0 < i <= len(results)]


st.title("Portfolio Assistant")
st.caption("RAG over the READMEs of 7 data science projects. Router, Retriever, "
           "Answerer and Critic agents; the answer cites its sources.")

examples = ["What top-1 accuracy did the best CIFAR-100 model reach?",
            "Why was accuracy not used for fraud detection?",
            "What was the best model for forecasting store sales?",
            "Which database does the retail dashboard use?"]
st.sidebar.header("Try an example")
for example in examples:
    if st.sidebar.button(example):
        st.session_state["pending"] = example

if "history" not in st.session_state:
    st.session_state["history"] = []

for message in st.session_state["history"]:
    with st.chat_message(message["role"]):
        st.write(message["text"])
        if message.get("sources"):
            with st.expander("Sources"):
                for i, chunk in message["sources"]:
                    st.markdown(f"**[{i}] {chunk.source} / {chunk.section}**")
                    st.caption(chunk.text[:400])
        if message.get("trace"):
            with st.expander("Agent trace"):
                st.json(message["trace"])

question = st.chat_input("Ask about the projects...") or st.session_state.pop("pending", None)
if question:
    st.session_state["history"].append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Agents are working..."):
                out = run(question, get_retriever())
            sources = cited_chunks(out["answer"], out["results"])
            st.write(out["answer"])
            st.session_state["history"].append({
                "role": "assistant", "text": out["answer"],
                "sources": sources, "trace": out["trace"]})
            st.rerun()
        except Exception as error:
            st.error(f"The language model is unavailable right now ({str(error)[:100]}). "
                     "Free-tier limits may be exhausted; try again later.")