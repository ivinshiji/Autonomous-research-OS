# Autonomous Research OS

**A multi-agent Corrective RAG system for academic paper analysis.** It notices when retrieval is weak, fixes it, and checks every answer against its sources before returning it.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-agentic-orange) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

## Why

Naive RAG retrieves once and answers whatever comes back, even when the chunks are off-topic. That's where hallucinations come from. This project adds a self-correction loop: grade the retrieval, rewrite or fall back when it's weak, then grade the answer itself.

## How it works

```
question ─► Router ─► Hybrid Retrieve ─► Relevance Grader ──relevant──► Generate ─► Hallucination Grader ─► answer
                         ▲   (FAISS + BM25 → RRF)     │                                   │
                         │                         weak│                          unsupported claim
                         └──── Query Rewriter ◄────────┤                                → flagged
                                                       └─► arXiv API fallback
```

- **Router**: decides whether the local paper index can answer, or external search is needed.
- **Hybrid retrieval**: dense search (FAISS + Sentence-Transformers) and sparse search (BM25), fused with a hand-implemented **Reciprocal Rank Fusion (RRF)**.
- **Relevance grader**: an LLM scores each chunk through structured **Pydantic v2** outputs. Low confidence triggers a query rewrite or an **arXiv API** fallback.
- **Hallucination grader**: every generated answer is checked against the retrieved context. Unsupported claims are flagged before the answer is returned.
- **Streamlit UI**: upload and index papers, then chat. Each answer shows the route taken, retrieval confidence and hallucination grade.

## Evaluation

A **RAGAS** harness benchmarks the corrective pipeline against a naive single-pass RAG baseline on:

| Metric | What it measures |
|---|---|
| Faithfulness | Is the answer supported by the retrieved context? |
| Answer relevancy | Does the answer address the question? |
| Context precision | Are the retrieved chunks relevant? |
| Context recall | Was the needed information retrieved? |

<!-- Add your benchmark numbers here, e.g. "Faithfulness: 0.91 vs 0.74 baseline" -->

## Tech stack

Python · LangGraph · LangChain · FAISS · BM25 · Sentence-Transformers · Groq · Pydantic v2 · Streamlit · RAGAS

## Run it locally

```bash
git clone https://github.com/ivinshiji/autonomous-research-os.git
cd autonomous-research-os
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt          # app only; use requirements-dev.txt for tests, RAGAS and other backends
cp .env.example .env        # Windows: copy .env.example .env  -> then add your GROQ_API_KEY
```

**Web app (recommended)**

```bash
streamlit run streamlit_app.py
```

Upload PDFs in the sidebar, click **Build / rebuild index**, then ask questions.

**Command line**

```bash
python -m app.main index                      # index PDFs in data/papers
python -m app.main ask "What method does the paper use?"
python -m app.main chat                       # multi-turn chat
```

**Tests and evaluation**

```bash
pip install -r requirements-dev.txt
pytest -q                                     # offline unit tests (no API keys needed)
python -m evaluation.evaluate_ragas           # RAGAS: corrective pipeline vs naive RAG
```

Defaults: Groq (`openai/gpt-oss-120b`) for the LLM and local `all-MiniLM-L6-v2` embeddings, so the only key you need is `GROQ_API_KEY`. Switch providers in `.env`.

## Project structure

```
app/
  graph.py            LangGraph state machine (nodes + conditional edges)
  nodes/              router, retrieve, grade_documents, rewrite, web_search, generate, hallucination_grader
  retriever.py        hybrid FAISS + BM25 retriever with hand-written RRF
  chains.py           Pydantic structured-output schemas and LLM chains
  ingest.py           PDF loading and chunking
  config.py           typed settings from .env
  main.py             CLI
streamlit_app.py      web UI
evaluation/           RAGAS benchmark harness
tests/                unit tests for routing logic and RRF
```

## Author

**Ivin Shiji**, B.Tech AI & ML, CHRIST University, Bengaluru · [LinkedIn](https://www.linkedin.com/in/ivin-shiji-9bb326304) · ivin.shiji.ai@gmail.com
