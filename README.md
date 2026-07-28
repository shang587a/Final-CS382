# RAG-Based AI Search System — AI & Machine Learning Fundamentals

A Retrieval-Augmented Generation (RAG) search system that answers questions about
core AI/Machine Learning concepts, grounded entirely in a collection of real source
documents, with visible citations back to those sources. This is not a general
chatbot — if the answer isn't in the document collection, the system says so instead
of guessing.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

**For LLM-generated answers** (the "llm" answer mode), you also need
[Ollama](https://ollama.com) running locally:

```bash
ollama serve                # start the Ollama server (in its own terminal)
ollama pull llama3.2:3b     # one-time download, ~2GB
```

No API key is required — generation runs fully locally and free. If Ollama isn't
running, the interface falls back to "extractive" mode, which works with zero setup.

## What's in this project

- **Document collection** (`data/ai_ml_docs/`) — 25 real documents covering AI/ML
  fundamentals: Machine Learning, Deep Learning, Neural Networks (ANN/CNN/RNN/
  Transformer), NLP, Supervised/Unsupervised/Reinforcement Learning, Overfitting,
  Gradient Descent, Backpropagation, SVM, Decision Trees, Random Forest, K-Means,
  Word Embeddings, Attention, GANs, Autoencoders, Transfer Learning, Feature
  Engineering, Bias-Variance Tradeoff, and Large Language Models. Sourced from
  Wikipedia and cleaned to remove citation/reference-list boilerplate.
- **Ingestion** (`rag/ingest.py`) — loads `.txt` files and splits them into
  overlapping, fixed-size chunks (80 words, 20-word overlap).
- **Retrieval** (`rag/embed_store.py`) — embeds chunks and queries using
  `sentence-transformers` (`all-MiniLM-L6-v2`), ranked by cosine similarity. Runs
  locally, no API key or internet connection required after the model is
  downloaded once.
- **Generation** (`rag/generate.py`) — two modes:
  - `extractive`: stitches retrieved chunks together verbatim (no LLM, useful for
    debugging retrieval quality in isolation)
  - `llm`: sends the query and retrieved chunks to a local `llama3.2:3b` model via
    Ollama, which writes a grounded answer citing its sources by name. Fails
    gracefully (falls back to extractive mode with an explanation) if Ollama isn't
    running.
- **Interface** (`app.py`) — a Streamlit search UI: query box, generated-answer
  panel, and an expandable, scored list of source chunks. Sidebar controls `top_k`
  (number of chunks retrieved) and answer mode.

## Architecture

```
Query ──▶ Embed (sentence-transformers) ──▶ Cosine similarity search over
          pre-computed chunk embeddings ──▶ top-k chunks ──▶ LLM (Ollama,
          llama3.2:3b) ──▶ grounded, cited answer ──▶ displayed with sources
          and similarity scores in the Streamlit interface
```

The four layers (ingestion, retrieval, generation, interface) are separable modules:
`rag/ingest.py`, `rag/embed_store.py`, `rag/generate.py`, and `app.py` respectively.
Each can be modified or swapped independently — e.g. swapping the vector store for
FAISS/Chroma would only require changes inside `embed_store.py`.

## Evaluation

See [`EVALUATION.md`](EVALUATION.md) for 8 test queries (7 in-domain, 1 intentionally
out-of-domain) with retrieval scores, generated answers, and a discussion of what
worked well and what didn't.

## Known limitations

- **Comparison-style questions can under-retrieve.** Questions spanning two concepts
  (e.g. "supervised vs. unsupervised learning") sometimes only retrieve chunks from
  one side of the comparison, since each chunk is ranked independently by similarity
  to the whole query. Raising `top_k` in the sidebar mitigates this.
- **Fixed-size chunking can split sentences or ideas mid-thought.** A section-aware
  chunker would preserve more coherent units, at the cost of more complex ingestion
  logic.
- **In-memory cosine similarity** is used for the vector store rather than a real
  vector database (FAISS/Chroma). This is fine at the current scale (~2,200 chunks)
  but wouldn't scale efficiently to a much larger corpus.
- **Local LLM latency.** `llama3.2:3b` on local CPU takes roughly 10–20 seconds per
  answer — acceptable for a live demo of a handful of queries, but slower than a
  hosted API-based model would be.
- **Occasional verbosity/hedging** in generated answers on partial-context questions,
  where the model narrates its own uncertainty rather than answering concisely.

## Project structure

```
final_project_starter/
├── app.py                  # Streamlit interface
├── requirements.txt
├── EVALUATION.md            # test queries + discussion
├── data/
│   └── ai_ml_docs/          # 25 AI/ML documents (used by the app)
└── rag/
    ├── ingest.py            # load + chunk documents
    ├── embed_store.py       # embed chunks + similarity search
    └── generate.py          # turn retrieved chunks into an answer (extractive or LLM)
```
