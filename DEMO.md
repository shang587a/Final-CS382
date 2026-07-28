# Demo Guide

How to set up, run, and present this RAG-based AI search system to your instructor.

## 1. One-time setup (only needed the first time on a machine)

```bash
cd "/Users/sophanrothhang/year3/CS382-Search Engine/final_project_starter"
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com) if not already installed, then pull the model:

```bash
ollama pull llama3.2:3b     # ~2GB, one-time download
```

## 2. Before every demo

Start Ollama's server (leave this terminal open/running in the background):

```bash
ollama serve
```
curl -s http://localhost:11434/api/tags

Check it's actually running and the model is loaded:

```bash
ollama list
```

You should see `llama3.2:3b` listed. If `ollama serve` says a server is already
running, that's fine — it means it's already up.

## 3. Start the app

In a separate terminal:

```bash
cd "/Users/sophanrothhang/year3/CS382-Search Engine/final_project_starter"
streamlit run app.py
python3 -m streamlit run app.py
```

Open the URL it prints — usually **http://localhost:8501**.

**Tip:** run one test query yourself before your instructor arrives, so the model is
"warmed up" and the first real query in front of them doesn't feel slow.

## 4. Demo script

### Intro (30 seconds)
> "This is a RAG-based search system over 25 AI/Machine Learning documents. Unlike a
> general chatbot, it only answers from these documents and shows exactly which
> sources it used."

### Show ingestion
Point at the sidebar: **"Indexed 25 documents → 2,199 chunks"** — proves real data was
loaded and chunked, not fabricated.

### Explain the architecture (justify your design — LLO1/LLO2)
> "Documents get split into chunks, embedded into vectors using sentence-transformers,
> and stored. When I type a question, it gets embedded too and compared by cosine
> similarity to find the top-k most relevant chunks. Those chunks get passed to a
> local LLM — llama3.2 running through Ollama — which writes an answer and cites its
> sources."

### Live query #1 — happy path
- Set **answer mode** to `llm`
- Type: *"How does backpropagation work in neural networks?"*
- Click **Search** (takes ~10–20 seconds — narrate what's happening while it loads)
- Read part of the **answer**
- **Expand the sources panel** — show document name + similarity score for each chunk:
  > "You can see it's grounded in this exact document, scoring 0.78 similarity."

### Live query #2 — graceful failure (shows you handled edge cases)
- Type: *"What is the capital of France?"*
- Show the answer says something like *"the sources don't contain this information"*
  instead of making something up.
  > "This proves it doesn't hallucinate — if it's not in the documents, it says so."

### Adjustable setting
- Move the **top_k** slider (e.g. from 3 to 5), re-run a query, show the sources panel
  changes.
  > "This is the adjustable setting required by the brief — you can control how many
  > chunks get retrieved."

### Reference your evaluation (justify performance — LLO2)
> "I tested this against 8 queries — full write-up is in EVALUATION.md. Retrieval
> scored 0.64–0.78 similarity on in-domain questions versus 0.15–0.29 on an
> out-of-domain question, so there's a clear confidence gap. I also found a real
> limitation: comparison questions like 'supervised vs unsupervised learning'
> sometimes only pull chunks from one side of the comparison — I documented why that
> happens and how raising top_k helps."

### Close (documentation/architecture — LLO3)
> "Everything is documented in README.md — setup, architecture, and known
> limitations, including why I chose a free local LLM (Ollama) over a paid API: the
> brief doesn't require a specific provider, just the architecture."

## 5. Backup queries (already tested, safe to reuse live)

- "How does backpropagation work in neural networks?"
- "What is the difference between supervised and unsupervised learning?"
- "How does gradient descent optimize a model?"
- "What is overfitting and how can it be prevented?"
- "How do transformers use attention mechanisms?"
- "What is reinforcement learning?"
- "How does a convolutional neural network process images?"
- "What is the capital of France?" *(intentionally out-of-domain, to show graceful failure)*

## 6. If something breaks live

- **Ollama not responding / LLM mode fails:** switch **answer mode to `extractive`**
  in the sidebar — it still works with zero dependencies on Ollama, and still proves
  retrieval is working correctly. Say: "this shows retrieval quality independent of
  the LLM step."
- **App won't start / port already in use:** check if a previous instance is still
  running (`lsof -i :8501` or just try a different port with
  `streamlit run app.py --server.port 8502`).
- **Ollama server not running:** run `ollama serve` in a terminal and leave it open,
  then retry the query.

## Reference documents

- `README.md` — setup, architecture, project structure, known limitations
- `EVALUATION.md` — 8 test queries with retrieval scores and a qualitative discussion
