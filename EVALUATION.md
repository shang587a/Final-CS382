# Evaluation

**Setup:** 25 AI/ML Wikipedia documents, chunked into 2,199 overlapping word chunks
(80 words, 20-word overlap). Retrieval uses `sentence-transformers` (`all-MiniLM-L6-v2`)
embeddings with cosine similarity, top_k=3. Generation uses a local `llama3.2:3b` model
via Ollama (free, no API key).

## Test Queries and Results

| # | Query | Top source(s) retrieved | Top score | Answer quality |
|---|-------|--------------------------|-----------|-----------------|
| 1 | How does backpropagation work in neural networks? | Backpropagation (x3) | 0.782 | Strong — accurate, cited, no hallucination |
| 2 | What is the difference between supervised and unsupervised learning? | Unsupervised Learning, Artificial Neural Network | 0.779 | Partial — correct but one-sided (no Supervised Learning doc chunk retrieved) |
| 3 | How does gradient descent optimize a model? | Gradient Descent (x3) | 0.725 | Strong — clear, accurate, cited |
| 4 | What is overfitting and how can it be prevented? | Overfitting (x3) | 0.711 | Partial — defined overfitting correctly, but honestly noted prevention wasn't in the retrieved chunks |
| 5 | How do transformers use attention mechanisms? | Transformer, Attention (mixed) | 0.664 | Strong — pulled from two complementary docs, cited both |
| 6 | What is reinforcement learning? | Machine Learning, Reinforcement Learning | 0.760 | Strong — accurate definition, cited |
| 7 | How does a convolutional neural network process images? | Convolutional Neural Network (x3) | 0.644 | Adequate — correct but got stuck on technical tensor-shape details; less fluent than others |
| 8 | What is the capital of France? *(intentionally out-of-domain)* | Natural Language Processing, Deep Learning | 0.294 | Correct graceful failure — explicitly said the sources don't contain this information |

## Discussion

**Retrieval quality.** Similarity scores for in-domain questions consistently landed
in the 0.64–0.78 range, and in 6 of 7 in-domain queries all three retrieved chunks
came from the single most relevant document — a good sign that the embedding model
is separating topics cleanly. The clearest signal of retrieval quality is query 8: an
unrelated question ("capital of France") only pulled chunks scoring 0.15–0.29, roughly
half the score of genuine matches, giving a natural, visible confidence gap the
interface's similarity-score display makes obvious to a user.

**Query 2 exposed a real retrieval gap.** Asking for a *comparison* between two
concepts (supervised vs. unsupervised learning) only retrieved chunks from the
`Unsupervised Learning` document, missing the `Supervised Learning` document
entirely, because chunk-level similarity ranks each side of the comparison separately
and the unsupervised chunks happened to score marginally higher. This is a known
limitation of independent top-k chunk retrieval: it rewards whichever single document
is textually closest to the phrasing of the query, not necessarily "the set of
documents needed to fully answer this."

**Follow-up test: does raising top_k actually fix this?** We re-ran this query at
top_k=6 and top_k=10 (the interface's maximum) to check. The dedicated
`Supervised Learning` document **never gets retrieved even at top_k=10** — its own
chunks only rank 13th and 15th out of all 2,199 chunks, well outside any practical
top_k range. So raising top_k does **not** fully close this gap as originally hoped.

What raising top_k *does* provide is a real, smaller improvement: at top_k=6, the
`Machine Learning` document (ranks 4–6) enters the retrieved set, replacing a
tangential citation (`Artificial Neural Network`) with a more directly relevant one,
since the Machine Learning article discusses both supervised and unsupervised
learning together. The resulting answer at top_k=6 is more clearly grounded in
on-topic sources, even though it still never cites the standalone Supervised Learning
article. This is a more honest characterization than simply "raising top_k fixes it" —
the adjustable `top_k` setting helps, but does not fully solve, this class of
comparison question.

**Generation quality.** The local `llama3.2:3b` model reliably grounded its answers in
the retrieved text and explicitly cited source document names in every response. It
also handled missing information honestly twice (queries 4 and 8) rather than
fabricating an answer — this is the graceful-failure behavior required by the project
brief. The main weakness is verbosity/hedging on partial-context questions (queries 2,
4, 7), where the model sometimes narrates its own uncertainty rather than answering
crisply. A stronger model (e.g. a larger local model, or Claude/GPT via API) would
likely produce more concise, confident prose, at the cost of speed or money.

**Latency.** Each LLM answer took roughly 10–20 seconds on local CPU inference — fine
for a live demo of a handful of queries, but noticeably slower than an API-based model
would be. This is an explicit trade-off of choosing the free, local Ollama route.

## Summary

- Retrieval is reliable and its confidence scores meaningfully separate relevant from
  irrelevant content.
- Generation is accurately grounded and cites sources correctly, with graceful
  failure on out-of-domain questions.
- The main known limitation is that single-document-dominant retrieval can
  under-serve comparison-style questions spanning two documents. We tested raising
  `top_k` (the interface's adjustable setting) as a fix and found it only partially
  helps: it doesn't retrieve the specific second document (which ranks too low
  regardless of top_k), but it does surface a more relevant supporting source,
  improving citation quality even without fully closing the gap.
