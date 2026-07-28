"""
Generation: turn retrieved chunks + a query into a final answer.

Two modes are provided:
- "extractive" (default): no LLM needed, works immediately. Just stitches
  together the retrieved chunks so you can verify retrieval quality.
- "llm": calls a local Ollama model (llama3.2:3b) to write a grounded answer
  from the retrieved context, citing sources. Runs fully locally — no API key,
  no cost. Requires `ollama serve` running and the model pulled
  (`ollama pull llama3.2:3b`).
"""

import json
import urllib.request
from typing import List, Tuple

from .ingest import Chunk

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"


def extractive_answer(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    if not retrieved:
        return "No relevant passages were found for that query."
    lines = [f"Top passages related to: “{query}”\n"]
    for chunk, score in retrieved:
        lines.append(f"[{chunk.doc_title}, score={score:.2f}] {chunk.text}\n")
    return "\n".join(lines)


def build_prompt(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    context = "\n\n".join(f"Source: {c.doc_title}\n{c.text}" for c, _ in retrieved)
    return (
        "You are answering a question using the sources below. Write a direct, "
        "confident answer using whatever relevant information the sources contain, "
        "even if they don't cover every detail — do not refuse to answer just "
        "because the explanation isn't exhaustive. Cite the source title(s) you "
        "used.\n\n"
        "Only say the sources don't contain the answer if they are about a "
        "genuinely different topic than the question. In that case, simply state "
        "that the sources don't cover this topic — do not suggest looking "
        "elsewhere, and do not answer from outside knowledge.\n\n"
        f"Sources:\n{context}\n\nQuestion: {query}\nAnswer:"
    )


def llm_answer(query: str, retrieved: List[Tuple[Chunk, float]]) -> str:
    """Generate a grounded, cited answer using a local Ollama model."""
    if not retrieved:
        return "No relevant passages were found for that query."

    prompt = build_prompt(query, retrieved)
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1},
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read())
        return result.get("response", "").strip()
    except Exception as e:
        return (
            f"[LLM generation failed: {e}] Is `ollama serve` running and has "
            f"`{OLLAMA_MODEL}` been pulled? Falling back to extractive mode:\n\n"
            + extractive_answer(query, retrieved)
        )


def generate_answer(query: str, retrieved: List[Tuple[Chunk, float]], mode: str = "extractive") -> str:
    if mode == "llm":
        return llm_answer(query, retrieved)
    return extractive_answer(query, retrieved)
