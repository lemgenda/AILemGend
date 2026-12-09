"""Interactive Gradio chat testing interface using onnxruntime-genai (INT8 CPU) + RAG."""

from __future__ import annotations

import importlib
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr

og: Any = importlib.import_module("onnxruntime_genai")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = (
    ROOT.parent / "LemGendaryModels" / "ai_helper_lemgend" / "dist" / "kaggle" / "onnx_genai"
)
DOCS_DIR = ROOT.parent / "lemgendary-docs" / "MD-Papers"
SYSTEM_PROMPT = (
    "You are the canonical project technical assistant. Answer strictly "
    "from verified architecture whitepapers, control-plane registries, "
    "and pathology guides. Explicitly state operational limits and never "
    "fabricate unsupported flags, endpoints, or benchmarks."
)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "what",
        "how", "can", "you", "your", "are", "was", "were", "will", "want",
        "need", "does", "use", "using", "into", "about", "there", "their",
    }
)


def _tokenize_query(text: str) -> set[str]:
    """Extract lowercase alphanumeric keywords for lightweight lexical RAG."""
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", text.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def load_doc_chunks() -> list[tuple[str, set[str], str]]:
    """Index markdown sections from ``lemgendary-docs/MD-Papers`` for local RAG."""
    chunks: list[tuple[str, set[str], str]] = []
    if not DOCS_DIR.is_dir():
        return chunks
    for md_path in sorted(DOCS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8", errors="ignore")
        for section in re.split(r"\n(?=## )", text):
            cleaned = section.strip()
            if len(cleaned) < 80:
                continue
            excerpt = cleaned[:900]
            chunks.append((md_path.name, _tokenize_query(excerpt), excerpt))
    return chunks


def retrieve_context(
    query: str, chunks: list[tuple[str, set[str], str]], top_k: int = 2
) -> str:
    """Return top-k relevant whitepaper excerpts for ``query``."""
    q_tokens = _tokenize_query(query)
    if not q_tokens or not chunks:
        return ""
    scored: list[tuple[int, str, str]] = []
    for source, tokens, excerpt in chunks:
        overlap = len(q_tokens & tokens)
        if overlap > 0:
            scored.append((overlap, source, excerpt))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return ""
    blocks = [f"[{src}]\n{exc}" for _, src, exc in scored[:top_k]]
    return "\n\n".join(blocks)


def load_genai() -> tuple[Any, Any]:
    """Load the onnxruntime-genai model and tokenizer."""
    model = og.Model(str(MODEL_DIR))
    tokenizer = og.Tokenizer(model)
    return model, tokenizer


def format_chatml(message: str, history: list[Any], rag_context: str) -> str:
    """Format multi-turn history using Qwen2.5 ChatML tokens and optional RAG context."""
    sys_content = SYSTEM_PROMPT
    if rag_context:
        sys_content = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Use ONLY the following verified LemGendary documentation excerpts "
            f"to answer:\n\n{rag_context}"
        )
    parts = [f"<|im_start|>system\n{sys_content}<|im_end|>\n"]
    for item in history:
        if isinstance(item, dict):
            role = item.get("role", "user")
            content = item.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            user_msg, assistant_msg = item[0], item[1]
            parts.append(f"<|im_start|>user\n{user_msg}<|im_end|>\n")
            if assistant_msg:
                parts.append(f"<|im_start|>assistant\n{assistant_msg}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n")
    return "".join(parts)


def main() -> None:
    """Launch the Gradio chat interface."""
    model, tokenizer = load_genai()
    doc_chunks = load_doc_chunks()

    def respond(message: str, history: list[Any]) -> Iterator[str]:
        rag_context = retrieve_context(message, doc_chunks, top_k=2)
        prompt = format_chatml(message, history, rag_context)
        input_tokens = tokenizer.encode(prompt)
        params = og.GeneratorParams(model)
        params.set_search_options(
            max_length=len(input_tokens) + 1024,
            temperature=0.4,
            top_p=0.9,
            do_sample=True,
        )
        generator = og.Generator(model, params)
        generator.append_tokens(input_tokens)

        stream = tokenizer.create_stream()
        partial = ""
        while not generator.is_done():
            generator.generate_next_token()
            new_token = generator.get_next_tokens()[0]
            partial += stream.decode(new_token)
            yield partial

    gr.ChatInterface(
        fn=respond,
        title="AI Helper LemGend (ONNX Runtime GenAI INT8 + RAG)",
        description="Fine-tuned Qwen2.5-Coder-1.5B INT8 CPU grounded with LemGendary docs RAG.",
    ).launch()


if __name__ == "__main__":
    main()
