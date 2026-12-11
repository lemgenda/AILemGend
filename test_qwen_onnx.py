"""Interactive Gradio chat testing interface using onnxruntime-genai (INT8 CPU) + RAG."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import gradio as gr

from rag_utils import format_chatml, load_doc_chunks, retrieve_context, stream_generate

og: Any = importlib.import_module("onnxruntime_genai")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = (
    ROOT.parent / "LemGendaryModels" / "ai_helper_lemgend" / "dist" / "kaggle" / "onnx_genai"
)


def load_genai() -> tuple[Any, Any]:
    """Load the onnxruntime-genai model and tokenizer."""
    model = og.Model(str(MODEL_DIR))
    tokenizer = og.Tokenizer(model)
    return model, tokenizer


def main() -> None:
    """Launch the Gradio chat interface."""
    model, tokenizer = load_genai()
    doc_chunks = load_doc_chunks()

    def respond(message: str, history: list[Any]) -> Iterator[str]:
        rag_context = retrieve_context(message, doc_chunks, top_k=2)
        prompt = format_chatml(message, history, rag_context)
        partial = ""
        for chunk in stream_generate(og, model, tokenizer, prompt, max_new_tokens=1024):
            partial += chunk
            yield partial

    gr.ChatInterface(
        fn=respond,
        title="AI Helper LemGend (ONNX Runtime GenAI INT8 + RAG)",
        description="Fine-tuned Qwen2.5-Coder-1.5B INT8 CPU grounded with LemGendary docs RAG.",
    ).launch()


if __name__ == "__main__":
    main()
