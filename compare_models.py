"""Run a single prompt against both ai_light_lemgend and ai_helper_lemgend."""

from __future__ import annotations

import argparse
import importlib
import time
from pathlib import Path
from typing import Any

from live_telemetry import fetch_live_ecosystem_context
from rag_utils import format_chatml, load_doc_chunks, retrieve_context

ROOT = Path(__file__).resolve().parent
MODELS = ("ai_light_lemgend", "ai_helper_lemgend")


def _run_one(model_key: str, prompt_text: str, max_tokens: int) -> tuple[str, float]:
    """Load one ONNX GenAI bundle, generate a reply, and return (reply, seconds)."""
    model_dir = ROOT.parent / "LemGendaryModels" / model_key / "dist" / "kaggle" / "onnx_genai"
    if not (model_dir / "genai_config.json").is_file():
        return f"[MISSING] {model_dir}", 0.0
    og: Any = importlib.import_module("onnxruntime_genai")
    t0 = time.perf_counter()
    model = og.Model(str(model_dir))
    tokenizer = og.Tokenizer(model)
    tokens = tokenizer.encode(prompt_text)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + max_tokens)
    generator = og.Generator(model, params)
    generator.append_tokens(tokens)
    out: list[int] = []
    while not generator.is_done():
        generator.generate_next_token()
        out.append(int(generator.get_next_tokens()[0]))
    elapsed = time.perf_counter() - t0
    return tokenizer.decode(out).strip(), elapsed


def main() -> None:
    """CLI entrypoint for side-by-side 0.5B vs 1.5B prompt evaluation."""
    parser = argparse.ArgumentParser(description="Compare ai_light_lemgend vs ai_helper_lemgend.")
    parser.add_argument("prompt", help="User prompt to test on both models.")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    chunks = load_doc_chunks()
    rag_ctx = retrieve_context(args.prompt, chunks, top_k=2)
    live_ctx = fetch_live_ecosystem_context()
    combined = "\n\n---\n\n".join(p for p in (live_ctx, rag_ctx) if p)
    chatml = format_chatml(args.prompt, [], combined)

    for key in MODELS:
        reply, secs = _run_one(key, chatml, args.max_tokens)
        print(f"\n================ {key} ({secs:.2f}s) ================\n{reply}\n")


if __name__ == "__main__":
    main()
