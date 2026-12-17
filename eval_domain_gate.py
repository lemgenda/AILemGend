"""Automated domain-accuracy evaluation gate for AILemGend ONNX GenAI models."""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_utils import format_chatml, load_doc_chunks, retrieve_context

og: Any = importlib.import_module("onnxruntime_genai")

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = (
    ROOT.parent / "LemGendaryModels" / "ai_light_lemgend" / "dist" / "kaggle" / "onnx_genai"
)


@dataclass(frozen=True)
class GateCase:
    """Single domain-accuracy evaluation case."""

    name: str
    prompt: str
    required_any: tuple[str, ...]
    forbidden_any: tuple[str, ...] = ()
    check_python_syntax: bool = False


GATE_CASES: tuple[GateCase, ...] = (
    GateCase(
        name="forex_predictor_arch",
        prompt="What is the LemGendary ForexPredictor architecture?",
        required_any=(
            "tcn",
            "temporal convolutional",
            "cross-timeframe",
            "multi-timeframe",
            "multi-scale",
            "multi-task",
            "time-series",
            "attention",
        ),
        forbidden_any=("multilayerlstm", "nn.lstm"),
        check_python_syntax=True,
    ),
    GateCase(
        name="upn_v2_task",
        prompt="What is UPN v2 used for in LemGendaryModels?",
        required_any=(
            "upscal",
            "super-resolution",
            "super resolution",
            "mobilenet",
            "restoration",
        ),
    ),
    GateCase(
        name="mirnet_exposure_task",
        prompt="What is MIRNet v2 used for in LemGendaryModels?",
        required_any=(
            "exposure",
            "overexposure",
            "dynamic range",
            "lighting",
            "illumination",
            "image restoration",
            "restoration",
        ),
    ),
    GateCase(
        name="lem_env_cli",
        prompt="How do I validate a project in the LemGendary workspace?",
        required_any=("lem-env", "validate"),
    ),
)


def has_repetition_loop(text: str, n: int = 4, threshold: int = 4) -> bool:
    """Return True if any n-gram repeats ``threshold`` or more times."""
    words = re.findall(r"\S+", text.lower())
    if len(words) < n * threshold:
        return False
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    counts = Counter(grams)
    return any(count >= threshold for count in counts.values())


def extract_python_blocks(text: str) -> list[str]:
    """Extract fenced ```python ... ``` code blocks from markdown text."""
    return re.findall(r"```python\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)


def check_python_blocks_valid(text: str) -> tuple[bool, str]:
    """Verify all fenced Python blocks parse cleanly with ``ast.parse``."""
    blocks = extract_python_blocks(text)
    for idx, block in enumerate(blocks, start=1):
        try:
            ast.parse(block)
        except SyntaxError as exc:
            return False, f"block {idx}: {exc.msg} (line {exc.lineno})"
    return True, ""


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    max_tokens: int,
) -> tuple[str, float]:
    """Run greedy/sampled generation with ``onnxruntime_genai`` and return text + latency."""
    t0 = time.perf_counter()
    input_ids = tokenizer.encode(prompt_text)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(input_ids) + max_tokens)
    generator = og.Generator(model, params)
    generator.append_tokens(input_ids)
    stream = tokenizer.create_stream()
    chunks: list[str] = []
    while not generator.is_done():
        generator.generate_next_token()
        new_tok = generator.get_next_tokens()[0]
        chunks.append(stream.decode(new_tok))
    elapsed = time.perf_counter() - t0
    return "".join(chunks).strip(), elapsed


def _evaluate_case(
    case: GateCase,
    model: Any,
    tokenizer: Any,
    chunks: list[tuple[str, set[str], str]],
    max_tokens: int,
) -> bool:
    """Evaluate a single ``GateCase`` and return True if it passed."""
    rag_ctx = retrieve_context(case.prompt, chunks, top_k=3) if chunks else ""
    formatted = format_chatml(case.prompt, [], rag_ctx)
    response, elapsed = generate_response(model, tokenizer, formatted, max_tokens)
    lowered = response.lower()

    reasons: list[str] = []
    if not response:
        reasons.append("empty response")
    if has_repetition_loop(response):
        reasons.append("repetition loop detected")
    if case.required_any and not any(tok in lowered for tok in case.required_any):
        reasons.append(f"missing any of {case.required_any}")
    if case.forbidden_any and any(tok in lowered for tok in case.forbidden_any):
        reasons.append(f"matched forbidden {case.forbidden_any}")
    if case.check_python_syntax:
        ok, err = check_python_blocks_valid(response)
        if not ok:
            reasons.append(f"invalid python syntax ({err})")

    status = "PASS" if not reasons else "FAIL"
    print(f"[{status}] {case.name} ({elapsed:.2f}s)")
    if reasons:
        print(f"       Reasons: {', '.join(reasons)}")
        print(f"       Preview: {response[:240].replace(chr(10), ' ')}")
    return not reasons


def evaluate_model(model_dir: Path, use_rag: bool, max_tokens: int) -> int:
    """Run all ``GATE_CASES`` against ``model_dir`` and return 0 on pass, 1 on fail."""
    if not (model_dir / "genai_config.json").is_file():
        print(f"[FAIL] Missing genai_config.json in {model_dir}", file=sys.stderr)
        return 1

    print(f"[INFO] Loading model from {model_dir} (use_rag={use_rag})...")
    t_load = time.perf_counter()
    model = og.Model(str(model_dir))
    tokenizer = og.Tokenizer(model)
    print(f"[INFO] Model loaded in {time.perf_counter() - t_load:.2f}s")

    chunks = load_doc_chunks() if use_rag else []
    failures = sum(
        0 if _evaluate_case(case, model, tokenizer, chunks, max_tokens) else 1
        for case in GATE_CASES
    )
    print(f"\nSummary: {len(GATE_CASES) - failures}/{len(GATE_CASES)} passed.")
    return 0 if failures == 0 else 1


def main() -> int:
    """CLI entrypoint for domain-accuracy evaluation gate."""
    parser = argparse.ArgumentParser(description="Evaluate AILemGend ONNX GenAI domain accuracy.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--use-rag", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    return evaluate_model(args.model_dir, args.use_rag, args.max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
