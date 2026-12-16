"""Distill grounded ChatML SFT records from ai_helper_lemgend (1.5B) + workspace RAG."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from eval_domain_gate import check_python_blocks_valid, generate_response, has_repetition_loop
from rag_utils import SYSTEM_PROMPT, format_chatml, load_doc_chunks, retrieve_context

og: Any = importlib.import_module("onnxruntime_genai")

ROOT = Path(__file__).resolve().parent
DEFAULT_TEACHER_DIR = (
    ROOT.parent / "LemGendaryModels" / "ai_helper_lemgend" / "dist" / "kaggle" / "onnx_genai"
)
DEFAULT_OUTPUT = ROOT / "distilled_sft.jsonl"

SEED_PROMPTS: tuple[str, ...] = (
    "What is the LemGendary ForexPredictor architecture?",
    "What is UPN v2 used for in LemGendaryModels?",
    "What is MIRNet v2 used for in LemGendaryModels?",
    "How do I validate a project in the LemGendary workspace using lem-env?",
    "How do I launch Kaggle training for a model using lemtrain?",
    "What are the control plane sidecar ports in LemGendary AI Studio?",
    "What is the difference between ai_helper_lemgend and ai_light_lemgend?",
    "How does monotonic ratchet validation work in lemgendary-training-suite?",
)


def distill_dataset(
    teacher_dir: Path,
    output_path: Path,
    max_tokens: int,
) -> int:
    """Generate and filter grounded ChatML SFT records into ``output_path``."""
    if not (teacher_dir / "genai_config.json").is_file():
        print(f"[FAIL] Missing teacher genai_config.json in {teacher_dir}", file=sys.stderr)
        return 1

    model = og.Model(str(teacher_dir))
    tokenizer = og.Tokenizer(model)
    chunks = load_doc_chunks()

    kept = 0
    records: list[dict[str, object]] = []
    for prompt in SEED_PROMPTS:
        rag_ctx = retrieve_context(prompt, chunks, top_k=3)
        formatted = format_chatml(prompt, [], rag_ctx)
        response, _ = generate_response(model, tokenizer, formatted, max_tokens)
        if not response or has_repetition_loop(response):
            print(f"[SKIP] Repetition/empty for: {prompt}")
            continue
        ok, err = check_python_blocks_valid(response)
        if not ok:
            print(f"[SKIP] Invalid Python ({err}) for: {prompt}")
            continue
        records.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ]
            }
        )
        kept += 1
        print(f"[KEEP] {prompt}")

    body = "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records)
    output_path.write_text(
        body + ("\n" if records else ""),
        encoding="utf-8",
    )
    print(f"[DONE] Wrote {kept}/{len(SEED_PROMPTS)} distilled records to {output_path}")
    return 0


def main() -> int:
    """CLI entrypoint for SFT distillation."""
    parser = argparse.ArgumentParser(description="Distill grounded SFT records from 1.5B teacher.")
    parser.add_argument("--teacher-dir", type=Path, default=DEFAULT_TEACHER_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()
    return distill_dataset(args.teacher_dir, args.output, args.max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
