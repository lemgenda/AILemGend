"""Shared RAG utilities and ecosystem metadata helpers for AILemGend."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT.parent / "lemgendary-docs" / "MD-Papers"
CAPABILITIES_JSON = ROOT.parent / "lemgendary-docs" / "canonical_capabilities.json"
MODELS_DIR = ROOT.parent / "LemGendaryModels"
ECOSYSTEM_JSON = next(
    ROOT.parent.glob("*/ecosystem/ecosystem.json"),
    ROOT.parent / "ecosystem" / "ecosystem.json",
)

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
        "need", "does", "use", "used", "using", "into", "about", "there", "their",
    }
)


def resolve_kaggle_model_handle() -> str:
    """Resolve the Kaggle Models Hub handle from ecosystem.json or environment."""
    owner = os.environ.get("KAGGLE_USERNAME", "").strip()
    if not owner and ECOSYSTEM_JSON.is_file():
        try:
            data = json.loads(ECOSYSTEM_JSON.read_text(encoding="utf-8"))
            owner = str(
                data.get("kaggle_username")
                or data.get("kaggle", {}).get("username")
                or ""
            ).strip()
        except (OSError, ValueError):
            owner = ""
    slug = "ai-light-lemgend/onnx/genai"
    return f"{owner}/{slug}" if owner else slug


def tokenize_query(text: str) -> set[str]:
    """Extract lowercase alphanumeric keywords for lightweight lexical RAG."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", expanded.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _load_capabilities_chunks() -> list[tuple[str, set[str], str]]:
    """Index ``canonical_capabilities.json`` entries for local RAG."""
    if not CAPABILITIES_JSON.is_file():
        return []
    try:
        caps = json.loads(CAPABILITIES_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[WARN] Failed reading {CAPABILITIES_JSON.name}: {exc}")
        return []
    if not isinstance(caps, dict):
        return []

    chunks: list[tuple[str, set[str], str]] = []
    for key, val in caps.items():
        if isinstance(val, dict) and key == "models":
            for m_key, m_val in val.items():
                raw = json.dumps(m_val, ensure_ascii=False)[:850]
                excerpt = f"Model {m_key}: {raw}"
                tokens = tokenize_query(f"{m_key} {m_key.replace('_', ' ')} {excerpt}")
                chunks.append((f"canonical_capabilities.json#{m_key}", tokens, excerpt))
        else:
            excerpt = f"{key}: {json.dumps(val, ensure_ascii=False)[:850]}"
            chunks.append(
                (f"canonical_capabilities.json#{key}", tokenize_query(excerpt), excerpt)
            )
    return chunks


def load_doc_chunks() -> list[tuple[str, set[str], str]]:
    """Index markdown sections, model READMEs, and canonical_capabilities.json for local RAG."""
    chunks: list[tuple[str, set[str], str]] = []
    if DOCS_DIR.is_dir():
        for md_path in sorted(DOCS_DIR.glob("*.md")):
            text = md_path.read_text(encoding="utf-8", errors="ignore")
            for section in re.split(r"\n(?=## )", text):
                cleaned = section.strip()
                if len(cleaned) < 80 or cleaned.startswith(
                    ("# ", "## Category ", "## Table of Contents")
                ):
                    continue
                excerpt = cleaned[:600]
                chunks.append((md_path.name, tokenize_query(excerpt), excerpt))

    if MODELS_DIR.is_dir():
        for readme_path in sorted(MODELS_DIR.glob("*/README.md")):
            text = readme_path.read_text(encoding="utf-8", errors="ignore").strip()
            if len(text) < 40:
                continue
            model_name = readme_path.parent.name
            excerpt = text[:900]
            tokens = tokenize_query(f"{model_name} {model_name.replace('_', ' ')} {excerpt}")
            chunks.append((f"{model_name}/README.md", tokens, excerpt))

    chunks.extend(_load_capabilities_chunks())
    return chunks


def retrieve_context(
    query: str, chunks: list[tuple[str, set[str], str]], top_k: int = 2
) -> str:
    """Return top-k relevant whitepaper excerpts for ``query``."""
    q_tokens = tokenize_query(query)
    if not q_tokens or not chunks:
        return ""
    wants_summary = query.strip().lower().startswith(("what is", "what does"))
    scored: list[tuple[int, str, str]] = []
    for source, tokens, excerpt in chunks:
        src_tokens = tokenize_query(source.replace("_", " ").replace("-", " "))
        overlap = len(q_tokens & tokens) + 3 * len(q_tokens & src_tokens)
        if overlap > 0:
            if wants_summary and excerpt.startswith("## 1.1 What"):
                overlap += 2
            scored.append((overlap, source, excerpt))
    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return ""
    blocks = [f"[{src}]\n{exc}" for _, src, exc in scored[:top_k]]
    return "\n\n---\n\n".join(blocks)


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


def stream_generate(
    og: Any,
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
) -> Iterator[str]:
    """Yield decoded token chunks from an ONNX GenAI generator."""
    input_tokens = tokenizer.encode(prompt)
    params = og.GeneratorParams(model)
    params.set_search_options(
        max_length=len(input_tokens) + max_new_tokens,
        temperature=0.4,
        top_p=0.9,
        do_sample=True,
    )
    generator = og.Generator(model, params)
    generator.append_tokens(input_tokens)
    stream = tokenizer.create_stream()
    while not generator.is_done():
        generator.generate_next_token()
        yield stream.decode(generator.get_next_tokens()[0])
