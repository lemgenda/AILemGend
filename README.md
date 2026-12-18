# AILemGend

Standalone testing interface for `AIHelperLemGend` using `onnxruntime-genai`
(INT8 CPU with native KV cache) and `gradio`.

<!-- markdownlint-disable MD024 -->
## Changelog

### [v0.2.5] - 2026-12-16

#### Features & Architecture

- **[FEAT] Dual-Model Compare Endpoint & CLI**
  (`compare_models.py`, `server.py`)
  - **Mechanism**: Added `compare_models.py` and `POST /api/chat/compare` to
    evaluate a single prompt sequentially on `ai_light_lemgend` (0.5B) and
    `ai_helper_lemgend` (1.5B) with shared live telemetry, user activity, and
    RAG grounding, returning both replies with per-model latency.
  - **Status**: `ACTIVE`

- **[FEAT] User Behavior & Habit Tracker (`behavior_tracker.py`, `server.py`)**
  - **Mechanism**: Added in-memory `BehaviorTracker` with
    `POST /api/telemetry/event` and `GET /api/telemetry/hint` endpoints to
    observe GUI navigation, frequent views, and repeated error/retry patterns,
    injecting `[USER_ACTIVITY_STATE]` into `_GenAiRuntime.generate()`.
  - **Status**: `ACTIVE`

- **[FEAT] Live Local/Cloud Training & Hardware Telemetry Grounding**
  (`live_telemetry.py`, `server.py`)
  - **Mechanism**: Added `fetch_live_ecosystem_context()` in
    `live_telemetry.py` resolving sidecar ports from
    `lemgendary-env-manager/ecosystem/ecosystem.json` (`services` list),
    polling active local/cloud training jobs (`/api/jobs?status=running`) and
    real-time hardware/GPU/VRAM telemetry (`/api/system/hardware`) with a 1.5s
    timeout, enriching with the latest 3 epochs from
    `LemGendaryModels/<model>/metrics.csv` (`summarize_recent_metrics()`), and
    injecting `[LIVE_ECOSYSTEM_STATE]` alongside whitepaper RAG in
    `_GenAiRuntime.generate()`.
  - **Status**: `ACTIVE`

- **[FEAT] Default Sidecar Brain Switched to `ai_light_lemgend` (0.5B)**
  (`server.py`, `rag_utils.py`, `test_qwen_onnx.py`)
  - **Mechanism**: Switched the default ONNX GenAI model resolution, cache
    directory, Kaggle auto-pull handle (`ai-light-lemgend/onnx/genai`), and
    `ChatResponse.model` identifier from `ai_helper_lemgend` to
    `ai_light_lemgend` for fast CPU inference.
  - **Status**: `ACTIVE`

- **[FEAT] RAG Grounding, Domain Gate & SFT Distillation**
  (`rag_utils.py`, `eval_domain_gate.py`, `distill_sft_dataset.py`)
  - **Mechanism**: Extended `load_doc_chunks()` in `rag_utils.py` to index
    `lemgendary-docs/canonical_capabilities.json` and
    `LemGendaryModels/*/README.md` alongside `MD-Papers/*.md`, skip
    header/TOC chunks, split CamelCase tokens in `tokenize_query()`, boost
    `## 1.1 What` plain-English summaries for `"what is"`/`"what does"`
    queries, and boost source-filename lexical matches. Added
    `eval_domain_gate.py` for automated domain-accuracy, repetition-loop, and
    `ast.parse()` Python syntax gating,
    and `distill_sft_dataset.py` to generate grounded ChatML SFT records
    (`distilled_sft.jsonl`, with verified `ForexPredictor`, `UPN v2`, and
    `MIRNet v2` architecture entries) from `ai_helper_lemgend`.
  - **Status**: `ACTIVE`

### [v0.2.4] - 2026-12-11

#### Features & Architecture

- **[FEAT] Sidecar: Canonical Model Resolution & Kaggle Auto-Pull**
  (`server.py`, `.gitignore`)
  - **Mechanism**: Added `resolve_model_dir()`, `pull_model_from_kaggle()`, and
    `ensure_model_available()` in `server.py` with a FastAPI `lifespan` hook
    that checks `LemGendaryModels/ai_helper_lemgend/dist/kaggle/onnx_genai` and
    `lemgendary-ai-helper/ai_lemgend_model/` in priority order and
    automatically pulls `lemtreursi/ai-helper-lemgend/onnx/genai` via
    `kagglehub` into `ai_lemgend_model/` when missing locally. Added
    `ai_lemgend_model/` to `.gitignore`.
  - **Control Planes**: FastAPI sidecar `GET /api/ping`, `GET /api/health`,
    `POST /api/chat`; GUI AI Helper LemGend floating modal
  - **Invariants & Config**: Zero hardcoded absolute paths; supports
    `AILEMGEND_MODEL_DIR` override.
  - **Status**: `ACTIVE`

### [v0.2.3] - 2026-12-10

#### Features & Architecture

- **[FEAT] Dependencies: Remove Optimum-ONNX & Align Venv Pins**
  (`requirements.txt`)
  - **Mechanism**: Uninstalled obsolete `optimum-onnx`, `optimum`, and
    unused `accelerate` from `.venv` (Python 3.12.10); upgraded
    `transformers==5.27.0`, `gradio==6.33.0`, `pillow==13.0.0`, and
    `pylint==4.2.0`, and added `pyproject.toml`.
  - **Control Planes**: CLI `lem-env sync`, `lem-env validate`
  - **Invariants & Config**: Retains Python 3.12.10 for `onnxruntime-genai`
    `cp312` wheel compatibility with `pip check` clean.
  - **Status**: `ACTIVE`

### [v0.2.2] - 2026-12-09

#### Features & Architecture

- **[FEAT] AILemGend: Standalone Git Repo & Ecosystem Export**
  (`build_genai_model.py`)
  - **Mechanism**: Initialized `AILemGend` as a standalone Git repository,
    excluded `.venv/`, `.ailemgend_server/`, `*.log`, and `model_genai/` ONNX
    binaries in `.gitignore`, and pointed `OUT_DIR` to
    `LemGendaryModels/ai_helper_lemgend/dist/model_genai`.
  - **Control Planes**: CLI `python build_genai_model.py`
  - **Invariants & Config**: Registered in `ecosystem/ecosystem.json` with
    `requirements-ailemgend.txt` and `upgrade_order: 5`.
  - **Status**: `ACTIVE`

### [v0.2.1] - 2026-12-04

#### Features & Architecture

- **[FEAT] RAG: Local Whitepaper Context Retrieval** (`test_qwen_onnx.py`)
  - **Mechanism**: Matched the exact SFT training `SYSTEM_PROMPT` from
    `scripts/generate_chatml_dataset.py`, added lightweight lexical RAG over
    `lemgendary-docs/MD-Papers/*.md`, and raised `max_length` to
    `len(input_tokens) + 1024`.
  - **Control Planes**: GUI Gradio chat interface (`test_qwen_onnx.py`)
  - **Invariants & Config**: `top_k=2`, `DOCS_DIR = lemgendary-docs/MD-Papers`.
  - **Status**: `ACTIVE`

### [v0.2.0] - 2026-12-04

#### Features & Architecture

- **[FEAT] Inference: Native ONNX GenAI KV Cache** (`build_genai_model.py`)
  - **Mechanism**: Installed `onnxruntime-genai` in `AILemGend\.venv`, added
    `build_genai_model.py` to build INT8 CPU `model_genai/`, and updated
    `test_qwen_onnx.py` to stream via `og.Model`, `og.Tokenizer`, and
    `og.Generator`.
  - **Control Planes**: CLI `python build_genai_model.py`
  - **Invariants & Config**: `-p int8 -e cpu`
  - **Status**: `ACTIVE`

### [v0.1.0] - 2026-12-04

#### Features & Architecture

- **[FEAT] Bootstrap: Initial Gradio ONNX Interface** (`test_qwen_onnx.py`)
  - **Mechanism**: Created `.venv` with `optimum[onnxruntime]`, `transformers`,
    `gradio`, and `accelerate`, and added initial `test_qwen_onnx.py`.
  - **Control Planes**: GUI Gradio chat interface (`test_qwen_onnx.py`)
  - **Invariants & Config**: None
  - **Status**: `ACTIVE`
