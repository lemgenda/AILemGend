"""FastAPI sidecar entrypoint for AILemGend."""

from __future__ import annotations

import importlib
import logging
import os
import shutil
import sys
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from behavior_tracker import BehaviorTracker
from compare_models import MODELS as COMPARE_MODELS
from compare_models import _run_one as run_compare_model
from live_telemetry import fetch_live_ecosystem_context
from rag_utils import (
    format_chatml,
    load_doc_chunks,
    resolve_kaggle_model_handle,
    retrieve_context,
    stream_generate,
)

logger = logging.getLogger("ailemgend.server")

ROOT = Path(__file__).resolve().parent
WORKSPACE_MODEL_DIR = (
    ROOT.parent / "LemGendaryModels" / "ai_light_lemgend" / "dist" / "kaggle" / "onnx_genai"
)
LOCAL_MODEL_DIR = ROOT / "ai_lemgend_model"
KAGGLE_MODEL_HANDLE = resolve_kaggle_model_handle()


def _appdata_model_dir() -> Path:
    """Return the OS-standard production cache directory for the ONNX GenAI bundle."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "LemGendary" / "models" / "ai_light_lemgend" / "onnx_genai"
    xdg = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return xdg / "lemgendary" / "models" / "ai_light_lemgend" / "onnx_genai"


def resolve_model_dir() -> tuple[Path | None, str]:
    """Resolve the ONNX GenAI model directory in priority order.

    1. ``AILEMGEND_MODEL_DIR`` environment override (server / container / custom)
    2. Sibling workspace ``LemGendaryModels/ai_light_lemgend/dist/kaggle/onnx_genai``
    3. Local helper directory ``lemgendary-ai-helper/ai_lemgend_model``
    4. OS app-data cache (standalone desktop / production install)
    """
    env_override = os.environ.get("AILEMGEND_MODEL_DIR", "").strip()
    if env_override:
        cand = Path(env_override)
        if (cand / "genai_config.json").is_file():
            return cand, "env"

    if (WORKSPACE_MODEL_DIR / "genai_config.json").is_file():
        return WORKSPACE_MODEL_DIR, "workspace"

    if (LOCAL_MODEL_DIR / "genai_config.json").is_file():
        return LOCAL_MODEL_DIR, "local"

    appdata_cand = _appdata_model_dir()
    if (appdata_cand / "genai_config.json").is_file():
        return appdata_cand, "appdata"

    return None, "missing"


def pull_model_from_kaggle(target_dir: Path = LOCAL_MODEL_DIR) -> Path | None:
    """Pull ``KAGGLE_MODEL_HANDLE`` from Kaggle into ``target_dir`` if not present locally."""
    try:
        kagglehub: Any = importlib.import_module("kagglehub")
    except ImportError:
        logger.warning(
            "kagglehub is not installed in lemgendary-ai-helper; cannot auto-pull '%s'.",
            KAGGLE_MODEL_HANDLE,
        )
        return None
    try:
        logger.info("Pulling '%s' from Kaggle into %s...", KAGGLE_MODEL_HANDLE, target_dir)
        downloaded = Path(kagglehub.model_download(KAGGLE_MODEL_HANDLE))
        if not downloaded.is_dir():
            logger.warning("KaggleHub returned non-directory path for '%s'.", KAGGLE_MODEL_HANDLE)
            return None
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(downloaded, target_dir, dirs_exist_ok=True)
        if (target_dir / "genai_config.json").is_file():
            logger.info("Pulled '%s' successfully to %s.", KAGGLE_MODEL_HANDLE, target_dir)
            return target_dir
        logger.warning(
            "Downloaded bundle from '%s' is missing genai_config.json.",
            KAGGLE_MODEL_HANDLE,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Failed pulling '%s' from Kaggle: %s", KAGGLE_MODEL_HANDLE, exc)
    return None


def ensure_model_available() -> tuple[Path | None, str]:
    """Resolve the model directory, pulling from Kaggle to ``LOCAL_MODEL_DIR`` if missing."""
    model_dir, source = resolve_model_dir()
    if model_dir is not None:
        return model_dir, source
    pulled = pull_model_from_kaggle(LOCAL_MODEL_DIR)
    if pulled is not None:
        return pulled, "local"
    return None, "missing"


def _run_generator(
    og: Any,
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
) -> str:
    """Run autoregressive ONNX GenAI token decoding for a formatted prompt."""
    return "".join(stream_generate(og, model, tokenizer, prompt, max_new_tokens)).strip()


class _GenAiRuntime:
    """Thread-safe lazy loader for onnxruntime-genai + local documentation RAG."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._og: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._chunks: list[tuple[str, set[str], str]] | None = None
        self._source: str = "missing"

    def _ensure_loaded(self) -> tuple[Any, Any, Any, list[tuple[str, set[str], str]]]:
        if self._model is not None and self._tokenizer is not None and self._chunks is not None:
            return self._og, self._model, self._tokenizer, self._chunks
        model_dir, source = ensure_model_available()
        if model_dir is None:
            raise FileNotFoundError(
                f"ONNX GenAI model not found in {WORKSPACE_MODEL_DIR} or {LOCAL_MODEL_DIR}, "
                f"and auto-pull of '{KAGGLE_MODEL_HANDLE}' did not succeed."
            )
        og: Any = importlib.import_module("onnxruntime_genai")
        logger.info("Loading ONNX GenAI model from %s (%s)...", model_dir.name, source)
        self._og = og
        self._model = og.Model(str(model_dir))
        self._tokenizer = og.Tokenizer(self._model)
        self._chunks = load_doc_chunks()
        self._source = source
        return self._og, self._model, self._tokenizer, self._chunks

    def is_loaded(self) -> bool:
        """Return whether the ONNX GenAI model is currently loaded in memory."""
        return self._model is not None and self._tokenizer is not None

    def generate(
        self,
        message: str,
        history: list[dict[str, str]],
        max_new_tokens: int = 512,
    ) -> str:
        """Generate a RAG-augmented reply for the given user message and history."""
        with self._lock:
            og, model, tokenizer, chunks = self._ensure_loaded()
            rag_context = retrieve_context(message, chunks, top_k=2)
            live_ctx = fetch_live_ecosystem_context()
            user_ctx = _behavior.format_context()
            user_msg = (
                f"{live_ctx}\n\nAnalyze the live metrics/hardware above and answer: {message}"
                if live_ctx
                else message
            )
            combined_ctx = "\n\n---\n\n".join(p for p in (user_ctx, rag_context) if p)
            prompt = format_chatml(user_msg, history, combined_ctx)
            return _run_generator(og, model, tokenizer, prompt, max_new_tokens)


_runtime = _GenAiRuntime()
_behavior = BehaviorTracker()

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Ensure the ONNX GenAI model is available locally on sidecar startup."""
    threading.Thread(target=ensure_model_available, daemon=True).start()
    yield


app = FastAPI(title="AILemGend Sidecar", version="0.3.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    """Single conversation turn."""

    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    """Request body for POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=16000)
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Response body for POST /api/chat."""

    reply: str
    model: str = "ai_light_lemgend"
    status: str = "ok"


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Return sidecar health status and model availability."""
    model_dir, source = resolve_model_dir()
    return {
        "status": "ok",
        "service": "ailemgend",
        "model_ready": model_dir is not None,
        "model_source": source,
    }


@app.get("/api/ping")
def ping() -> dict[str, str]:
    """Return sidecar liveness status."""
    return {"status": "ok"}


class TelemetryEventRequest(BaseModel):
    """Inbound GUI navigation/action event for behavior tracking."""

    event_type: str = Field(..., min_length=1, max_length=40)
    view: str = ""
    target: str = ""
    detail: str = ""


@app.post("/api/telemetry/event")
def record_telemetry_event(req: TelemetryEventRequest) -> dict[str, Any]:
    """Record a GUI user behavior event and return any proactive hint."""
    _behavior.record(req.event_type, req.view, req.target, req.detail)
    return {"status": "ok", "hint": _behavior.get_proactive_hint()}


@app.get("/api/telemetry/hint")
def get_telemetry_hint() -> dict[str, str | None]:
    """Return a proactive help hint when user struggle patterns are detected."""
    return {"hint": _behavior.get_proactive_hint()}


@app.post("/api/chat/compare")
def chat_compare(req: ChatRequest) -> dict[str, Any]:
    """Run a single prompt against both ai_light_lemgend and ai_helper_lemgend."""
    prompt = req.message.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Message must not be empty.")
    chunks = load_doc_chunks()
    rag_ctx = retrieve_context(prompt, chunks, top_k=2)
    live_ctx = fetch_live_ecosystem_context()
    user_ctx = _behavior.format_context()
    user_msg = (
        f"{live_ctx}\n\nAnalyze the live metrics/hardware above and answer: {prompt}"
        if live_ctx
        else prompt
    )
    combined = "\n\n---\n\n".join(p for p in (user_ctx, rag_ctx) if p)
    chatml = format_chatml(user_msg, [], combined)
    results: dict[str, dict[str, Any]] = {}
    for key in COMPARE_MODELS:
        reply, secs = run_compare_model(key, chatml, 256)
        results[key] = {"reply": reply, "elapsed_s": round(secs, 2)}
    return {"status": "ok", "results": results}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """Process a user prompt via the local ONNX GenAI AILemGend assistant."""
    prompt = req.message.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Message must not be empty.")
    history_dicts = [{"role": m.role, "content": m.content} for m in req.history]
    try:
        reply = _runtime.generate(prompt, history_dicts)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ImportError, OSError, RuntimeError) as exc:
        logger.error("AILemGend generation error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
    return ChatResponse(reply=reply, model="ai_light_lemgend", status="ok")
