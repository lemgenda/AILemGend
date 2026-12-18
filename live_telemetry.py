"""Live ecosystem telemetry fetcher for AILemGend (training jobs + hardware)."""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rag_utils import ECOSYSTEM_JSON, MODELS_DIR

logger = logging.getLogger("ailemgend.telemetry")
_TIMEOUT_SEC = 1.5


def _resolve_service_url(env_var: str, service_key: str) -> str:
    """Resolve a sidecar base URL from environment or ecosystem.json."""
    override = os.environ.get(env_var, "").strip()
    if override:
        return override.rstrip("/")
    if ECOSYSTEM_JSON.is_file():
        try:
            data = json.loads(ECOSYSTEM_JSON.read_text(encoding="utf-8"))
            services = data.get("services", {})
            if isinstance(services, list):
                svc = next(
                    (
                        item
                        for item in services
                        if isinstance(item, dict)
                        and service_key in {item.get("id"), item.get("key"), item.get("name")}
                    ),
                    {},
                )
            elif isinstance(services, dict):
                svc = services.get(service_key, {})
            else:
                svc = {}
            port = svc.get("port") or svc.get("default_port")
            if port:
                return f"http://127.0.0.1:{int(port)}"
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("Failed reading service port for %s: %s", service_key, exc)
    return ""


def _fetch_json(url: str) -> Any | None:
    """Fetch JSON from a local sidecar endpoint with a tight timeout."""
    if not url:
        return None
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=_TIMEOUT_SEC) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        logger.debug("Sidecar telemetry fetch skipped for %s: %s", url, exc)
        return None


def summarize_hardware(hw: Any) -> str:
    """Format a compact one-line hardware summary from Env Manager."""
    if not isinstance(hw, dict):
        return ""
    backend = hw.get("backend") or hw.get("accelerator") or "unknown"
    gpu = hw.get("gpu_name") or hw.get("gpu") or "none"
    vram_total = hw.get("vram_total_gb") or hw.get("vram_gb")
    vram_used = hw.get("vram_used_gb")
    ram_pct = hw.get("ram_percent") or hw.get("memory_percent")
    parts = [f"Backend: {backend}", f"GPU: {gpu}"]
    if vram_total is not None:
        vram_s = f"{vram_used}/{vram_total} GB" if vram_used is not None else f"{vram_total} GB"
        parts.append(f"VRAM: {vram_s}")
    if ram_pct is not None:
        parts.append(f"RAM: {ram_pct}%")
    return "Hardware: " + " | ".join(parts)


def summarize_jobs(payload: Any) -> str:
    """Format active local and cloud training jobs from Training Suite."""
    jobs = payload.get("jobs", payload) if isinstance(payload, dict) else payload
    if not isinstance(jobs, list) or not jobs:
        return "Active Training Jobs: none running."
    lines = ["Active Training Jobs:"]
    for job in jobs[:3]:
        if not isinstance(job, dict):
            continue
        model = job.get("model_key") or job.get("model") or "unknown"
        jtype = job.get("job_type") or job.get("type") or "train"
        status = job.get("status") or "running"
        jid = job.get("job_id") or job.get("id") or ""
        tail = job.get("last_log") or job.get("progress") or ""
        line = f"- {model} ({jtype}, {status}, id={jid})"
        if tail:
            line += f": {str(tail)[:180]}"
        lines.append(line)
    return "\n".join(lines)


def summarize_recent_metrics(active_model: str = "") -> str:
    """Read the last 3 rows of the active (or most recently updated) model's metrics.csv."""
    target: Path | None = None
    if active_model:
        cand = MODELS_DIR / active_model / "metrics.csv"
        if cand.is_file():
            target = cand
    if target is None and MODELS_DIR.is_dir():
        csvs = [p for p in MODELS_DIR.glob("*/metrics.csv") if p.is_file()]
        if csvs:
            target = max(csvs, key=lambda p: p.stat().st_mtime)
    if target is None:
        return ""
    try:
        raw_lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
        lines = [ln.strip() for ln in raw_lines if ln.strip()]
    except OSError:
        return ""
    if len(lines) < 2:
        return ""
    model_name = target.parent.name
    tail = lines[-3:] if len(lines) > 3 else lines[1:]
    return f"Latest Metrics ({model_name}/metrics.csv):\nColumns: {lines[0]}\n" + "\n".join(tail)


def fetch_live_ecosystem_context() -> str:
    """Return a compact [LIVE_ECOSYSTEM_STATE] block for prompt grounding."""
    sections: list[str] = []
    active_model = ""
    env_url = _resolve_service_url("LEM_ENV_MANAGER_URL", "env-manager")
    if env_url:
        hw_summary = summarize_hardware(_fetch_json(f"{env_url}/api/system/hardware"))
        if hw_summary:
            sections.append(hw_summary)

    train_url = _resolve_service_url("LEM_TRAINING_SUITE_URL", "training-suite")
    if train_url:
        jobs = _fetch_json(f"{train_url}/api/jobs?status=running")
        if jobs is not None:
            sections.append(summarize_jobs(jobs))
            job_list = jobs.get("jobs", jobs) if isinstance(jobs, dict) else jobs
            if isinstance(job_list, list) and job_list and isinstance(job_list[0], dict):
                active_model = str(job_list[0].get("model_key") or job_list[0].get("model") or "")

    metrics_summary = summarize_recent_metrics(active_model)
    if metrics_summary:
        sections.append(metrics_summary)

    if not sections:
        return ""
    return "[LIVE_ECOSYSTEM_STATE]\n" + "\n".join(sections)
