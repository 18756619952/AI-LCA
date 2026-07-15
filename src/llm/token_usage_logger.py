"""Lightweight token usage logger for OpenAI-compatible chat calls.

This module is intentionally dependency-light and content-safe: it logs token counts
and metadata, but never logs prompts, completions, or API keys.

It is activated from repository-level sitecustomize.py so subprocesses launched from
this repository automatically inherit the logger.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
import uuid
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

_INSTALLED = False
_ORIGINALS = []


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(x: Any) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None


def _safe_int(x: Any) -> Optional[int]:
    try:
        if x is None or x == "":
            return None
        return int(x)
    except Exception:
        try:
            return int(float(x))
        except Exception:
            return None


def _get_from_obj_or_dict(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_usage(response: Any) -> Dict[str, Any]:
    usage = _get_from_obj_or_dict(response, "usage")
    if usage is None:
        return {
            "usage_available": False,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "reason": "response_has_no_usage_field",
        }

    # OpenAI and compatible APIs can use either completion_tokens or output_tokens.
    prompt_tokens = _get_from_obj_or_dict(usage, "prompt_tokens")
    completion_tokens = _get_from_obj_or_dict(usage, "completion_tokens")
    total_tokens = _get_from_obj_or_dict(usage, "total_tokens")

    if prompt_tokens is None:
        prompt_tokens = _get_from_obj_or_dict(usage, "input_tokens")
    if completion_tokens is None:
        completion_tokens = _get_from_obj_or_dict(usage, "output_tokens")
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = _safe_int(prompt_tokens) + _safe_int(completion_tokens)

    return {
        "usage_available": any(v is not None for v in [prompt_tokens, completion_tokens, total_tokens]),
        "prompt_tokens": _safe_int(prompt_tokens),
        "completion_tokens": _safe_int(completion_tokens),
        "total_tokens": _safe_int(total_tokens),
        "raw_usage_type": type(usage).__name__,
    }


def _arg_value(names: Iterable[str]) -> Optional[str]:
    argv = list(sys.argv or [])
    for i, arg in enumerate(argv):
        for name in names:
            if arg == name and i + 1 < len(argv):
                return argv[i + 1]
            if arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return None


def _read_case_from_config(path: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if not path:
        return None, None
    p = Path(path)
    if not p.exists():
        return None, None
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None, None
    case = None
    run_label = None
    m = re.search(r"(?m)^\s*case_id\s*:\s*['\"]?([^'\"#\n]+)", text)
    if m:
        case = m.group(1).strip()
    m = re.search(r"(?m)^\s*run_label\s*:\s*['\"]?([^'\"#\n]+)", text)
    if m:
        run_label = m.group(1).strip()
    if not case:
        m = re.search(r"--baseline-run-tag\s+([^\s]+)", text)
        if m:
            case = m.group(1).strip().strip("'\"")
    if not run_label:
        m = re.search(r"--run-label\s+([^\s]+)", text)
        if m:
            run_label = m.group(1).strip().strip("'\"")
    return case, run_label


def _detect_case_and_run_label() -> Tuple[str, str]:
    env_case = os.environ.get("LLM_LCA_CASE_ID") or os.environ.get("CASE_ID") or os.environ.get("CASE")
    env_run = os.environ.get("LLM_LCA_RUN_LABEL") or os.environ.get("RUN_LABEL")

    case = env_case or _arg_value(["--baseline-run-tag", "--run-tag", "--tag", "--case-id"])
    run_label = env_run or _arg_value(["--run-label"])

    cfg_case, cfg_run = _read_case_from_config(_arg_value(["--config"]))
    case = case or cfg_case
    run_label = run_label or cfg_run

    # For helper scripts that only pass pipeline dirs, infer case from path.
    if not case:
        for name in ["--pipeline-dir", "--baseline-result", "--mapping", "--sde-targets"]:
            val = _arg_value([name])
            if val:
                m = re.search(r"([A-Za-z0-9_]+)_integrated_v\d+", val)
                if m:
                    case = m.group(1)
                    break
    if not run_label:
        joined = " ".join(sys.argv or [])
        m = re.search(r"integrated_v\d+", joined)
        if m:
            run_label = m.group(0)

    return (case or "unknown_case", run_label or "unknown_run")


def _stage_name() -> str:
    try:
        return Path(sys.argv[0]).name or "unknown_stage"
    except Exception:
        return "unknown_stage"


def _approx_message_stats(messages: Any) -> Dict[str, Any]:
    """Approximate request size without storing text content."""
    count = None
    char_count = None
    try:
        if isinstance(messages, list):
            count = len(messages)
            total = 0
            for msg in messages:
                content = _get_from_obj_or_dict(msg, "content")
                if isinstance(content, str):
                    total += len(content)
                elif isinstance(content, list):
                    for item in content:
                        c = _get_from_obj_or_dict(item, "text") or _get_from_obj_or_dict(item, "content")
                        if isinstance(c, str):
                            total += len(c)
            char_count = total
    except Exception:
        pass
    return {"request_message_count": count, "request_content_chars": char_count}


def _usage_dir() -> Path:
    root = Path(os.environ.get("LLM_LCA_TOKEN_USAGE_DIR", "artifacts/llm_usage"))
    try:
        root.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return root


def _jsonl_path(case_id: str, run_label: str) -> Path:
    safe_case = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id or "unknown_case")
    safe_run = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_label or "unknown_run")
    return _usage_dir() / f"llm_usage_calls_{safe_case}_{safe_run}.jsonl"


def _write_event(event: Dict[str, Any]) -> None:
    try:
        case_id = str(event.get("case_id") or "unknown_case")
        run_label = str(event.get("run_label") or "unknown_run")
        path = _jsonl_path(case_id, run_label)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
    except Exception:
        # Logging must never break LCA execution.
        return


def _build_event(kwargs: Dict[str, Any], response: Any, started: float, error: Optional[BaseException] = None) -> Dict[str, Any]:
    ended = time.time()
    case_id, run_label = _detect_case_and_run_label()
    usage = _extract_usage(response) if error is None else {
        "usage_available": False,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "reason": "call_raised_exception",
    }
    req_stats = _approx_message_stats(kwargs.get("messages"))
    event = {
        "schema_version": "llm_usage_call_v1",
        "event_id": str(uuid.uuid4()),
        "timestamp_utc": _now_iso(),
        "case_id": case_id,
        "run_label": run_label,
        "stage": _stage_name(),
        "pid": os.getpid(),
        "cwd": str(Path.cwd()),
        "model_requested": kwargs.get("model"),
        "model_returned": _get_from_obj_or_dict(response, "model") if response is not None else None,
        "status": "error" if error else "ok",
        "duration_seconds": round(max(0.0, ended - started), 6),
        "stream": bool(kwargs.get("stream", False)),
        "usage_source": "api_response_usage" if usage.get("usage_available") else usage.get("reason"),
        **usage,
        **req_stats,
    }
    if error:
        event["error_type"] = type(error).__name__
        event["error_message"] = str(error)[:500]
    return event


def _wrap_sync_create(original):
    def wrapped(self, *args, **kwargs):
        started = time.time()
        try:
            response = original(self, *args, **kwargs)
            event = _build_event(kwargs, response, started, error=None)
            _write_event(event)
            return response
        except BaseException as exc:
            event = _build_event(kwargs, None, started, error=exc)
            _write_event(event)
            raise
    return wrapped


def _wrap_async_create(original):
    async def wrapped(self, *args, **kwargs):
        started = time.time()
        try:
            response = await original(self, *args, **kwargs)
            event = _build_event(kwargs, response, started, error=None)
            _write_event(event)
            return response
        except BaseException as exc:
            event = _build_event(kwargs, None, started, error=exc)
            _write_event(event)
            raise
    return wrapped


def _try_patch_openai_sdk() -> bool:
    patched = False
    # Newer OpenAI SDK paths.
    targets = [
        ("openai.resources.chat.completions.completions", "Completions", "sync"),
        ("openai.resources.chat.completions.completions", "AsyncCompletions", "async"),
        ("openai.resources.chat.completions", "Completions", "sync"),
        ("openai.resources.chat.completions", "AsyncCompletions", "async"),
    ]
    for module_name, class_name, mode in targets:
        try:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name, None)
            if cls is None:
                continue
            original = getattr(cls, "create", None)
            if original is None or getattr(original, "_llm_lca_usage_wrapped", False):
                continue
            wrapped = _wrap_async_create(original) if mode == "async" else _wrap_sync_create(original)
            setattr(wrapped, "_llm_lca_usage_wrapped", True)
            setattr(cls, "create", wrapped)
            _ORIGINALS.append((cls, "create", original))
            patched = True
        except Exception:
            continue
    return patched


def install_openai_usage_logger() -> None:
    """Install usage logger. Safe to call multiple times."""
    global _INSTALLED
    if _INSTALLED:
        return
    if os.environ.get("LLM_LCA_DISABLE_TOKEN_LOGGER", "").lower() in {"1", "true", "yes"}:
        _INSTALLED = True
        return
    try:
        patched = _try_patch_openai_sdk()
        _INSTALLED = True
        # Record a small activation marker for diagnostics.
        if os.environ.get("LLM_LCA_TOKEN_LOGGER_MARKERS", "0") in {"1", "true", "yes"}:
            case_id, run_label = _detect_case_and_run_label()
            _write_event({
                "schema_version": "llm_usage_logger_activation_v1",
                "event_id": str(uuid.uuid4()),
                "timestamp_utc": _now_iso(),
                "case_id": case_id,
                "run_label": run_label,
                "stage": _stage_name(),
                "pid": os.getpid(),
                "status": "installed" if patched else "installed_no_openai_sdk_target_found_yet",
            })
    except Exception:
        _INSTALLED = True
        # Never fail pipeline because of token logging.
        return


# ---------------------------------------------------------------------
# Direct urllib OpenAI-compatible client hook.
# Added by token usage logger v3.
# ---------------------------------------------------------------------
def log_llm_usage_call(
    *,
    response=None,
    provider=None,
    model=None,
    stage=None,
    case_id=None,
    run_label=None,
    metadata=None,
    error=None,
):
    """
    Write one LLM-call usage event to artifacts/llm_usage.

    This function is intentionally defensive:
    - it never raises to the caller;
    - it writes an event even when response.usage is missing;
    - it does not store prompts or completions.
    """
    try:
        import os
        import json
        import time
        from pathlib import Path

        def safe(v):
            if v is None:
                return None
            try:
                return int(v)
            except Exception:
                return None

        def get(obj, key):
            if obj is None:
                return None
            if isinstance(obj, dict):
                return obj.get(key)
            return getattr(obj, key, None)

        response = response or {}
        usage = get(response, "usage")
        usage_available = usage is not None

        prompt_tokens = get(usage, "prompt_tokens")
        completion_tokens = get(usage, "completion_tokens")
        total_tokens = get(usage, "total_tokens")

        if prompt_tokens is None:
            prompt_tokens = get(usage, "input_tokens")
        if completion_tokens is None:
            completion_tokens = get(usage, "output_tokens")
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = safe(prompt_tokens) + safe(completion_tokens)

        case_id = case_id or os.environ.get("LLM_LCA_CASE_ID") or os.environ.get("CASE_ID") or "unknown_case"
        run_label = run_label or os.environ.get("LLM_LCA_RUN_LABEL") or os.environ.get("RUN_LABEL") or "integrated"

        def slug(x):
            x = str(x or "unknown")
            return "".join(c if c.isalnum() or c in "._-" else "_" for c in x)

        outdir = Path(os.environ.get("LLM_LCA_TOKEN_USAGE_DIR", "artifacts/llm_usage"))
        outdir.mkdir(parents=True, exist_ok=True)
        out = outdir / f"llm_usage_calls_{slug(case_id)}_{slug(run_label)}.jsonl"

        event = {
            "schema_version": "llm_usage_call_v1",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "case_id": case_id,
            "run_label": run_label,
            "stage": stage or "unknown",
            "provider": provider,
            "model": model,
            "usage_available": bool(usage_available),
            "usage_source": "api_response_usage" if usage_available else "response_has_no_usage_field",
            "prompt_tokens": safe(prompt_tokens),
            "completion_tokens": safe(completion_tokens),
            "total_tokens": safe(total_tokens),
            "error": str(error) if error else None,
            "metadata": metadata or {},
        }

        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    except Exception:
        # Token accounting must never break LLM execution.
        pass
