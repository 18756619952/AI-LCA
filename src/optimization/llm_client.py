from __future__ import annotations

from contextlib import contextmanager
import json
import multiprocessing as mp
import os
import re
import signal
import threading
from typing import Any

from src.llm.openai_compatible_client import call_openai_compatible_chat


@contextmanager
def _wall_timeout(seconds: int | float | None):
    seconds = int(seconds or 0)
    if seconds <= 0 or not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, seconds)

    def _raise_timeout(signum, frame):  # type: ignore[no-untyped-def]
        raise TimeoutError(f"LLM wall-clock timeout after {seconds}s")

    signal.signal(signal.SIGALRM, _raise_timeout)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer and previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])


def _chat_with_wall_timeout(*, timeout: int, **kwargs: Any) -> Any:
    if os.environ.get("OPTIMIZATION_LLM_USE_SUBPROCESS_TIMEOUT", "0") == "1":
        margin = int(os.environ.get("OPTIMIZATION_LLM_WALL_TIMEOUT_MARGIN", "300"))
        wall_timeout = int(os.environ.get("OPTIMIZATION_LLM_WALL_TIMEOUT", str(max(900, int(timeout) + margin))))
        return _chat_with_process_timeout(timeout=timeout, wall_timeout=wall_timeout, kwargs=kwargs)
    return call_openai_compatible_chat(timeout=timeout, **kwargs)


def call_chat_with_wall_timeout(*, timeout: int, **kwargs: Any) -> Any:
    return _chat_with_wall_timeout(timeout=timeout, **kwargs)


def _chat_worker(queue: Any, *, timeout: int, kwargs: dict[str, Any]) -> None:
    try:
        queue.put(("ok", call_openai_compatible_chat(timeout=timeout, **kwargs)))
    except BaseException as exc:  # pragma: no cover - exercised through parent process
        queue.put(("error", type(exc).__name__, str(exc)))


def _chat_with_process_timeout(*, timeout: int, wall_timeout: int, kwargs: dict[str, Any]) -> Any:
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    queue: Any = ctx.Queue(maxsize=1)
    process = ctx.Process(target=_chat_worker, kwargs={"queue": queue, "timeout": timeout, "kwargs": kwargs})
    process.daemon = True
    process.start()
    process.join(wall_timeout)
    if process.is_alive():
        process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
        raise TimeoutError(f"LLM subprocess wall-clock timeout after {wall_timeout}s")
    if queue.empty():
        raise RuntimeError(f"LLM subprocess exited without a response (exitcode={process.exitcode})")
    status, *payload = queue.get()
    if status == "ok":
        return payload[0]
    error_type = payload[0] if payload else "Exception"
    message = payload[1] if len(payload) > 1 else ""
    raise RuntimeError(f"{error_type}: {message}")


def call_llm_json(
    *,
    system_prompt: str = "Return strict JSON only.",
    user_prompt: str,
    model: str | None = None,
    enable_search: bool = False,
    require_web_sources: bool = False,
    timeout: int = 180,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    search_fallback_error = ""
    search_fallback_required_sources = False
    try:
        raw = _chat_with_wall_timeout(
            messages=messages,
            model=model,
            response_format={"type": "json_object"},
            enable_search=enable_search,
            require_web_sources=require_web_sources,
            return_search_info=require_web_sources,
            timeout=timeout,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        if not enable_search:
            raise
        if require_web_sources and os.environ.get("OPTIMIZATION_STRICT_SOURCE_SEARCH", "0") == "1":
            raise
        search_fallback_error = f"{type(exc).__name__}: {exc}"
        search_fallback_required_sources = bool(require_web_sources)
        raw = _chat_with_wall_timeout(
            messages=messages,
            model=model,
            response_format={"type": "json_object"},
            enable_search=False,
            require_web_sources=False,
            timeout=timeout,
            max_tokens=max_tokens,
        )
    parsed = _parse_json(raw)
    if parsed is not None:
        if search_fallback_error:
            parsed["_search_fallback_error"] = search_fallback_error
            parsed["_search_fallback_required_web_sources"] = search_fallback_required_sources
            parsed["_source_mode"] = parsed.get("_source_mode") or "search_failed_fallback_to_plain_llm_json"
        return parsed
    repair_input = _repair_input(raw)
    repair_timeout = int(os.environ.get("OPTIMIZATION_JSON_REPAIR_TIMEOUT", str(min(int(timeout), 90))))
    repair_max_tokens = int(os.environ.get("OPTIMIZATION_JSON_REPAIR_MAX_TOKENS", str(min(int(max_tokens or 2000), 2000))))
    try:
        repair = _chat_with_wall_timeout(
            messages=[
                {"role": "system", "content": "Repair malformed JSON. Return one strict JSON object only."},
                {"role": "user", "content": repair_input},
            ],
            model=model,
            response_format={"type": "json_object"},
            enable_search=False,
            require_web_sources=False,
            timeout=repair_timeout,
            max_tokens=repair_max_tokens,
        )
    except Exception as exc:
        partial = _parse_truncated_json_prefix(_repair_input(raw))
        if partial is not None:
            partial["_json_prefix_recovery_applied"] = True
            partial["_json_repair_error"] = f"{type(exc).__name__}: {exc}"
            partial["_json_repair_failed_raw_preview"] = _preview(raw)
            return partial
        return {
            "status": "llm_json_error",
            "raw": _preview(raw),
            "repair_error": f"{type(exc).__name__}: {exc}",
        }
    repaired = _parse_json(repair)
    if repaired is None:
        partial = _parse_truncated_json_prefix(_repair_input(raw))
        if partial is None:
            partial = _parse_truncated_json_prefix(_repair_input(repair))
        if partial is not None:
            partial["_json_prefix_recovery_applied"] = True
            partial["_json_repair_failed_raw_preview"] = _preview(raw)
            partial["_json_repair_failed_repair_preview"] = _preview(repair)
            return partial
        return {"status": "llm_json_error", "raw": _preview(raw), "repair_raw": _preview(repair)}
    repaired["_json_repair_applied"] = True
    return repaired


def _parse_json(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        if isinstance(raw.get("json"), dict):
            return dict(raw["json"])
        if "content" in raw:
            parsed = _parse_json(raw.get("content"))
            if parsed is not None:
                parsed["_search_info"] = raw.get("search_info") or {}
                parsed["_source_mode"] = raw.get("source_mode") or (raw.get("search_info") or {}).get("source_mode")
                return parsed
            fallback_text = _dict_response_text(raw)
            if fallback_text and fallback_text != str(raw.get("content") or ""):
                return _parse_json(fallback_text)
            return None
        if "choices" in raw:
            try:
                raw = raw["choices"][0]["message"]["content"]
            except Exception:
                pass
        elif "raw_response" in raw:
            parsed = _parse_json(raw.get("raw_response"))
            if parsed is not None:
                return parsed
        else:
            return raw
    if not isinstance(raw, str):
        raw = str(raw)
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        obj = json.loads(text)
    except Exception:
        obj = _extract_json_object(text)
        if obj is None:
            return None
    return obj if isinstance(obj, dict) else {"data": obj}


def _extract_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    if start < 0:
        return None
    for end in range(len(text) - 1, start, -1):
        if text[end] != "}":
            continue
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
        except Exception:
            continue
        if isinstance(obj, dict):
            return obj
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
        except Exception:
            return None
        return obj if isinstance(obj, dict) else None
    return None


def _parse_truncated_json_prefix(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    start = text.find("{")
    if start < 0:
        return None
    snippet = text[start:]
    scenarios_key = snippet.find('"scenarios"')
    if scenarios_key < 0:
        return None
    array_start = snippet.find("[", scenarios_key)
    if array_start < 0:
        return None
    scenarios = _extract_complete_objects_from_array(snippet[array_start:])
    if not scenarios:
        return None
    reviews: list[dict[str, Any]] = []
    reviews_key = snippet.find('"opportunity_reviews"')
    if 0 <= reviews_key < scenarios_key:
        reviews_start = snippet.find("[", reviews_key)
        if reviews_start >= 0:
            reviews = _extract_complete_objects_from_array(snippet[reviews_start:scenarios_key])
    return {
        "opportunity_reviews": reviews,
        "scenarios": scenarios,
        "status": "partial_json_recovered",
    }


def _extract_complete_objects_from_array(text: str) -> list[dict[str, Any]]:
    array_start = text.find("[")
    if array_start < 0:
        return []
    rows: list[dict[str, Any]] = []
    depth = 0
    obj_start: int | None = None
    in_string = False
    escape = False
    for idx in range(array_start + 1, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "{":
            if depth == 0:
                obj_start = idx
            depth += 1
            continue
        if ch == "}":
            if depth <= 0:
                continue
            depth -= 1
            if depth == 0 and obj_start is not None:
                candidate = text[obj_start : idx + 1]
                try:
                    obj = json.loads(candidate)
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    rows.append(obj)
                obj_start = None
            continue
        if ch == "]" and depth == 0:
            break
    return rows


def _repair_input(raw: Any) -> str:
    if isinstance(raw, dict) and "content" in raw:
        return _dict_response_text(raw)[:20000]
    return str(raw)[:20000]


def _preview(raw: Any) -> str:
    if isinstance(raw, dict) and "content" in raw:
        return _dict_response_text(raw)[:4000]
    return str(raw)[:4000]


def _dict_response_text(raw: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ["content", "text", "error"]:
        value = raw.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    for key in ["raw_response", "raw"]:
        value = raw.get(key)
        if not value:
            continue
        if isinstance(value, str):
            parts.append(value)
        else:
            try:
                parts.append(json.dumps(value, ensure_ascii=False))
            except Exception:
                parts.append(str(value))
    return "\n\n".join(parts)
