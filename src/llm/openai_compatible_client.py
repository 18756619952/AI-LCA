from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Any

try:
    from src.llm.token_usage_logger import log_llm_usage_call
except Exception:  # token logging must never break LLM calls
    log_llm_usage_call = None

try:
    from src.llm.model_profiles import apply_llm_model_profile
except Exception:  # profile support must never break basic env-based use
    apply_llm_model_profile = None

try:
    from src.runtime_settings import FORMAL_BASE_URL, FORMAL_MODEL
except Exception:  # keep this low-level client importable in isolation
    FORMAL_BASE_URL = "https://api.deepseek.com"
    FORMAL_MODEL = "deepseek-v4-pro"


@dataclass
class LLMConfig:
    provider: str
    api_key: str | None
    base_url: str | None
    model: str | None
    timeout_seconds: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 3500
    max_retries: int = 2
    retry_backoff_seconds: float = 1.5
    source: str = "environment"
    usable: bool = False
    missing: list[str] | None = None
    environment_flags: dict[str, bool] | None = None


def _env_bool(name: str) -> bool:
    return bool(os.environ.get(name))


def _clean_base_url(value: str | None) -> str | None:
    if not value:
        return None
    return value.rstrip("/")


def _env_optional_bool(name: str) -> bool | None:
    val = os.environ.get(name)
    if val is None or str(val).strip() == "":
        return None
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_first(*names: str, default: str | None = None) -> str | None:
    for name in names:
        val = os.environ.get(name)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return default


def _deepseek_thinking_type_from_env() -> str | None:
    explicit = _env_first("DEEPSEEK_THINKING", "LLM_DEEPSEEK_THINKING")
    if explicit is not None:
        value = explicit.strip().lower()
        if value in {"enabled", "enable", "on", "1", "true", "yes", "y"}:
            return "enabled"
        if value in {"disabled", "disable", "off", "0", "false", "no", "n"}:
            return "disabled"

    enable_thinking = _env_optional_bool("OPENAI_ENABLE_THINKING")
    if enable_thinking is None:
        enable_thinking = _env_optional_bool("LLM_ENABLE_THINKING")
    if enable_thinking is None:
        enable_thinking = _env_optional_bool("DASHSCOPE_ENABLE_THINKING")
    if enable_thinking is not None:
        return "enabled" if enable_thinking else "disabled"

    # DeepSeek defaults thinking to enabled. For this repo's automated JSON
    # mapping/optimization calls, keep the default explicit and cheap unless a
    # caller opts into reasoning with DEEPSEEK_THINKING=enabled.
    return _env_first("LLM_DEEPSEEK_DEFAULT_THINKING", default="disabled")


def openai_compatible_extra_payload_from_env(
    *,
    base_url: str | None = None,
    model: str | None = None,
    config: Any = None,
) -> dict[str, Any]:
    """Provider-specific OpenAI-compatible request fields controlled by env.

    DashScope Qwen thinking models accept `enable_thinking=false` in the
    OpenAI-compatible chat/completions body. Keep this opt-in so non-Qwen
    providers are not affected unless the user explicitly asks for it.
    """
    extra: dict[str, Any] = {}

    if "deepseek" in _provider_text(base_url, model, config):
        thinking_type = _deepseek_thinking_type_from_env()
        if thinking_type in {"enabled", "disabled"}:
            extra["thinking"] = {"type": thinking_type}
        if thinking_type == "enabled":
            effort = _env_first("DEEPSEEK_REASONING_EFFORT", "OPENAI_REASONING_EFFORT", "LLM_REASONING_EFFORT")
            if effort:
                extra["reasoning_effort"] = effort
        return extra

    if _provider_is_dashscope_like(base_url, model, config):
        enable_thinking = _env_optional_bool("OPENAI_ENABLE_THINKING")
        if enable_thinking is None:
            enable_thinking = _env_optional_bool("DASHSCOPE_ENABLE_THINKING")
        if enable_thinking is None:
            enable_thinking = _env_optional_bool("LLM_ENABLE_THINKING")
        if enable_thinking is not None:
            extra["enable_thinking"] = enable_thinking
    return extra


def _openai_compatible_extra_payload_from_env(
    *,
    base_url: str | None = None,
    model: str | None = None,
    config: Any = None,
) -> dict[str, Any]:
    return openai_compatible_extra_payload_from_env(
        base_url=base_url,
        model=model,
        config=config,
    )


def _provider_text(base_url: str | None = None, model: str | None = None, config: Any = None) -> str:
    base = (
        base_url
        or (getattr(config, "base_url", None) if config is not None else None)
        or (config.get("base_url") if isinstance(config, dict) else None)
        or os.getenv("OPENAI_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or os.getenv("DASHSCOPE_BASE_URL")
        or ""
    )
    model_name = (
        model
        or (getattr(config, "model", None) if config is not None else None)
        or (config.get("model") if isinstance(config, dict) else None)
        or os.getenv("OPENAI_MODEL")
        or os.getenv("LLM_MODEL")
        or os.getenv("DASHSCOPE_MODEL")
        or ""
    )
    provider = (
        (getattr(config, "provider", None) if config is not None else None)
        or (config.get("provider") if isinstance(config, dict) else None)
        or ""
    )
    return " ".join([str(base), str(model_name), str(provider)]).lower()


def _provider_is_dashscope_like(base_url: str | None = None, model: str | None = None, config: Any = None) -> bool:
    text = _provider_text(base_url, model, config)
    if "deepseek" in text:
        return False
    return any(marker in text for marker in [
        "dashscope",
        "aliyuncs.com",
        "qwen",
        "tongyi",
    ])


def _provider_is_runapi_like(base_url: str | None = None, model: str | None = None, config: Any = None) -> bool:
    text = _provider_text(base_url, model, config)
    return "runapi.co" in text or " runapi " in f" {text} "


def llm_provider_capabilities(
    *,
    base_url: str | None = None,
    model: str | None = None,
    config: Any = None,
) -> dict[str, Any]:
    """Return provider capabilities for this repo's OpenAI-compatible chat path.

    The `enable_search/search_options` fields used here are provider extensions,
    not standard OpenAI-compatible Chat Completions parameters. Keep them on only
    for providers known to accept them, with env overrides for future gateways.
    """
    text = _provider_text(base_url, model, config)
    is_deepseek = "deepseek" in text
    is_dashscope = _provider_is_dashscope_like(base_url, model, config)
    is_runapi = _provider_is_runapi_like(base_url, model, config)

    openai_compatible_search = is_dashscope and not is_deepseek
    dashscope_native_sources = is_dashscope and not is_deepseek
    openai_web_search_preview = is_runapi
    # DeepSeek does not support the DashScope/OpenAI-compatible `enable_search`
    # field used elsewhere in this repository. When search is requested for a
    # DeepSeek model, route source-bearing calls through the Anthropic-compatible
    # Messages endpoint with the server-side web_search tool.
    deepseek_anthropic_search = bool(is_deepseek)

    deepseek_search_override = _env_optional_bool("LLM_PROVIDER_DEEPSEEK_ANTHROPIC_SEARCH")
    if is_deepseek and deepseek_search_override is not None:
        deepseek_anthropic_search = deepseek_search_override

    explicit_search_mode = _env_first("LLM_PROVIDER_SEARCH_MODE", default="")
    if is_deepseek and explicit_search_mode == "deepseek_anthropic_web_search":
        deepseek_anthropic_search = True

    native_search_sources = dashscope_native_sources or deepseek_anthropic_search or openai_web_search_preview

    override_chat = _env_optional_bool("LLM_PROVIDER_OPENAI_COMPAT_SEARCH")
    if override_chat is not None:
        openai_compatible_search = override_chat
    override_sources = _env_optional_bool("LLM_PROVIDER_NATIVE_SEARCH_SOURCES")
    if override_sources is not None:
        native_search_sources = override_sources
    override_preview = _env_optional_bool("LLM_PROVIDER_OPENAI_WEB_SEARCH_PREVIEW")
    if override_preview is not None:
        openai_web_search_preview = override_preview
        native_search_sources = dashscope_native_sources or deepseek_anthropic_search or openai_web_search_preview

    if deepseek_anthropic_search:
        search_mode = "deepseek_anthropic_web_search"
    elif openai_web_search_preview and native_search_sources:
        search_mode = "openai_compat_web_search_preview"
    elif dashscope_native_sources and native_search_sources:
        search_mode = "dashscope_native_generation"
    else:
        search_mode = "provider_no_native_search"

    return {
        "provider_text": text,
        "is_deepseek": is_deepseek,
        "is_dashscope_like": is_dashscope,
        "openai_compatible_search": openai_compatible_search,
        "native_search_sources": native_search_sources,
        "deepseek_anthropic_search": deepseek_anthropic_search,
        "openai_web_search_preview": openai_web_search_preview,
        "search_mode": search_mode,
    }


def redact_config(config: LLMConfig | dict[str, Any]) -> dict[str, Any]:
    if isinstance(config, LLMConfig):
        data = asdict(config)
    else:
        data = dict(config)

    if data.get("api_key"):
        data["api_key"] = "***redacted***"

    return data


def detect_openai_compatible_config() -> LLMConfig:
    """
    Shared OpenAI-compatible LLM config resolver.

    Priority:
      1. OPENAI_API_KEY + OPENAI_BASE_URL + OPENAI_MODEL
      2. DASHSCOPE_API_KEY + DashScope compatible-mode endpoint
      3. LLM_API_KEY + LLM_BASE_URL + LLM_MODEL

    This is intentionally shared by semantic planner, mapping reviewer,
    optimization generator, and future LLM-based modules.
    """
    if apply_llm_model_profile is not None:
        try:
            apply_llm_model_profile(force=True)
        except Exception:
            pass

    openai_key = os.environ.get("OPENAI_API_KEY")
    dashscope_key = os.environ.get("DASHSCOPE_API_KEY")
    generic_key = os.environ.get("LLM_API_KEY")

    openai_base = os.environ.get("OPENAI_BASE_URL")
    dashscope_base = os.environ.get("DASHSCOPE_BASE_URL")
    generic_base = os.environ.get("LLM_BASE_URL")

    openai_model = os.environ.get("OPENAI_MODEL")
    dashscope_model = os.environ.get("DASHSCOPE_MODEL")
    generic_model = os.environ.get("LLM_MODEL")

    provider = "none"
    api_key = None
    base_url = None
    model = None

    if openai_key:
        provider = "openai_compatible_openai_env"
        api_key = openai_key
        base_url = openai_base or generic_base or "https://api.openai.com/v1"
        model = openai_model or generic_model or "gpt-4o-mini"

    elif dashscope_key:
        provider = "openai_compatible_deepseek_env"
        api_key = dashscope_key
        base_url = (
            dashscope_base
            or openai_base
            or generic_base
            or FORMAL_BASE_URL
        )
        model = dashscope_model or openai_model or generic_model or FORMAL_MODEL

    elif generic_key:
        provider = "openai_compatible_generic_env"
        api_key = generic_key
        base_url = generic_base or openai_base or dashscope_base
        model = generic_model or openai_model or dashscope_model

    env_flags = {
        "OPENAI_API_KEY": _env_bool("OPENAI_API_KEY"),
        "OPENAI_BASE_URL": _env_bool("OPENAI_BASE_URL"),
        "OPENAI_MODEL": _env_bool("OPENAI_MODEL"),
        "DASHSCOPE_API_KEY": _env_bool("DASHSCOPE_API_KEY"),
        "DASHSCOPE_BASE_URL": _env_bool("DASHSCOPE_BASE_URL"),
        "DASHSCOPE_MODEL": _env_bool("DASHSCOPE_MODEL"),
        "LLM_API_KEY": _env_bool("LLM_API_KEY"),
        "LLM_BASE_URL": _env_bool("LLM_BASE_URL"),
        "LLM_MODEL": _env_bool("LLM_MODEL"),
    }

    missing: list[str] = []
    if not api_key:
        missing.append("api_key")
    if not base_url:
        missing.append("base_url")
    if not model:
        missing.append("model")

    provider_hint = f"{base_url or ''} {model or ''} {os.environ.get('LLM_ACTIVE_MODEL_PROFILE', '')}".lower()
    if "deepseek" in provider_hint:
        provider = "openai_compatible_deepseek_env"
    elif any(marker in provider_hint for marker in ["dashscope", "aliyuncs.com", "qwen", "tongyi"]):
        provider = "openai_compatible_dashscope_env"

    return LLMConfig(
        provider=provider,
        api_key=api_key,
        base_url=_clean_base_url(base_url),
        model=model,
        timeout_seconds=float(os.environ.get("LLM_TIMEOUT_SECONDS", "60")),
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0")),
        max_tokens=int(os.environ.get("LLM_MAX_TOKENS", "3500")),
        max_retries=int(os.environ.get("LLM_MAX_RETRIES", "2")),
        retry_backoff_seconds=float(os.environ.get("LLM_RETRY_BACKOFF_SECONDS", "1.5")),
        source="environment",
        usable=not missing,
        missing=missing,
        environment_flags=env_flags,
    )


def extract_json_object(text: str) -> dict[str, Any] | None:
    """
    Extract a JSON object from an LLM response.

    Handles:
      - pure JSON
      - markdown fenced JSON
      - short prose before/after JSON
    """
    if not text:
        return None

    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except Exception:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start >= 0 and end > start:
        candidate = cleaned[start : end + 1]
        try:
            data = json.loads(candidate)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    return None



def _infer_llm_stage_from_argv() -> str:
    """Best-effort stage label for token accounting."""
    import sys
    argv = " ".join(sys.argv)
    script = Path(sys.argv[0]).name if sys.argv else "unknown"

    stage_patterns = [
        ("interpret_raw_lci.py", "interpret_raw_lci"),
        ("supply_mode_planner.py", "supply_mode_planner"),
        ("llm_selector_mapping.py", "llm_selector_mapping"),
        ("build_llm_optimization_strategy_plan.py", "optimization_strategy_planning"),
        ("run_sde_targets_from_strategy_plan.py", "sde_provider_review"),
        ("run_substitution_decision_engine.py", "substitution_decision_engine"),
    ]

    for key, label in stage_patterns:
        if key in argv:
            return label

    return script.replace(".py", "") or "unknown"


def _infer_case_and_run_from_env_or_argv() -> tuple[str | None, str | None]:
    """Best-effort case_id/run_label detection for token accounting."""
    import sys
    argv = sys.argv[:]

    case_id = (
        os.environ.get("LLM_LCA_CASE_ID")
        or os.environ.get("CASE_ID")
        or os.environ.get("RUN_TAG")
        or os.environ.get("BASELINE_RUN_TAG")
    )
    run_label = (
        os.environ.get("LLM_LCA_RUN_LABEL")
        or os.environ.get("RUN_LABEL")
        or "integrated"
    )

    for i, a in enumerate(argv):
        if a in {"--baseline-run-tag", "--run-tag", "--tag", "--case-id"} and i + 1 < len(argv):
            case_id = argv[i + 1]
        elif a.startswith("--baseline-run-tag="):
            case_id = a.split("=", 1)[1]
        elif a.startswith("--run-tag="):
            case_id = a.split("=", 1)[1]
        elif a.startswith("--tag="):
            case_id = a.split("=", 1)[1]
        elif a.startswith("--case-id="):
            case_id = a.split("=", 1)[1]
        elif a == "--run-label" and i + 1 < len(argv):
            run_label = argv[i + 1]
        elif a.startswith("--run-label="):
            run_label = a.split("=", 1)[1]

    # Some scripts only expose case_id inside artifact paths.
    if not case_id:
        joined = " ".join(argv)
        m = re.search(r"([A-Za-z0-9]+(?:_[A-Za-z0-9]+){2,})_integrated", joined)
        if m:
            case_id = m.group(1)

    return case_id, run_label


def _log_direct_http_usage(
    *,
    response=None,
    provider=None,
    model=None,
    client: str,
    endpoint: str,
    metadata: dict[str, Any] | None = None,
    error: BaseException | str | None = None,
) -> None:
    if log_llm_usage_call is None:
        return
    try:
        case_id, run_label = _infer_case_and_run_from_env_or_argv()
        log_llm_usage_call(
            response=response,
            provider=provider,
            model=model,
            stage=_infer_llm_stage_from_argv(),
            case_id=case_id,
            run_label=run_label,
            metadata={
                "client": client,
                "endpoint": endpoint,
                **(metadata or {}),
            },
            error=error,
        )
    except Exception:
        pass


def call_openai_compatible_chat(
    *,
    messages: list[dict[str, str]],
    config: LLMConfig | None = None,
    response_format_json: bool = False,
    extra_payload: dict[str, Any] | None = None,
    required_json_keys: list[str] | None = None,
) -> dict[str, Any]:
    """
    Shared OpenAI-compatible chat caller.

    Returns:
      {
        ok: bool,
        content: str | None,
        json: dict | None,
        error: str | None,
        elapsed_seconds: float,
        config: redacted config
      }
    """
    config = config or detect_openai_compatible_config()

    if not config.usable:
        return {
            "ok": False,
            "content": None,
            "json": None,
            "error": f"LLM config incomplete: missing {config.missing}",
            "elapsed_seconds": 0.0,
            "config": redact_config(config),
        }

    payload: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }

    if response_format_json:
        payload["response_format"] = {"type": "json_object"}

    payload.update(_openai_compatible_extra_payload_from_env(config=config))

    if extra_payload:
        payload.update(extra_payload)

    url = f"{config.base_url}/chat/completions"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {config.api_key}",
    }

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")

    start = time.time()
    max_retries = max(0, int(getattr(config, "max_retries", 2) or 0))
    backoff = float(getattr(config, "retry_backoff_seconds", 1.5) or 1.5)
    last_error: str | None = None

    for attempt in range(max_retries + 1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=config.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)

            content = (
                parsed.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )

            # Token accounting for direct urllib-based OpenAI-compatible calls.
            # This must never affect model execution.
            try:
                if log_llm_usage_call is not None:
                    case_id, run_label = _infer_case_and_run_from_env_or_argv()
                    log_llm_usage_call(
                        response=parsed,
                        provider=getattr(config, "provider", None),
                        model=getattr(config, "model", None),
                        stage=_infer_llm_stage_from_argv(),
                        case_id=case_id,
                        run_label=run_label,
                        metadata={
                            "client": "src.llm.openai_compatible_client",
                            "url": url,
                            "response_format_json": bool(response_format_json),
                            "required_json_keys": required_json_keys or [],
                            "attempt": attempt,
                        },
                    )
            except Exception:
                pass
            json_obj = extract_json_object(content)
            missing_required = []
            if required_json_keys:
                if not isinstance(json_obj, dict):
                    missing_required = list(required_json_keys)
                else:
                    missing_required = [k for k in required_json_keys if k not in json_obj]
            if missing_required:
                last_error = f"LLM JSON response missing required keys: {missing_required}"
                if attempt < max_retries:
                    time.sleep(backoff * (attempt + 1))
                    continue
                return {
                    "ok": False,
                    "content": content,
                    "json": json_obj,
                    "raw_response": parsed,
                    "error": last_error,
                    "elapsed_seconds": time.time() - start,
                    "attempts": attempt + 1,
                    "config": redact_config(config),
                }

            return {
                "ok": True,
                "content": content,
                "json": json_obj,
                "raw_response": parsed,
                "error": None,
                "elapsed_seconds": time.time() - start,
                "attempts": attempt + 1,
                "config": redact_config(config),
            }

        except urllib.error.HTTPError as e:
            try:
                error_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                error_body = ""
            last_error = f"HTTPError {e.code}: {error_body[:1500]}"
            if e.code not in {429, 500, 502, 503, 504} or attempt >= max_retries:
                break
            time.sleep(backoff * (attempt + 1))

        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            if attempt >= max_retries:
                break
            time.sleep(backoff * (attempt + 1))

    return {
        "ok": False,
        "content": None,
        "json": None,
        "raw_response": None,
        "error": last_error or "unknown LLM call failure",
        "elapsed_seconds": time.time() - start,
        "attempts": max_retries + 1,
        "config": redact_config(config),
    }


def llm_diagnostic() -> dict[str, Any]:
    config = detect_openai_compatible_config()
    return {
        "config": redact_config(config),
        "usable": config.usable,
        "missing": config.missing,
        "provider": config.provider,
        "model": config.model,
        "base_url": config.base_url,
        "environment_flags": config.environment_flags,
    }

# === UNIFIED_LLM_WEB_SEARCH_PATCH_V1 BEGIN ===
# Purpose:
#   1) Keep the existing main LLM client as the single project-level LLM outlet.
#   2) Add optional DashScope/OpenAI-compatible web-search pass-through:
#        enable_search + search_options
#   3) Preserve the original implementation when search/extra options are not requested.

try:
    _UNIFIED_PATCH_ORIGINAL_CALL_OPENAI_COMPATIBLE_CHAT = call_openai_compatible_chat
except NameError:  # pragma: no cover
    _UNIFIED_PATCH_ORIGINAL_CALL_OPENAI_COMPATIBLE_CHAT = None


def _unified_patch_env_bool(name, default=False):
    import os
    val = os.getenv(name)
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _unified_patch_env_first(*names, default=None):
    import os
    for name in names:
        val = os.getenv(name)
        if val not in (None, ""):
            return val
    return default


def _unified_patch_get_config_value(config, *names, default=None):
    if config is None:
        return default
    for name in names:
        if hasattr(config, name):
            val = getattr(config, name)
            if val not in (None, ""):
                return val
        if isinstance(config, dict) and config.get(name) not in (None, ""):
            return config.get(name)
    return default


def _unified_patch_json_extract_content(data):
    if isinstance(data, str):
        return data

    # OpenAI-compatible Chat Completions shape
    try:
        msg = data["choices"][0].get("message", {})
        content = msg.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(item.get("text") or item.get("content") or "")
                else:
                    parts.append(str(item))
            return "\n".join([p for p in parts if p])
    except Exception:
        pass

    # OpenAI Responses-style shape returned by some OpenAI-compatible gateways
    # (for example RunAPI when `tools=[{"type":"web_search_preview"}]` is used
    # on the chat/completions endpoint).
    try:
        output = data.get("output", [])
        final_parts = []
        other_parts = []
        for block in output:
            if not isinstance(block, dict) or block.get("type") != "message":
                continue
            target = final_parts if str(block.get("phase") or "") == "final_answer" else other_parts
            for item in block.get("content") or []:
                if not isinstance(item, dict):
                    continue
                text = item.get("text") or item.get("content") or ""
                if text:
                    target.append(str(text))
        if final_parts:
            return "\n\n".join(final_parts)
        if other_parts:
            return "\n\n".join(other_parts)
    except Exception:
        pass

    # DashScope native-ish fallback shape
    try:
        msg = data["output"]["choices"][0].get("message", {})
        content = msg.get("content", "")
        if isinstance(content, str):
            return content
    except Exception:
        pass

    return ""


def _unified_patch_call_original(func, messages, args, kwargs):
    import inspect

    if func is None:
        raise TypeError("No original call_openai_compatible_chat implementation exists.")

    sig = inspect.signature(func)
    params = sig.parameters
    accepts_var_kw = any(p.kind == p.VAR_KEYWORD for p in params.values())

    call_kwargs = {}
    for k, v in kwargs.items():
        if v is None:
            continue
        if accepts_var_kw or k in params:
            call_kwargs[k] = v

    return func(messages=messages, *args, **call_kwargs)


def call_openai_compatible_chat(messages=None, *args, **kwargs):
    """
    Unified project-level LLM call.

    Backward compatible behavior:
      - If no web-search / response_format / extra_body / return_raw is requested,
        delegate to the original implementation.
      - If search or extra OpenAI-compatible fields are requested, use the unified
        direct HTTP path so all modules can share the same web-search behavior.

    Environment controls:
      LLM_ENABLE_SEARCH=1
      DASHSCOPE_ENABLE_SEARCH=1
      LLM_WEB_SEARCH=1

      LLM_SEARCH_FORCED=1
      LLM_SEARCH_STRATEGY=max
      LLM_SEARCH_ENABLE_SOURCE=1
      LLM_SEARCH_PREPEND_RESULT=1

    Typical DashScope config:
      export DASHSCOPE_API_KEY=...
      export OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
      export OPENAI_MODEL=qwen3-max
    """
    import json
    import os
    import urllib.request
    import urllib.error

    if apply_llm_model_profile is not None:
        try:
            apply_llm_model_profile(force=True)
        except Exception:
            pass

    if messages is None and args:
        messages = args[0]
        args = args[1:]

    config = kwargs.pop("config", None)
    model = kwargs.pop("model", None)
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    timeout = kwargs.pop("timeout", None)
    response_format = kwargs.pop("response_format", None)
    enable_search = kwargs.pop("enable_search", None)
    search_options = kwargs.pop("search_options", None)
    extra_body = kwargs.pop("extra_body", None)
    return_raw = kwargs.pop("return_raw", False)

    env_search = (
        _unified_patch_env_bool("LLM_ENABLE_SEARCH", False)
        or _unified_patch_env_bool("DASHSCOPE_ENABLE_SEARCH", False)
        or _unified_patch_env_bool("LLM_WEB_SEARCH", False)
    )
    want_search = env_search if enable_search is None else bool(enable_search)

    # Preserve the original behavior unless the caller explicitly needs the enhanced HTTP path.
    want_enhanced_http = bool(want_search or response_format is not None or extra_body is not None or return_raw)

    if not want_enhanced_http and _UNIFIED_PATCH_ORIGINAL_CALL_OPENAI_COMPATIBLE_CHAT is not None:
        original_kwargs = dict(kwargs)
        original_kwargs.update({
            "config": config,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": timeout,
        })
        return _unified_patch_call_original(
            _UNIFIED_PATCH_ORIGINAL_CALL_OPENAI_COMPATIBLE_CHAT,
            messages,
            args,
            original_kwargs,
        )

    if config is None:
        try:
            config = detect_openai_compatible_config()
        except Exception:
            config = None

    api_key = (
        _unified_patch_get_config_value(config, "api_key", "key")
        or _unified_patch_env_first("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")
    )
    base_url = (
        _unified_patch_get_config_value(config, "base_url", "api_base", "base")
        or _unified_patch_env_first("OPENAI_BASE_URL", "LLM_BASE_URL", "DASHSCOPE_BASE_URL")
    )
    model = (
        model
        or _unified_patch_get_config_value(config, "model", "model_name")
        or _unified_patch_env_first("OPENAI_MODEL", "LLM_MODEL", "DASHSCOPE_MODEL", default=FORMAL_MODEL)
    )
    provider_capabilities = llm_provider_capabilities(
        base_url=base_url,
        model=model,
        config=config,
    )
    search_requested = bool(want_search)
    if want_search and not provider_capabilities.get("openai_compatible_search") and provider_capabilities.get("search_mode") != "openai_compat_web_search_preview":
        want_search = False
        search_options = None

    if not api_key:
        raise RuntimeError(
            "No LLM API key found. Set DASHSCOPE_API_KEY, OPENAI_API_KEY, or LLM_API_KEY."
        )
    if not base_url:
        base_url = FORMAL_BASE_URL

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"

    body = {
        "model": model,
        "messages": messages,
    }

    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if response_format is not None:
        body["response_format"] = response_format

    body.update(_openai_compatible_extra_payload_from_env(
        base_url=base_url,
        model=model,
        config=config,
    ))

    # Common OpenAI-compatible pass-through parameters.
    for k in [
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "seed",
        "stream",
        "stream_options",
        "tools",
        "tool_choice",
    ]:
        if k in kwargs and kwargs[k] is not None:
            body[k] = kwargs[k]

    if want_search:
        if provider_capabilities.get("search_mode") == "openai_compat_web_search_preview":
            tool = {"type": "web_search_preview"}
            context_size = _unified_patch_env_first(
                "OPENAI_WEB_SEARCH_CONTEXT_SIZE",
                "LLM_OPENAI_WEB_SEARCH_CONTEXT_SIZE",
            )
            if isinstance(search_options, dict) and search_options.get("search_context_size"):
                context_size = str(search_options["search_context_size"])
            if context_size:
                tool["search_context_size"] = context_size
            tools = body.get("tools") if isinstance(body.get("tools"), list) else []
            if not any(isinstance(row, dict) and row.get("type") == "web_search_preview" for row in tools):
                tools = [*tools, tool]
            body["tools"] = tools
            body.setdefault("tool_choice", "auto")
        else:
            body["enable_search"] = True
            opts = {}
            if _unified_patch_env_bool("LLM_SEARCH_FORCED", False):
                opts["forced_search"] = True
            strategy = os.getenv("LLM_SEARCH_STRATEGY")
            if strategy:
                opts["search_strategy"] = strategy
            if _unified_patch_env_bool("LLM_SEARCH_ENABLE_SOURCE", False):
                opts["enable_source"] = True
            if _unified_patch_env_bool("LLM_SEARCH_PREPEND_RESULT", False):
                opts["prepend_search_result"] = True
            if isinstance(search_options, dict):
                opts.update(search_options)
            if opts:
                body["search_options"] = opts

    if isinstance(extra_body, dict):
        body.update(extra_body)

    timeout = timeout or int(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

    def _post_once(payload):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=raw,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8")
        return json.loads(txt)

    try:
        data = _post_once(body)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        # Some model deployments do not support JSON mode. Retry once without it.
        if response_format is not None and "response_format" in body:
            retry_body = dict(body)
            retry_body.pop("response_format", None)
            try:
                data = _post_once(retry_body)
            except urllib.error.HTTPError as retry_error:
                retry_body_text = retry_error.read().decode("utf-8", errors="replace")
                err = RuntimeError(
                    f"LLM HTTPError {retry_error.code} from {endpoint}: {retry_body_text[:2000]}"
                )
                _log_direct_http_usage(
                    response=None,
                    provider=_unified_patch_get_config_value(config, "provider", default="openai_compatible_http"),
                    model=model,
                    client="src.llm.openai_compatible_client.unified_http",
                    endpoint=endpoint,
                    metadata={
                        "response_format": None,
                        "enable_search": bool(want_search),
                        "search_requested": search_requested,
                        "provider_search_mode": provider_capabilities.get("search_mode"),
                        "return_raw": bool(return_raw),
                        "retry_without_response_format": True,
                        "http_status": retry_error.code,
                        "error_body_preview": retry_body_text[:500],
                    },
                    error=err,
                )
                raise err from retry_error
        else:
            err = RuntimeError(
                f"LLM HTTPError {e.code} from {endpoint}: {err_body[:2000]}"
            )
            _log_direct_http_usage(
                response=None,
                provider=_unified_patch_get_config_value(config, "provider", default="openai_compatible_http"),
                model=model,
                client="src.llm.openai_compatible_client.unified_http",
                endpoint=endpoint,
                metadata={
                    "response_format": response_format,
                    "enable_search": bool(want_search),
                    "search_requested": search_requested,
                    "provider_search_mode": provider_capabilities.get("search_mode"),
                    "return_raw": bool(return_raw),
                    "http_status": e.code,
                    "error_body_preview": err_body[:500],
                },
                error=err,
            )
            raise err from e

    _log_direct_http_usage(
        response=data,
        provider=_unified_patch_get_config_value(config, "provider", default="openai_compatible_http"),
        model=model,
        client="src.llm.openai_compatible_client.unified_http",
        endpoint=endpoint,
        metadata={
            "response_format": response_format,
            "enable_search": bool(want_search),
            "search_requested": search_requested,
            "provider_search_mode": provider_capabilities.get("search_mode"),
            "return_raw": bool(return_raw),
        },
    )

    if return_raw:
        return data
    return _unified_patch_json_extract_content(data)

# === UNIFIED_LLM_WEB_SEARCH_PATCH_V1 END ===

# === DASHSCOPE_NATIVE_SEARCH_SOURCES_PATCH_V1 BEGIN ===
# DashScope OpenAI-compatible Chat Completions can use web search, but it cannot
# return auditable search_info/search_results. For source-bearing evidence calls,
# use DashScope native Generation API while keeping this file as the single
# project-level LLM outlet.

try:
    _DASHSCOPE_SOURCES_PREVIOUS_CALL = call_openai_compatible_chat
except NameError:  # pragma: no cover
    _DASHSCOPE_SOURCES_PREVIOUS_CALL = None


def _dashscope_sources_env_bool(name, default=False):
    import os
    val = os.getenv(name)
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


def _dashscope_sources_env_first(*names, default=None):
    import os
    for name in names:
        val = os.getenv(name)
        if val not in (None, ""):
            return val
    return default


def _dashscope_sources_get_config_value(config, *names, default=None):
    if config is None:
        return default
    for name in names:
        if hasattr(config, name):
            val = getattr(config, name)
            if val not in (None, ""):
                return val
        if isinstance(config, dict) and config.get(name) not in (None, ""):
            return config.get(name)
    return default


def _dashscope_sources_native_endpoint(base_url):
    import os

    explicit = os.getenv("DASHSCOPE_NATIVE_GENERATION_URL")
    if explicit:
        return explicit

    if not base_url:
        base_url = FORMAL_BASE_URL

    root = base_url.rstrip("/")
    if "/compatible-mode" in root:
        root = root.split("/compatible-mode", 1)[0]
    if root.endswith("/chat/completions"):
        root = root.rsplit("/chat/completions", 1)[0]
    if root.endswith("/v1"):
        root = root.rsplit("/v1", 1)[0]

    return root.rstrip("/") + "/api/v1/services/aigc/text-generation/generation"


def _dashscope_sources_extract_content(data):
    try:
        return data["output"]["choices"][0]["message"].get("content", "") or ""
    except Exception:
        pass
    try:
        return data["choices"][0]["message"].get("content", "") or ""
    except Exception:
        return ""


def _dashscope_sources_extract_search_info(data):
    try:
        return data.get("output", {}).get("search_info", {}) or {}
    except Exception:
        return {}


def _openai_web_search_preview_extract_search_info(data):
    tool_uses = []
    results = []
    seen_urls = set()

    def _append_url(url, *, title="", source="assistant_message"):
        url = str(url or "").strip()
        if not url:
            return
        url = url.rstrip(").,;")
        if url in seen_urls:
            return
        seen_urls.add(url)
        results.append({
            "title": title or "",
            "url": url,
            "source": source,
        })

    output = data.get("output") if isinstance(data, dict) else []
    if not isinstance(output, list):
        output = []
    for block in output:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "web_search_call":
            action = block.get("action") if isinstance(block.get("action"), dict) else {}
            tool_uses.append({
                "id": block.get("id"),
                "status": block.get("status"),
                "name": "web_search_preview",
                "query": action.get("query"),
                "queries": action.get("queries") or [],
            })
            continue
        if block.get("type") != "message":
            continue
        for item in block.get("content") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or item.get("content") or "")
            for ann in item.get("annotations") or []:
                if not isinstance(ann, dict):
                    continue
                url = ann.get("url") or (ann.get("url_citation") or {}).get("url")
                title = ann.get("title") or (ann.get("url_citation") or {}).get("title") or ""
                source = ann.get("type") or "annotation"
                if url:
                    _append_url(url, title=title, source=source)
            for url in re.findall(r"https?://[^\s<>\"]+", text):
                _append_url(url)

    return {
        "source_mode": "openai_compat_web_search_preview",
        "search_results": results,
        "server_tool_uses": tool_uses,
    }


def _dashscope_sources_build_search_options(search_options):
    import os

    opts = dict(search_options or {})
    opts["enable_source"] = True

    if _dashscope_sources_env_bool("LLM_SEARCH_ENABLE_CITATION", False):
        opts["enable_citation"] = True
        opts.setdefault("citation_format", "[ref_<number>]")

    if _dashscope_sources_env_bool("LLM_SEARCH_FORCED", False):
        opts.setdefault("forced_search", True)

    strategy = os.getenv("LLM_SEARCH_STRATEGY")
    if strategy:
        opts.setdefault("search_strategy", strategy)

    freshness = os.getenv("LLM_SEARCH_FRESHNESS_DAYS")
    if freshness:
        try:
            opts.setdefault("freshness", int(freshness))
        except Exception:
            pass

    sites = os.getenv("LLM_SEARCH_ASSIGNED_SITE_LIST")
    if sites:
        opts.setdefault(
            "assigned_site_list",
            [x.strip() for x in sites.split(",") if x.strip()]
        )

    prompt_intervene = os.getenv("LLM_SEARCH_PROMPT_INTERVENE")
    if prompt_intervene:
        opts.setdefault("intention_options", {})
        if isinstance(opts["intention_options"], dict):
            opts["intention_options"].setdefault("prompt_intervene", prompt_intervene)

    return opts


def _dashscope_sources_native_generation_call(
    messages,
    *,
    config=None,
    model=None,
    temperature=None,
    max_tokens=None,
    timeout=None,
    search_options=None,
    extra_body=None,
):
    import json
    import os
    import urllib.request
    import urllib.error

    if config is None:
        try:
            config = detect_openai_compatible_config()
        except Exception:
            config = None

    api_key = (
        _dashscope_sources_get_config_value(config, "api_key", "key")
        or _dashscope_sources_env_first("DASHSCOPE_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY")
    )
    base_url = (
        _dashscope_sources_get_config_value(config, "base_url", "api_base", "base")
        or _dashscope_sources_env_first("OPENAI_BASE_URL", "LLM_BASE_URL", "DASHSCOPE_BASE_URL")
        or FORMAL_BASE_URL
    )
    model = (
        model
        or _dashscope_sources_get_config_value(config, "model", "model_name")
        or _dashscope_sources_env_first("OPENAI_MODEL", "LLM_MODEL", "DASHSCOPE_MODEL", default=FORMAL_MODEL)
    )

    if not api_key:
        raise RuntimeError("No LLM API key found. Set DASHSCOPE_API_KEY, OPENAI_API_KEY, or LLM_API_KEY.")

    endpoint = _dashscope_sources_native_endpoint(base_url)

    parameters = {
        "enable_search": True,
        "result_format": "message",
        "search_options": _dashscope_sources_build_search_options(search_options),
    }
    if temperature is not None:
        parameters["temperature"] = temperature
    if max_tokens is not None:
        parameters["max_tokens"] = max_tokens

    body = {
        "model": model,
        "input": {"messages": messages},
        "parameters": parameters,
    }

    if isinstance(extra_body, dict):
        # Allows caller to pass native DashScope fields, but keeps core fields stable.
        for k, v in extra_body.items():
            if k == "parameters" and isinstance(v, dict):
                body["parameters"].update(v)
            elif k == "input" and isinstance(v, dict):
                body["input"].update(v)
            else:
                body[k] = v

    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=raw,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    timeout = timeout or int(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        err = RuntimeError(f"DashScope native HTTPError {e.code} from {endpoint}: {err_body[:2000]}")
        _log_direct_http_usage(
            response=None,
            provider=_dashscope_sources_get_config_value(config, "provider", default="dashscope_native_generation"),
            model=model,
            client="src.llm.openai_compatible_client.dashscope_native_generation",
            endpoint=endpoint,
            metadata={
                "enable_search": True,
                "provider_search_mode": "dashscope_native_generation",
                "http_status": e.code,
                "error_body_preview": err_body[:500],
            },
            error=err,
        )
        raise err from e

    data = json.loads(txt)
    content = _dashscope_sources_extract_content(data)
    search_info = _dashscope_sources_extract_search_info(data)
    _log_direct_http_usage(
        response=data,
        provider=_dashscope_sources_get_config_value(config, "provider", default="dashscope_native_generation"),
        model=model,
        client="src.llm.openai_compatible_client.dashscope_native_generation",
        endpoint=endpoint,
        metadata={
            "enable_search": True,
            "provider_search_mode": "dashscope_native_generation",
            "search_result_count": len((search_info or {}).get("search_results") or []),
        },
    )

    return {
        "content": content,
        "search_info": search_info,
        "raw": data,
        "source_mode": "dashscope_native_generation",
        "endpoint": endpoint,
    }


def _deepseek_anthropic_endpoint(base_url):
    import os

    explicit = os.getenv("DEEPSEEK_ANTHROPIC_MESSAGES_URL")
    if explicit:
        return explicit

    root = (base_url or "https://api.deepseek.com").rstrip("/")
    if root.endswith("/chat/completions"):
        root = root.rsplit("/chat/completions", 1)[0]
    if root.endswith("/compatible-mode/v1"):
        root = root.rsplit("/compatible-mode/v1", 1)[0]
    if root.endswith("/v1"):
        root = root.rsplit("/v1", 1)[0]
    if root.endswith("/anthropic"):
        return root + "/v1/messages"
    if root.endswith("/anthropic/v1"):
        return root + "/messages"
    if root.endswith("/anthropic/v1/messages"):
        return root
    return root + "/anthropic/v1/messages"


def _deepseek_anthropic_messages(messages):
    system_parts = []
    out = []
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user")
        content = item.get("content")
        if content is None:
            content = ""
        if role == "system":
            system_parts.append(str(content))
        elif role in {"user", "assistant"}:
            out.append({"role": role, "content": str(content)})
        else:
            out.append({"role": "user", "content": str(content)})
    if not out:
        out.append({"role": "user", "content": ""})
    return ("\n\n".join(x for x in system_parts if x), out)


def _deepseek_anthropic_thinking_payload():
    thinking_type = _deepseek_thinking_type_from_env()
    if thinking_type in {"enabled", "disabled"}:
        return {"thinking": {"type": thinking_type}}
    return {}


def _deepseek_anthropic_extract_content(data):
    blocks = data.get("content") if isinstance(data, dict) else None
    if not isinstance(blocks, list):
        return ""
    parts = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = block.get("text")
            if text:
                parts.append(str(text))
    return "\n".join(parts)


def _deepseek_anthropic_extract_search_info(data):
    blocks = data.get("content") if isinstance(data, dict) else None
    if not isinstance(blocks, list):
        blocks = []
    results = []
    tool_uses = []
    idx = 0
    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "server_tool_use":
            tool_uses.append({
                "id": block.get("id"),
                "name": block.get("name"),
                "input": block.get("input"),
                "caller": block.get("caller"),
            })
        elif btype == "web_search_tool_result":
            content = block.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != "web_search_result":
                    continue
                idx += 1
                results.append({
                    "index": idx,
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "snippet": item.get("snippet") or item.get("summary"),
                    "source": item.get("source") or item.get("site_name"),
                    "published_time": item.get("published_time") or item.get("page_age"),
                    "page_age": item.get("page_age"),
                    "tool_use_id": block.get("tool_use_id"),
                    "raw": {
                        "type": item.get("type"),
                        "title": item.get("title"),
                        "url": item.get("url"),
                        "page_age": item.get("page_age"),
                    },
                })

    return {
        "source_mode": "deepseek_anthropic_web_search",
        "search_results": results,
        "server_tool_uses": tool_uses,
    }


def _deepseek_anthropic_json_response(
    *,
    result,
    response_format_json: bool,
    required_json_keys=None,
    start_time: float | None = None,
):
    content = result.get("content") if isinstance(result, dict) else ""
    json_obj = extract_json_object(content) if response_format_json else None
    missing_required = []
    if required_json_keys:
        if not isinstance(json_obj, dict):
            missing_required = list(required_json_keys)
        else:
            missing_required = [k for k in required_json_keys if k not in json_obj]
    ok = not response_format_json or (isinstance(json_obj, dict) and not missing_required)
    return {
        "ok": ok,
        "content": content,
        "json": json_obj,
        "raw_response": result.get("raw") if isinstance(result, dict) else None,
        "search_info": result.get("search_info") if isinstance(result, dict) else None,
        "source_mode": result.get("source_mode") if isinstance(result, dict) else None,
        "error": None if ok else (
            f"LLM JSON response missing required keys: {missing_required}"
            if missing_required
            else "LLM response did not contain a JSON object"
        ),
        "elapsed_seconds": (time.time() - start_time) if start_time else None,
        "attempts": 1,
    }


def _deepseek_anthropic_web_search_call(
    messages,
    *,
    config=None,
    model=None,
    temperature=None,
    max_tokens=None,
    timeout=None,
    search_options=None,
    extra_body=None,
):
    import json
    import os
    import urllib.request
    import urllib.error

    if config is None:
        try:
            config = detect_openai_compatible_config()
        except Exception:
            config = None

    api_key = (
        _dashscope_sources_get_config_value(config, "api_key", "key")
        or _dashscope_sources_env_first("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "DASHSCOPE_API_KEY", "LLM_API_KEY")
    )
    base_url = (
        _dashscope_sources_get_config_value(config, "base_url", "api_base", "base")
        or _dashscope_sources_env_first("OPENAI_BASE_URL", "LLM_BASE_URL")
        or "https://api.deepseek.com"
    )
    model = (
        model
        or _dashscope_sources_get_config_value(config, "model", "model_name")
        or _dashscope_sources_env_first("OPENAI_MODEL", "LLM_MODEL", default="deepseek-v4-pro")
    )

    if not api_key:
        raise RuntimeError("No DeepSeek API key found. Set DEEPSEEK_API_KEY, OPENAI_API_KEY, or DASHSCOPE_API_KEY.")

    endpoint = _deepseek_anthropic_endpoint(base_url)
    system, anthropic_messages = _deepseek_anthropic_messages(messages)
    search_options = search_options if isinstance(search_options, dict) else {}
    max_uses = (
        search_options.get("max_uses")
        or os.getenv("LLM_DEEPSEEK_WEB_SEARCH_MAX_USES")
        or os.getenv("LLM_WEB_SEARCH_MAX_USES")
        or 5
    )
    try:
        max_uses = int(max_uses)
    except Exception:
        max_uses = 5

    body = {
        "model": model,
        "max_tokens": int(max_tokens or os.getenv("LLM_MAX_TOKENS", "3500")),
        "messages": anthropic_messages,
        "tools": [
            {
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": max(1, max_uses),
            }
        ],
    }
    if system:
        body["system"] = system
    if temperature is not None:
        body["temperature"] = temperature
    body.update(_deepseek_anthropic_thinking_payload())

    if isinstance(extra_body, dict):
        for k, v in extra_body.items():
            if k in {"response_format", "enable_search", "search_options"}:
                continue
            body[k] = v

    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=raw,
        headers={
            "x-api-key": api_key,
            "anthropic-version": os.getenv("DEEPSEEK_ANTHROPIC_VERSION", "2023-06-01"),
            "Content-Type": "application/json",
        },
        method="POST",
    )

    timeout = timeout or int(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        err = RuntimeError(f"DeepSeek Anthropic HTTPError {e.code} from {endpoint}: {err_body[:2000]}")
        _log_direct_http_usage(
            response=None,
            provider=_dashscope_sources_get_config_value(config, "provider", default="deepseek_anthropic"),
            model=model,
            client="src.llm.openai_compatible_client.deepseek_anthropic_web_search",
            endpoint=endpoint,
            metadata={
                "enable_search": True,
                "provider_search_mode": "deepseek_anthropic_web_search",
                "http_status": e.code,
                "error_body_preview": err_body[:500],
            },
            error=err,
        )
        raise err from e

    data = json.loads(txt)
    content = _deepseek_anthropic_extract_content(data)
    search_info = _deepseek_anthropic_extract_search_info(data)

    _log_direct_http_usage(
        response=data,
        provider=_dashscope_sources_get_config_value(config, "provider", default="deepseek_anthropic"),
        model=model,
        client="src.llm.openai_compatible_client.deepseek_anthropic_web_search",
        endpoint=endpoint,
        metadata={
            "enable_search": True,
            "provider_search_mode": "deepseek_anthropic_web_search",
            "server_tool_use_count": len(search_info.get("server_tool_uses") or []),
            "search_result_count": len(search_info.get("search_results") or []),
        },
    )

    return {
        "content": content,
        "search_info": search_info,
        "raw": data,
        "usage": data.get("usage") if isinstance(data, dict) else {},
        "source_mode": "deepseek_anthropic_web_search",
        "endpoint": endpoint,
    }


def _openai_web_search_preview_call(
    messages,
    *,
    config=None,
    model=None,
    temperature=None,
    max_tokens=None,
    timeout=None,
    search_options=None,
    extra_body=None,
):
    import json
    import os
    import urllib.request
    import urllib.error

    if config is None:
        try:
            config = detect_openai_compatible_config()
        except Exception:
            config = None

    api_key = (
        _dashscope_sources_get_config_value(config, "api_key", "key")
        or _dashscope_sources_env_first("OPENAI_API_KEY", "LLM_API_KEY")
    )
    base_url = (
        _dashscope_sources_get_config_value(config, "base_url", "api_base", "base")
        or _dashscope_sources_env_first("OPENAI_BASE_URL", "LLM_BASE_URL")
        or FORMAL_BASE_URL
    )
    model = (
        model
        or _dashscope_sources_get_config_value(config, "model", "model_name")
        or _dashscope_sources_env_first("OPENAI_MODEL", "LLM_MODEL", default=FORMAL_MODEL)
    )

    if not api_key:
        raise RuntimeError("No OpenAI-compatible API key found. Set OPENAI_API_KEY or LLM_API_KEY.")

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = endpoint + "/chat/completions"

    tool = {"type": "web_search_preview"}
    search_options = search_options if isinstance(search_options, dict) else {}
    search_context_size = (
        search_options.get("search_context_size")
        or os.getenv("OPENAI_WEB_SEARCH_CONTEXT_SIZE")
        or os.getenv("LLM_OPENAI_WEB_SEARCH_CONTEXT_SIZE")
    )
    if search_context_size:
        tool["search_context_size"] = search_context_size

    body = {
        "model": model,
        "messages": messages,
        "tools": [tool],
        "tool_choice": "auto",
    }
    if temperature is not None:
        body["temperature"] = temperature
    capped_max_tokens = max_tokens
    preview_cap = os.getenv("OPENAI_WEB_SEARCH_PREVIEW_MAX_TOKENS", "400")
    try:
        preview_cap_int = max(64, int(preview_cap))
    except Exception:
        preview_cap_int = 400
    if capped_max_tokens is None:
        capped_max_tokens = preview_cap_int
    else:
        try:
            capped_max_tokens = min(int(capped_max_tokens), preview_cap_int)
        except Exception:
            capped_max_tokens = preview_cap_int
    body["max_tokens"] = capped_max_tokens
    body.update(_openai_compatible_extra_payload_from_env(
        base_url=base_url,
        model=model,
        config=config,
    ))

    if isinstance(extra_body, dict):
        for key, value in extra_body.items():
            if key in {"response_format", "enable_search", "search_options"}:
                continue
            body[key] = value

    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=raw,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    timeout = timeout or int(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            txt = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        err = RuntimeError(f"OpenAI-compatible web-search HTTPError {e.code} from {endpoint}: {err_body[:2000]}")
        _log_direct_http_usage(
            response=None,
            provider=_dashscope_sources_get_config_value(config, "provider", default="openai_compat_web_search_preview"),
            model=model,
            client="src.llm.openai_compatible_client.openai_web_search_preview",
            endpoint=endpoint,
            metadata={
                "enable_search": True,
                "provider_search_mode": "openai_compat_web_search_preview",
                "http_status": e.code,
                "error_body_preview": err_body[:500],
            },
            error=err,
        )
        raise err from e

    data = json.loads(txt)
    content = _unified_patch_json_extract_content(data)
    search_info = _openai_web_search_preview_extract_search_info(data)

    _log_direct_http_usage(
        response=data,
        provider=_dashscope_sources_get_config_value(config, "provider", default="openai_compat_web_search_preview"),
        model=model,
        client="src.llm.openai_compatible_client.openai_web_search_preview",
        endpoint=endpoint,
        metadata={
            "enable_search": True,
            "provider_search_mode": "openai_compat_web_search_preview",
            "server_tool_use_count": len(search_info.get("server_tool_uses") or []),
            "search_result_count": len(search_info.get("search_results") or []),
        },
    )

    return {
        "content": content,
        "search_info": search_info,
        "raw": data,
        "usage": data.get("usage") if isinstance(data, dict) else {},
        "source_mode": "openai_compat_web_search_preview",
        "endpoint": endpoint,
    }


def call_openai_compatible_chat(messages=None, *args, **kwargs):
    """
    Extended unified LLM outlet.

    Default behavior:
      Delegate to the previous OpenAI-compatible implementation.

    Source-bearing web-search behavior:
      When return_search_info=True or require_web_sources=True and enable_search=True,
      use DashScope native Generation API to return provider search_info/search_results.
    """
    original_kwargs = dict(kwargs)

    if messages is None and args:
        messages = args[0]
        args = args[1:]
    if messages is None:
        messages = kwargs.get("messages")

    return_search_info = kwargs.pop("return_search_info", False)
    require_web_sources = kwargs.pop("require_web_sources", False)
    response_format_json = bool(kwargs.get("response_format_json", False))
    required_json_keys = kwargs.get("required_json_keys")
    extra_payload = kwargs.get("extra_payload")

    enable_search = kwargs.get("enable_search", None)
    if enable_search is None and isinstance(extra_payload, dict) and "enable_search" in extra_payload:
        enable_search = extra_payload.get("enable_search")
    env_search = (
        _dashscope_sources_env_bool("LLM_ENABLE_SEARCH", False)
        or _dashscope_sources_env_bool("DASHSCOPE_ENABLE_SEARCH", False)
        or _dashscope_sources_env_bool("LLM_WEB_SEARCH", False)
        or _dashscope_sources_env_bool("LLM_OPTIMIZATION_ENABLE_SEARCH", False)
    )
    search_enabled = env_search if enable_search is None else bool(enable_search)

    config_hint = kwargs.get("config")
    model_hint = kwargs.get("model")
    base_hint = None
    if config_hint is not None:
        base_hint = (
            getattr(config_hint, "base_url", None)
            or (config_hint.get("base_url") if isinstance(config_hint, dict) else None)
        )
    provider_capabilities = llm_provider_capabilities(
        base_url=base_hint,
        model=model_hint,
        config=config_hint,
    )
    source_search_supported = bool(provider_capabilities.get("native_search_sources"))
    source_search_mode = str(provider_capabilities.get("search_mode") or "")

    use_native_sources = bool(
        search_enabled
        and source_search_supported
        and (
            return_search_info
            or require_web_sources
            or source_search_mode == "deepseek_anthropic_web_search"
        )
    )

    if use_native_sources and source_search_mode == "deepseek_anthropic_web_search":
        start_time = time.time()
        config = kwargs.pop("config", None)
        model = kwargs.pop("model", None)
        temperature = kwargs.pop("temperature", None)
        max_tokens = kwargs.pop("max_tokens", None)
        timeout = kwargs.pop("timeout", None)
        search_options = kwargs.pop("search_options", None)
        if not isinstance(search_options, dict):
            search_options = {}
        if isinstance(extra_payload, dict) and isinstance(extra_payload.get("search_options"), dict):
            search_options = {**search_options, **extra_payload["search_options"]}
        extra_body = kwargs.pop("extra_body", None)
        return_raw = kwargs.pop("return_raw", False)

        result = _deepseek_anthropic_web_search_call(
            messages,
            config=config,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            search_options=search_options,
            extra_body=extra_body,
        )

        if return_raw:
            return result["raw"]
        if response_format_json:
            parsed = _deepseek_anthropic_json_response(
                result=result,
                response_format_json=response_format_json,
                required_json_keys=required_json_keys,
                start_time=start_time,
            )
            if return_search_info or require_web_sources:
                return parsed
            return parsed
        if return_search_info or require_web_sources:
            return result
        return result["content"]

    if use_native_sources and source_search_mode == "openai_compat_web_search_preview":
        start_time = time.time()
        config = kwargs.pop("config", None)
        model = kwargs.pop("model", None)
        temperature = kwargs.pop("temperature", None)
        max_tokens = kwargs.pop("max_tokens", None)
        timeout = kwargs.pop("timeout", None)
        search_options = kwargs.pop("search_options", None)
        if not isinstance(search_options, dict):
            search_options = {}
        if isinstance(extra_payload, dict) and isinstance(extra_payload.get("search_options"), dict):
            search_options = {**search_options, **extra_payload["search_options"]}
        extra_body = kwargs.pop("extra_body", None)
        return_raw = kwargs.pop("return_raw", False)

        result = _openai_web_search_preview_call(
            messages,
            config=config,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            search_options=search_options,
            extra_body=extra_body,
        )

        if return_raw:
            return result["raw"]
        if response_format_json:
            parsed = _deepseek_anthropic_json_response(
                result=result,
                response_format_json=response_format_json,
                required_json_keys=required_json_keys,
                start_time=start_time,
            )
            if return_search_info or require_web_sources:
                return parsed
            return parsed
        if return_search_info or require_web_sources:
            return result
        return result["content"]

    if search_enabled and (return_search_info or require_web_sources) and not source_search_supported:
        delegated_kwargs = dict(original_kwargs)
        delegated_kwargs.pop("return_search_info", None)
        delegated_kwargs.pop("require_web_sources", None)
        delegated_kwargs["enable_search"] = False
        delegated_kwargs["search_options"] = None
        content = _DASHSCOPE_SOURCES_PREVIOUS_CALL(
            messages=messages,
            *args,
            **delegated_kwargs,
        )
        if return_search_info or require_web_sources:
            return {
                "content": content,
                "search_info": {
                    "source_mode": "provider_no_native_search",
                    "reason": "Provider does not expose native search_info/search_results through this repo chat-completions path.",
                    "search_results": [],
                },
                "raw": None,
                "source_mode": "provider_no_native_search",
            }
        return content

    if not use_native_sources:
        if _DASHSCOPE_SOURCES_PREVIOUS_CALL is None:
            raise RuntimeError("No previous call_openai_compatible_chat implementation is available.")
        return _DASHSCOPE_SOURCES_PREVIOUS_CALL(messages=messages, *args, **original_kwargs)

    config = kwargs.pop("config", None)
    model = kwargs.pop("model", None)
    temperature = kwargs.pop("temperature", None)
    max_tokens = kwargs.pop("max_tokens", None)
    timeout = kwargs.pop("timeout", None)
    search_options = kwargs.pop("search_options", None)
    extra_body = kwargs.pop("extra_body", None)
    return_raw = kwargs.pop("return_raw", False)

    result = _dashscope_sources_native_generation_call(
        messages,
        config=config,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        search_options=search_options,
        extra_body=extra_body,
    )

    if return_raw:
        return result["raw"]
    if return_search_info or require_web_sources:
        return result
    return result["content"]

# === DASHSCOPE_NATIVE_SEARCH_SOURCES_PATCH_V1 END ===


# N27_FIX_OPENAI_COMPATIBLE_MESSAGES_KEYWORD_V1: pass messages as keyword through nested wrapper chain.
