from __future__ import annotations

import os
from typing import Any


FORMAL_RUNTIME_PRESET_NAME = "formal_24case_deepseek_v1"
FORMAL_MODEL_PROFILE = "deepseek-v4-pro"
FORMAL_MODEL = "deepseek-v4-pro"
FORMAL_BASE_URL = "https://api.deepseek.com"
FORMAL_MAX_HOTSPOTS = 12
FORMAL_MIN_HOTSPOTS = 3
FORMAL_HOTSPOT_COVERAGE_THRESHOLD = 0.90
FORMAL_LLM_TIMEOUT_SECONDS = 240
FORMAL_BASELINE_SEARCH_ENABLED = False
FORMAL_DETERMINISTIC_AS_SCAFFOLD = True
FORMAL_LLM_TEMPERATURE = 0.0


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or str(value).strip() == "":
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _source_bool(source: dict[str, str], name: str) -> bool:
    value = source.get(name)
    if value is None or str(value).strip() == "":
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _effective_provider_search_mode(source: dict[str, str]) -> str:
    base_url = str(source.get("OPENAI_BASE_URL") or "").lower()
    model = str(source.get("OPENAI_MODEL") or "").lower()
    provider_text = f"{base_url} {model}"

    if "runapi.co" in provider_text and _source_bool(source, "LLM_PROVIDER_OPENAI_WEB_SEARCH_PREVIEW"):
        return "openai_compat_web_search_preview"
    if "deepseek" in provider_text and _source_bool(source, "LLM_PROVIDER_NATIVE_SEARCH_SOURCES"):
        return "deepseek_anthropic_web_search"
    if any(marker in provider_text for marker in ["dashscope", "aliyuncs.com", "qwen", "tongyi"]) and _source_bool(source, "LLM_PROVIDER_NATIVE_SEARCH_SOURCES"):
        return "dashscope_native_generation"
    return str(source.get("LLM_PROVIDER_SEARCH_MODE") or "")


def formal_runtime_defaults() -> dict[str, Any]:
    return {
        "preset_name": FORMAL_RUNTIME_PRESET_NAME,
        "model_profile": FORMAL_MODEL_PROFILE,
        "model": FORMAL_MODEL,
        "base_url": FORMAL_BASE_URL,
        "max_hotspots": FORMAL_MAX_HOTSPOTS,
        "min_hotspots": FORMAL_MIN_HOTSPOTS,
        "hotspot_coverage_threshold": FORMAL_HOTSPOT_COVERAGE_THRESHOLD,
        "llm_timeout_seconds": FORMAL_LLM_TIMEOUT_SECONDS,
        "baseline_search_enabled": FORMAL_BASELINE_SEARCH_ENABLED,
        "deterministic_as_scaffold": FORMAL_DETERMINISTIC_AS_SCAFFOLD,
        "llm_temperature": FORMAL_LLM_TEMPERATURE,
        "deepseek_anthropic_search": True,
        "openai_enable_thinking": False,
        "deepseek_default_thinking": "disabled",
    }


def apply_formal_runtime_env(
    env: dict[str, str] | None = None,
    *,
    api_key: str | None = None,
    force_model: bool = True,
    baseline_search_enabled: bool | None = None,
    deterministic_as_scaffold: bool | None = None,
    llm_timeout_seconds: int | float | None = None,
    llm_temperature: int | float | None = None,
) -> dict[str, str]:
    target = env if env is not None else os.environ
    if api_key:
        target["DASHSCOPE_API_KEY"] = api_key
        target["OPENAI_API_KEY"] = api_key
        target["DEEPSEEK_API_KEY"] = api_key
    elif target.get("DASHSCOPE_API_KEY") and not target.get("OPENAI_API_KEY"):
        target["OPENAI_API_KEY"] = target["DASHSCOPE_API_KEY"]
    if target.get("DASHSCOPE_API_KEY") and not target.get("DEEPSEEK_API_KEY"):
        target["DEEPSEEK_API_KEY"] = target["DASHSCOPE_API_KEY"]

    if force_model:
        target["OPENAI_BASE_URL"] = FORMAL_BASE_URL
        target["OPENAI_MODEL"] = FORMAL_MODEL
        target["LLM_MODEL_PROFILE"] = FORMAL_MODEL_PROFILE
        target["OPENAI_MODEL_PROFILE"] = FORMAL_MODEL_PROFILE
    else:
        target.setdefault("OPENAI_BASE_URL", FORMAL_BASE_URL)
        target.setdefault("OPENAI_MODEL", FORMAL_MODEL)
        target.setdefault("LLM_MODEL_PROFILE", FORMAL_MODEL_PROFILE)
        target.setdefault("OPENAI_MODEL_PROFILE", FORMAL_MODEL_PROFILE)

    target["OPENAI_ENABLE_THINKING"] = "false"
    target["LLM_DEEPSEEK_DEFAULT_THINKING"] = "disabled"
    target["LLM_PROVIDER_OPENAI_COMPAT_SEARCH"] = "0"
    target["LLM_PROVIDER_NATIVE_SEARCH_SOURCES"] = "1"
    target["LLM_PROVIDER_DEEPSEEK_ANTHROPIC_SEARCH"] = "1"
    target["LLM_PROVIDER_SEARCH_MODE"] = "deepseek_anthropic_web_search"
    target["LLM_TIMEOUT_SECONDS"] = str(
        FORMAL_LLM_TIMEOUT_SECONDS if llm_timeout_seconds is None else llm_timeout_seconds
    )
    target["LLM_TEMPERATURE"] = str(
        FORMAL_LLM_TEMPERATURE if llm_temperature is None else llm_temperature
    )

    scaffold = FORMAL_DETERMINISTIC_AS_SCAFFOLD if deterministic_as_scaffold is None else deterministic_as_scaffold
    target["OPTIMIZATION_DETERMINISTIC_AS_SCAFFOLD"] = "1" if scaffold else "0"

    search_enabled = FORMAL_BASELINE_SEARCH_ENABLED if baseline_search_enabled is None else baseline_search_enabled
    if not search_enabled:
        for key in ["LLM_ENABLE_SEARCH", "DASHSCOPE_ENABLE_SEARCH", "LLM_WEB_SEARCH"]:
            target.pop(key, None)
    return target


def effective_formal_runtime_settings(env: dict[str, str] | None = None) -> dict[str, Any]:
    source = env or os.environ
    defaults = formal_runtime_defaults()
    return {
        **defaults,
        "effective_model_profile": source.get("LLM_MODEL_PROFILE") or source.get("OPENAI_MODEL_PROFILE") or "",
        "effective_model": source.get("OPENAI_MODEL") or "",
        "effective_base_url": source.get("OPENAI_BASE_URL") or "",
        "effective_llm_timeout_seconds": source.get("LLM_TIMEOUT_SECONDS") or "",
        "effective_llm_temperature": source.get("LLM_TEMPERATURE") or "",
        "effective_provider_search_mode": _effective_provider_search_mode(source),
        "effective_openai_compat_search": str(source.get("LLM_PROVIDER_OPENAI_COMPAT_SEARCH") or ""),
        "effective_native_search_sources": str(source.get("LLM_PROVIDER_NATIVE_SEARCH_SOURCES") or ""),
        "effective_deepseek_anthropic_search": str(source.get("LLM_PROVIDER_DEEPSEEK_ANTHROPIC_SEARCH") or ""),
        "effective_llm_enable_search": str(source.get("LLM_ENABLE_SEARCH") or ""),
        "effective_dashscope_enable_search": str(source.get("DASHSCOPE_ENABLE_SEARCH") or ""),
        "effective_llm_web_search": str(source.get("LLM_WEB_SEARCH") or ""),
        "effective_optimization_enable_search": str(source.get("LLM_OPTIMIZATION_ENABLE_SEARCH") or ""),
        "effective_deterministic_as_scaffold": env_bool("OPTIMIZATION_DETERMINISTIC_AS_SCAFFOLD", FORMAL_DETERMINISTIC_AS_SCAFFOLD)
        if env is None
        else str(source.get("OPTIMIZATION_DETERMINISTIC_AS_SCAFFOLD") or "").lower() in {"1", "true", "yes", "y", "on"},
        "api_key_present": bool(
            source.get("DEEPSEEK_API_KEY")
            or source.get("OPENAI_API_KEY")
            or source.get("DASHSCOPE_API_KEY")
        ),
    }
