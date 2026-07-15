from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import os


PROFILE_ENV_NAMES = ("LLM_MODEL_PROFILE", "OPENAI_MODEL_PROFILE")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _profile_path() -> Path:
    raw = os.getenv("LLM_MODEL_PROFILES_FILE")
    if raw:
        return Path(raw).expanduser()
    return _repo_root() / "configs" / "llm_model_profiles.json"


def _active_profile_name(explicit: str | None = None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    for name in PROFILE_ENV_NAMES:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


def load_model_profiles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = path or _profile_path()
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict):
        return {}
    return {str(k): v for k, v in profiles.items() if isinstance(v, dict)}


def available_model_profiles() -> list[str]:
    return sorted(load_model_profiles().keys())


def _first_env_value(names: list[Any]) -> tuple[str | None, str | None]:
    for raw in names:
        name = str(raw or "").strip()
        if not name:
            continue
        value = os.getenv(name)
        if value:
            return name, value
    return None, None


def _profile_key_export_envs(profile: dict[str, Any]) -> list[str]:
    raw_many = profile.get("export_api_key_envs")
    if isinstance(raw_many, list):
        names = [str(x or "").strip() for x in raw_many]
        return [x for x in names if x]

    raw_one = str(profile.get("export_api_key_env") or "OPENAI_API_KEY").strip()
    return [raw_one] if raw_one else ["OPENAI_API_KEY"]


def _set_env(name: str, value: Any, *, force: bool) -> bool:
    if value is None:
        return False
    text = str(value)
    if not force and os.getenv(name):
        return False
    os.environ[name] = text
    return True


def apply_llm_model_profile(
    profile_name: str | None = None,
    *,
    force: bool = True,
) -> dict[str, Any]:
    """Apply a configured LLM profile to process env.

    Profiles never store secrets. They only name possible key environment
    variables. If a profile-specific key env is present, this function exports
    it into the env variable expected by existing OpenAI-compatible callers.
    """
    name = _active_profile_name(profile_name)
    if not name:
        return {"applied": False, "reason": "no_profile_requested"}

    profiles = load_model_profiles()
    profile = profiles.get(name)
    if not profile:
        return {
            "applied": False,
            "profile": name,
            "reason": "profile_not_found",
            "available_profiles": sorted(profiles.keys()),
        }

    changed: dict[str, str] = {}
    for env_name, value in [
        ("OPENAI_BASE_URL", profile.get("base_url")),
        ("OPENAI_MODEL", profile.get("model")),
    ]:
        if _set_env(env_name, value, force=force):
            changed[env_name] = str(value)

    env_map = profile.get("env") if isinstance(profile.get("env"), dict) else {}
    for env_name, value in env_map.items():
        if _set_env(str(env_name), value, force=force):
            changed[str(env_name)] = str(value)

    api_key_envs = profile.get("api_key_envs") if isinstance(profile.get("api_key_envs"), list) else []
    key_source, key_value = _first_env_value(api_key_envs)
    export_key_envs = _profile_key_export_envs(profile)
    key_exported = False
    if key_value:
        for export_key_env in export_key_envs:
            os.environ[export_key_env] = key_value
        key_exported = True

    os.environ["LLM_ACTIVE_MODEL_PROFILE"] = name
    if force:
        for env_name in PROFILE_ENV_NAMES:
            os.environ[env_name] = name

    return {
        "applied": True,
        "profile": name,
        "provider": profile.get("provider"),
        "model": profile.get("model"),
        "base_url": profile.get("base_url"),
        "changed_env": changed,
        "api_key_source_env": key_source,
        "api_key_export_envs": export_key_envs if key_exported else [],
        "api_key_available": bool(key_value),
    }
