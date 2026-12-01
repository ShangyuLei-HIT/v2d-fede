"""TOML campaign configuration loading and validation."""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fede_runtime.ids import canonical_json, sha256
from fede_runtime.permissions import campaign_information_access


class ConfigError(ValueError):
    """Configuration is malformed or violates a campaign invariant."""


_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_env(
    value: Any, *, environ: Mapping[str, str] | None = None, strict: bool = False
) -> Any:
    """Expand ``${NAME}`` recursively while preserving unresolved placeholders."""

    env = os.environ if environ is None else environ
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in env:
                return str(env[name])
            if default is not None:
                return default
            if strict:
                raise ConfigError(f"missing environment variable: {name}")
            return match.group(0)

        return _ENV.sub(replace, value)
    if isinstance(value, Mapping):
        return {
            str(key): expand_env(item, environ=env, strict=strict) for key, item in value.items()
        }
    if isinstance(value, list):
        return [expand_env(item, environ=env, strict=strict) for item in value]
    return value


def validate_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the stable M0 sections and return a plain copied mapping."""

    result = json.loads(json.dumps(config))
    # ``cap.campaign.v1`` is the compatibility spelling used by the v1
    # HomeBody entry points.  The v2 package name is FEDE, but both spellings
    # carry the same wire and storage contract.
    if result.get("schema") not in {"fede.campaign.v1", "cap.campaign.v1"}:
        raise ConfigError("schema must be fede.campaign.v1 or cap.campaign.v1")
    required = ("backend", "generation", "execution", "recovery", "grader", "monitor", "storage")
    missing = [section for section in required if not isinstance(result.get(section), dict)]
    if missing:
        raise ConfigError("missing sections: " + ", ".join(missing))
    backend = result["backend"]
    if not backend.get("name"):
        raise ConfigError("backend.name is required")
    for section, key in (
        ("generation", "max_output_tokens"),
        ("execution", "max_ticks_per_attempt"),
        ("recovery", "max_depth"),
    ):
        if key in result[section] and int(result[section][key]) < 0:
            raise ConfigError(f"{section}.{key} must be non-negative")
    if int(result["recovery"].get("max_depth", 0)) > 2:
        raise ConfigError("recovery.max_depth exceeds the M0 contract")
    if int(result["execution"].get("frame_every_ticks", 1)) <= 0:
        raise ConfigError("execution.frame_every_ticks must be positive")
    try:
        access = campaign_information_access(result)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    result["execution"]["agent_profile"] = access["agent_profile"]
    result["execution"]["program_privilege"] = access["program_privilege"]
    result["generation"]["prompt_privilege"] = access["prompt_privilege"]
    result["information_access"] = access
    return result


@dataclass(frozen=True)
class CampaignConfig:
    """Resolved configuration with convenient hash and section access."""

    data: dict[str, Any]
    source: str | None = None

    @property
    def schema(self) -> str:
        return str(self.data.get("schema", ""))

    @property
    def hash(self) -> str:
        return sha256(self.data)

    def section(self, name: str) -> dict[str, Any]:
        value = self.data.get(name, {})
        return dict(value) if isinstance(value, Mapping) else {}

    def to_dict(self) -> dict[str, Any]:
        return json.loads(canonical_json(self.data))


def load_config(
    path: str | os.PathLike[str],
    *,
    environ: Mapping[str, str] | None = None,
    strict_env: bool = False,
) -> CampaignConfig:
    source = Path(path)
    try:
        with source.open("rb") as handle:
            raw = tomllib.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read config {source}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {source}: {exc}") from exc
    resolved = expand_env(raw, environ=environ, strict=strict_env)
    return CampaignConfig(validate_config(resolved), str(source.resolve()))


def resolve_config(
    config: Mapping[str, Any] | CampaignConfig,
    *,
    environ: Mapping[str, str] | None = None,
    strict_env: bool = False,
) -> CampaignConfig:
    if isinstance(config, CampaignConfig):
        return config
    resolved = expand_env(dict(config), environ=environ, strict=strict_env)
    return CampaignConfig(validate_config(resolved))


def write_resolved_config(
    config: CampaignConfig | Mapping[str, Any], path: str | os.PathLike[str]
) -> Path:
    resolved = resolve_config(config)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(resolved.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target
