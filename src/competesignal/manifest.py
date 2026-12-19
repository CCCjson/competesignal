"""run_manifest.json: the selected models, versions and seeds behind the committed results."""

import json
from pathlib import Path
from typing import Any

from competesignal.config import Config, ConfigError
from competesignal.llm.store import write_atomic


def manifest_path(config: Config) -> Path:
    return config.paths.outputs.parent / "run_manifest.json"


def load_manifest(config: Config) -> dict[str, Any]:
    path = manifest_path(config)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update_manifest(config: Config, **sections: Any) -> None:
    """Replace the named top-level sections and keep the others."""
    content = {**load_manifest(config), **sections}
    write_atomic(
        manifest_path(config), json.dumps(content, indent=2, sort_keys=True, default=str) + "\n"
    )


def load_roles(config: Config) -> dict[str, Any]:
    """Return the selected models.

    {"text_reader": {"vendor", "model"}, "vision_readers": {vendor: model},
     "auditor": {"vendor", "model"}}
    """
    roles = load_manifest(config).get("roles")
    if not roles:
        raise ConfigError("No models are selected yet. Run: competesignal eval bakeoff")
    if "auditor" not in roles:
        raise ConfigError("The auditor is not calibrated yet. Run: competesignal eval calibrate")
    return roles
