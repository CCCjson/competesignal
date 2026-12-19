"""Load and validate config.yaml, and check that live mode is allowed to start."""

import os
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ROOT = Path(__file__).resolve().parents[2]
PLACEHOLDER = "FILL_IN"

Vendor = Literal["anthropic", "openai", "google"]
Tier = Literal["low_cost", "flagship"]
VENDORS: tuple[Vendor, ...] = ("anthropic", "openai", "google")
TIERS: tuple[Tier, ...] = ("low_cost", "flagship")
API_KEY_VARIABLES: dict[Vendor, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
}


class ConfigError(Exception):
    """The configuration is missing, invalid or incomplete for the requested mode."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


Amount = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Price = Amount | Literal["FILL_IN"]


class ModelConfig(_Section):
    id: str = Field(min_length=1)
    input_usd_per_mtok: Price
    output_usd_per_mtok: Price
    cached_input_usd_per_mtok: Amount | None = None
    cache_write_usd_per_mtok: Amount | None = None
    price_read_on: date | Literal["FILL_IN"]
    reasoning_effort: str | None = None

    def placeholders(self) -> list[str]:
        return [name for name, value in self if value == PLACEHOLDER]


class VendorModels(_Section):
    low_cost: ModelConfig
    flagship: ModelConfig


class Models(_Section):
    anthropic: VendorModels
    openai: VendorModels
    google: VendorModels


class RequestConfig(_Section):
    max_output_tokens: int = Field(gt=0)
    timeout_seconds: float = Field(gt=0)
    concurrency: int = Field(gt=0)
    max_attempts: int = Field(gt=0)
    budget_usd: float = Field(gt=0)
    backoff_base_seconds: float = Field(ge=0)
    backoff_max_seconds: float = Field(ge=0)
    openai_image_detail: Literal["low", "high", "original", "auto"]
    google_image_resolution: Literal["low", "medium", "high", "ultra_high"]


class Paths(_Section):
    data: Path
    cache: Path
    outputs: Path


class Fonts(_Section):
    printed: Path
    handwriting: Path
    chinese: Path


class EvaluationConfig(_Section):
    fonts: Fonts


class Config(_Section):
    models: Models
    request: RequestConfig
    paths: Paths
    evaluation: EvaluationConfig
    seed: int

    def model(self, vendor: Vendor, tier: Tier) -> ModelConfig:
        """Return one configured model, refusing placeholders."""
        model: ModelConfig = getattr(getattr(self.models, vendor), tier)
        if missing := model.placeholders():
            raise ConfigError(
                f"config.yaml: models.{vendor}.{tier} still has {PLACEHOLDER} in: "
                + ", ".join(missing)
            )
        return model


def load_config(path: Path = ROOT / "config.yaml") -> Config:
    """Read config.yaml. Relative paths are resolved against the file's folder."""
    try:
        config = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError, ValidationError) as error:
        raise ConfigError(f"Cannot load {path.name}: {error}") from error
    base = path.resolve().parent
    paths = Paths(**{name: base / value for name, value in config.paths})
    return config.model_copy(update={"paths": paths})


def load_api_keys(config: Config, env_file: Path = ROOT / ".env") -> dict[Vendor, str]:
    """Return the API keys, or refuse to start live mode listing everything missing."""
    load_dotenv(env_file)
    problems = [
        f"models.{vendor}.{tier}: {', '.join(missing)}"
        for vendor in VENDORS
        for tier in TIERS
        if (missing := getattr(getattr(config.models, vendor), tier).placeholders())
    ]
    keys = {vendor: os.environ.get(name, "").strip() for vendor, name in API_KEY_VARIABLES.items()}
    problems += [
        f"{API_KEY_VARIABLES[vendor]} is not set in .env or the environment"
        for vendor, key in keys.items()
        if not key
    ]
    if problems:
        raise ConfigError("Live mode cannot start. Fill in:\n  " + "\n  ".join(problems))
    return keys
