import pytest
from pydantic import ValidationError

from competesignal import config as config_module
from competesignal.config import ROOT, ConfigError, ModelConfig, load_api_keys, load_config


def test_committed_config_loads():
    assert load_config(ROOT / "config.yaml").request.max_attempts == 3


def with_placeholder(config, field):
    model = config.models.openai.flagship.model_copy(update={field: "FILL_IN"})
    vendor = config.models.openai.model_copy(update={"flagship": model})
    models = config.models.model_copy(update={"openai": vendor})
    return config.model_copy(update={"models": models})


@pytest.fixture
def keys(monkeypatch):
    for name in config_module.API_KEY_VARIABLES.values():
        monkeypatch.setenv(name, "test-key")


@pytest.mark.parametrize(
    "field", ["id", "input_usd_per_mtok", "output_usd_per_mtok", "price_read_on"]
)
def test_live_mode_refuses_placeholders(config, keys, tmp_path, field):
    with pytest.raises(ConfigError, match=rf"models\.openai\.flagship: {field}"):
        load_api_keys(with_placeholder(config, field), tmp_path / ".env")


def test_live_mode_refuses_missing_key(config, keys, monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        load_api_keys(config, tmp_path / ".env")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert load_api_keys(config, tmp_path / ".env")["google"] == "test-key"


@pytest.mark.parametrize("price", [-1, float("nan"), float("inf")])
def test_invalid_prices_are_rejected(config, price):
    values = config.models.openai.low_cost.model_dump()
    with pytest.raises(ValidationError):
        ModelConfig(**{**values, "input_usd_per_mtok": price})
