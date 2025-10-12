import os
import pytest

from src.voice_ai.utils import load_config


def test_load_config_applies_env_overrides(tmp_path, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
llm:
  base_url: http://localhost:11434
  model: gemma
audio:
  input_device: default
"""
    )

    monkeypatch.setenv("LLM_BASE_URL", "http://override")
    monkeypatch.setenv("AUDIO_OUTPUT_DEVICE", "Line Out")

    config = load_config(config_path)

    assert config["llm"]["base_url"] == "http://override"
    assert config["audio"]["output_device"] == "Line Out"


def test_load_config_missing_file(tmp_path):
    missing_path = tmp_path / "does_not_exist.yaml"

    with pytest.raises(FileNotFoundError):
        load_config(missing_path)
