from __future__ import annotations

from pathlib import Path

import pytest
from conftest import write_config

from kh.config import (
    create_default_files,
    load_settings,
    load_taxonomy,
)
from kh.errors import ConfigError, PrivacyError
from kh.llm import LLMClient
from kh.privacy import EndpointScope, assert_endpoint_allowed, classify_endpoint


def test_endpoint_classification_and_trusted_hosts():
    assert classify_endpoint("http://localhost:11434/v1").scope is EndpointScope.LOCAL
    assert classify_endpoint("http://127.0.0.2:8000/v1").scope is EndpointScope.LOCAL
    assert classify_endpoint("http://[::1]:8000/v1").scope is EndpointScope.LOCAL
    assert classify_endpoint("https://api.example.com/v1").scope is EndpointScope.REMOTE
    trusted = classify_endpoint(
        "http://192.168.1.20:8000/v1",
        ("192.168.1.20",),
    )
    assert trusted.scope is EndpointScope.TRUSTED


def test_privacy_gate_blocks_remote_until_enabled():
    remote = classify_endpoint("https://api.example.com/v1")
    with pytest.raises(PrivacyError):
        assert_endpoint_allowed(
            remote,
            allow_remote=False,
            purpose="大模型",
            allow_flag="allow_remote_llm",
        )
    assert_endpoint_allowed(
        remote,
        allow_remote=True,
        purpose="大模型",
        allow_flag="allow_remote_llm",
    )


def test_load_defaults_without_config(tmp_path: Path):
    settings = load_settings(cwd=tmp_path)
    assert settings.uses_defaults
    assert settings.llm.provider == "ollama"
    assert settings.embedding.provider == "ollama"
    assert settings.data_dir == (tmp_path / "data").resolve()
    # The packaged taxonomy is usable even before kh init.
    assert "其他" in load_taxonomy(settings)


def test_create_default_files_does_not_overwrite(tmp_path: Path):
    first = create_default_files(tmp_path)
    assert all(state == "created" for state in first.values())
    second = create_default_files(tmp_path)
    assert all(state == "exists" for state in second.values())
    assert (tmp_path / "config.toml").exists()
    assert (tmp_path / "taxonomy.toml").exists()


def test_missing_explicit_config_is_a_clear_error(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "does-not-exist.toml")


def test_remote_provider_is_blocked_by_default(tmp_path: Path):
    config = write_config(tmp_path, provider="openai")
    settings = load_settings(config, cwd=tmp_path)
    with pytest.raises(PrivacyError):
        LLMClient(settings)


def test_remote_provider_allowed_when_explicitly_enabled(tmp_path: Path):
    config = write_config(tmp_path, provider="openai", allow_remote_llm=True)
    settings = load_settings(config, cwd=tmp_path)
    # Construction must not perform a network call; it only creates the SDK
    # client after the privacy gate passes.
    client = LLMClient(settings)
    assert client.settings.llm.provider == "openai"


def test_taxonomy_always_contains_fallback(tmp_path: Path):
    config = write_config(tmp_path)
    settings = load_settings(config, cwd=tmp_path)
    (tmp_path / "taxonomy.toml").write_text('labels = ["A", "B"]\n', encoding="utf-8")
    assert load_taxonomy(settings) == ["A", "B", "其他"]
