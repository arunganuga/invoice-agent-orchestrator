import logging
import os
from unittest.mock import patch

import pytest

from src.core.config import configure_logging, load_settings
from src.core.observability import (
    RequestIdLogFilter,
    get_request_id,
    reset_request_id,
    set_request_id,
)


def test_parses_comma_separated_cors_and_env_types():
    env = {
        "DATABASE_URL": "postgresql://user:pass@localhost:5432/test",
        "CORS_ORIGINS": "http://localhost:5173, https://app.example.com",
        "LOG_LEVEL": "debug",
        "LLM_TIMEOUT_SECONDS": "30",
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = load_settings()
    assert cfg.cors_origins == ["http://localhost:5173", "https://app.example.com"]
    assert cfg.log_level == "DEBUG"
    assert cfg.llm_timeout_seconds == 30


def test_parses_json_array_cors_origins():
    env = {
        "DATABASE_URL": "postgresql://user:pass@localhost:5432/test",
        "CORS_ORIGINS": '["http://localhost:5173", "https://prod.example.com"]',
    }
    with patch.dict(os.environ, env, clear=False):
        cfg = load_settings()
    assert cfg.cors_origins == ["http://localhost:5173", "https://prod.example.com"]


def test_invalid_int_env_raises_runtime_error():
    env = {
        "DATABASE_URL": "postgresql://user:pass@localhost:5432/test",
        "LLM_TIMEOUT_SECONDS": "not-a-number",
    }
    with patch.dict(os.environ, env, clear=False):
        with pytest.raises(RuntimeError, match="Invalid configuration"):
            load_settings()


def test_missing_database_url_raises_runtime_error():
    with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
        with pytest.raises(RuntimeError, match="Invalid configuration"):
            load_settings()


def test_configure_logging_attaches_request_id_filter():
    configure_logging("INFO")
    handlers = logging.getLogger().handlers
    assert handlers
    assert any(
        any(isinstance(f, RequestIdLogFilter) for f in h.filters)
        for h in handlers
    )


def test_request_id_contextvar_and_log_filter():
    assert get_request_id() == "-"
    log_filter = RequestIdLogFilter()
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
    token = set_request_id("req-log-xyz")
    try:
        assert log_filter.filter(record) is True
        assert record.request_id == "req-log-xyz"
    finally:
        reset_request_id(token)
    assert get_request_id() == "-"
