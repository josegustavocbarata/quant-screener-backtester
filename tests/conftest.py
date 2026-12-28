"""Fixtures globais de isolamento da suíte de testes."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolar_cache_local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isola `FINANCAS_CACHE_DIR` por teste para não ler nem sujar `.cache/financas` no disco real."""
    cache_dir = tmp_path / "cache_test"
    monkeypatch.setenv("FINANCAS_CACHE_DIR", str(cache_dir))
    return cache_dir
