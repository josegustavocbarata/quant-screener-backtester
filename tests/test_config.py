"""Testes de validação das dataclasses de configuração."""

import pytest

from financas.config import ConfigAnalise, ConfigBacktest


def test_config_analise_valida_normaliza_tickers():
    cfg = ConfigAnalise(tickers=[" aapl ", "petr4.sa", "AAPL"], intervalo="1wk", moeda_base="brl")
    assert cfg.tickers == ["AAPL", "PETR4.SA"]
    assert cfg.moeda_base == "BRL"


def test_config_analise_rejeita_intervalo_e_moeda_invalidos():
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], intervalo="5m")
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], moeda_base="XYZ")
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=[])


def test_config_backtest_rejeita_custo_negativo_e_smas_invertidas():
    with pytest.raises(ValueError):
        ConfigBacktest(custo=-0.01)
    with pytest.raises(ValueError):
        ConfigBacktest(sma_curta=20, sma_longa=10)
    with pytest.raises(ValueError):
        ConfigBacktest(estrategia="invalida")
