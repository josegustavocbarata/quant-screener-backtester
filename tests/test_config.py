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


def test_config_backtest_valida_parametros_etapa2():
    cfg = ConfigBacktest(
        stop_loss=0.08,
        trailing_stop=0.10,
        atr_mult=2.5,
        atr_janela=14,
        slippage_base=0.0005,
        impacto_volume=0.1,
        capital_inicial=50_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    assert cfg.stop_loss == 0.08
    assert cfg.trailing_stop == 0.10
    assert cfg.atr_mult == 2.5
    assert cfg.atr_janela == 14
    assert cfg.slippage_base == 0.0005
    assert cfg.impacto_volume == 0.1
    assert cfg.capital_inicial == 50_000.0
    assert cfg.aliquota_ir == 0.15
    assert cfg.isencao_mensal_ir == 20_000.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stop_loss": 0.0},
        {"stop_loss": -0.05},
        {"stop_loss": 1.0},
        {"stop_loss": 1.2},
        {"trailing_stop": 0.0},
        {"trailing_stop": -0.1},
        {"trailing_stop": 1.0},
        {"trailing_stop": 1.5},
        {"atr_mult": 0.0},
        {"atr_mult": -2.0},
        {"atr_janela": 1},
        {"atr_janela": 0},
        {"slippage_base": -0.001},
        {"impacto_volume": -0.01},
        {"capital_inicial": 0.0},
        {"capital_inicial": -100.0},
        {"aliquota_ir": -0.05},
        {"aliquota_ir": 1.0},
        {"aliquota_ir": 1.1},
        {"isencao_mensal_ir": -1.0},
    ],
)
def test_config_backtest_rejeita_parametros_etapa2_invalidos(kwargs):
    with pytest.raises(ValueError):
        ConfigBacktest(**kwargs)
