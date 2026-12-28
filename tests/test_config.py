"""Testes de validação das dataclasses de configuração."""

import numpy as np
import pandas as pd
import pytest

from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester
from financas.config import ConfigAnalise, ConfigBacktest, ConfigWalkForward, carregar_config_yaml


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


def test_config_analise_rejeita_tickers_malformados_periodo_e_taxas_invalidas():
    """Achado #7: rejeita string única, None em tickers, periodo inválido e taxas não finitas/complexas."""
    with pytest.raises(ValueError):
        ConfigAnalise(tickers="AAPL")
    with pytest.raises(ValueError):
        AnalistaQuantitativo("AAPL")
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=[None])
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], periodo="")
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], periodo="invalido")
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], taxas_livres_manuais={"BRL": -150.0})
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], taxas_livres_manuais={"BRL": float("nan")})
    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], cache_ttl_horas=float("inf"))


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
        {"custo": float("nan")},
        {"custo": float("inf")},
        {"custo": 1.0},
        {"custo": 1.5},
        {"slippage_base": float("nan")},
        {"slippage_base": float("inf")},
        {"slippage_base": 1.0},
        {"custo": 0.6, "slippage_base": 0.5},
        {"rsi_entrada": 80.0, "rsi_saida": 20.0},
        {"rsi_entrada": 50.0, "rsi_saida": 50.0},
        {"rsi_entrada": -5.0},
        {"rsi_saida": 105.0},
        {"rsi_entrada": float("nan")},
        {"capital_inicial": float("inf")},
        {"atr_mult": float("inf")},
        {"impacto_volume": float("inf")},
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


def test_backtester_rejeita_sobrescrita_parcial_invertida_sma_e_rsi():
    """Achado #7: Backtester deve revalidar sma_curta < sma_longa e rsi_entrada < rsi_saida após defaults."""
    idx = pd.date_range("2024-01-01", periods=60, freq="W-MON")
    a = AnalistaQuantitativo(["AAA"], periodo="2y", intervalo="1wk", moeda_base="USD")
    a.dados_precos = pd.DataFrame({"AAA": np.linspace(100.0, 150.0, 60)}, index=idx)
    a.dados_abertura = a.dados_precos.copy()
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_precos.copy()

    # Em 1wk o default é sma_curta=10, sma_longa=40
    with pytest.raises(ValueError):
        Backtester(a, sma_curta=50)
    with pytest.raises(ValueError):
        Backtester(a, sma_longa=5)
    # Em sma_rsi o default é rsi_entrada=45, rsi_saida=65
    with pytest.raises(ValueError):
        Backtester(a, estrategia="sma_rsi", rsi_entrada=70.0)
    with pytest.raises(ValueError):
        Backtester(a, estrategia="sma_rsi", rsi_saida=40.0)


def test_carregar_config_yaml_com_secoes_nulas(tmp_path):
    """Achado #7: YAML com `analise: null` deve levantar ValueError claro e `backtest: null` usar defaults."""
    yaml_analise_null = tmp_path / "analise_null.yaml"
    yaml_analise_null.write_text("analise: null\nbacktest: null\n", encoding="utf-8")
    with pytest.raises(ValueError):
        carregar_config_yaml(yaml_analise_null)

    yaml_bt_null = tmp_path / "bt_null.yaml"
    yaml_bt_null.write_text("analise:\n  tickers:\n    - AAPL\nbacktest: null\n", encoding="utf-8")
    cfg_a, cfg_b = carregar_config_yaml(yaml_bt_null)
    assert cfg_a.tickers == ["AAPL"]
    assert cfg_b.estrategia == "sma_rsi"


def test_config_walkforward_rejeita_passo_maior_que_janela_teste():
    """B1: passo > janela_teste criaria lacunas na curva OOS e deve ser rejeitado."""
    with pytest.raises(ValueError, match="passo"):
        ConfigWalkForward(janela_treino=40, janela_teste=10, passo=15)

    cfg_contiguo = ConfigWalkForward(janela_treino=40, janela_teste=10, passo=10)
    assert cfg_contiguo.passo == 10
    cfg_sobreposto = ConfigWalkForward(janela_treino=40, janela_teste=10, passo=5)
    assert cfg_sobreposto.passo == 5
