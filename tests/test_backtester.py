"""Testes de integridade do Backtester: métricas, look-ahead, gap de abertura e sanidade vs B&H."""

import numpy as np
import pandas as pd
import pytest

from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester


def _analista_sintetico(fecho, abertura=None, ticker="TEST", intervalo="1wk"):
    idx = fecho.index
    if abertura is None:
        abertura = fecho.copy()
    a = AnalistaQuantitativo([ticker], periodo="3y", intervalo=intervalo, moeda_base="USD")
    a.moeda_efetiva = "USD"
    a.mercado_de = {ticker: "US"}
    a.moeda_de = {ticker: "USD"}
    a.escala_de = {ticker: 1.0}
    a.dados_precos = pd.DataFrame({ticker: fecho}, index=idx)
    a.dados_abertura = pd.DataFrame({ticker: abertura}, index=idx)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    a.taxas_livres = pd.DataFrame({ticker: pd.Series(0.0, index=idx)}, index=idx)
    return a


def test_metricas_retorno_constante_e_drawdown_conhecido():
    idx = pd.date_range("2024-01-01", periods=10, freq="W-MON")
    a = _analista_sintetico(pd.Series(100.0, index=idx))
    bt = Backtester(a, estrategia="sma", custo=0.0, caixa_rende_rf=False)

    ret_const = pd.Series(0.01, index=idx)
    m_const = bt._metricas(ret_const, 0.0)
    assert np.isclose(m_const["vol"], 0.0, atol=1e-12)
    assert np.isnan(m_const["sharpe"])

    # Equity: 1.0 -> 1.2 -> 0.9 -> 1.08 => drawdown máximo de 1.2 para 0.9 = -25%
    ret_dd = pd.Series([0.20, -0.25, 0.20], index=idx[:3])
    m_dd = bt._metricas(ret_dd, 0.0)
    assert np.isclose(m_dd["max_dd"], -0.25, atol=1e-12)


@pytest.mark.parametrize("estrategia", ["sma", "rsi", "sma_rsi"])
def test_sem_look_ahead(estrategia):
    rng = np.random.default_rng(123)
    idx = pd.date_range("2022-01-03", periods=120, freq="W-MON")
    precos = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.002, 0.03, 120)), index=idx)
    a = _analista_sintetico(precos)
    bt = Backtester(a, estrategia=estrategia, sma_curta=5, sma_longa=15)

    corte = 70
    pos_completa = bt._posicao(precos)
    pos_truncada = bt._posicao(precos.iloc[:corte])

    # 1) Posições até t devem ser idênticas na série truncada
    pd.testing.assert_series_equal(pos_completa.iloc[:corte], pos_truncada)

    # 2) Alterar preços futuros (após t) não pode mudar nenhuma posição até t
    precos_alterados = precos.copy()
    precos_alterados.iloc[corte:] *= 3.5
    pos_alterada = bt._posicao(precos_alterados)
    pd.testing.assert_series_equal(pos_completa.iloc[:corte], pos_alterada.iloc[:corte])


def test_execucao_abertura_com_gap_conhecido():
    # 5 barras após warm-up (sma_curta=1, sma_longa=2 -> warmup=2 para rsi_janela=2? rsi_janela=2 => warmup=3)
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    # Fechamentos e aberturas controlados com gap conhecido na barra 4
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 120.0, 132.0, 125.0, 130.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 105.0, 115.0, 126.0, 128.0, 126.0], index=idx)

    a = _analista_sintetico(close, abert)
    a.rsi_janela = 2
    bt = Backtester(a, estrategia="sma", custo=0.0, sma_curta=1, sma_longa=2, caixa_rende_rf=False, execucao="abertura")
    res = bt._rodar_ativo("TEST", min_barras=3)
    assert res is not None

    # Na barra idx[3] (inicio=idx[2]): sinal em idx[2] era 0 (100 > 100 é False), então em idx[3] fica em caixa (ret=0)
    # Em idx[3] fechamento=110 > sma2(105) => sinal=1 => compra na abertura de idx[4] (115) e fecha em 120
    # Retorno em idx[4] = (120 / 115) - 1 (atravessa gap em caixa, compra na abertura e pega intra)
    esperado_idx4 = 120.0 / 115.0 - 1.0
    assert np.isclose(res["estrategia"].loc[idx[4]], esperado_idx4, atol=1e-12)

    # Em idx[5] continua comprado desde idx[4]: atravessa gap (126/120 - 1) e intra (132/126 - 1) = 132/120 - 1
    esperado_idx5 = 132.0 / 120.0 - 1.0
    assert np.isclose(res["estrategia"].loc[idx[5]], esperado_idx5, atol=1e-12)


def test_sanidade_posicao_sempre_1_coincide_com_buy_and_hold():
    idx = pd.date_range("2023-01-02", periods=60, freq="W-MON")
    # Tendência estritamente crescente garante SMA curta > SMA longa durante toda a janela avaliada
    close = pd.Series(np.linspace(100.0, 220.0, 60), index=idx)
    abert = close * 0.995
    a = _analista_sintetico(close, abert)
    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=3,
        sma_longa=10,
        caixa_rende_rf=False,
        execucao="abertura",
    )
    res = bt._rodar_ativo("TEST")
    assert res is not None
    pd.testing.assert_series_equal(res["estrategia"], res["bh"], check_names=False)


@pytest.mark.network
def test_integracao_rede_yahoo_smoke():
    a = AnalistaQuantitativo(["AAPL"], periodo="1y", intervalo="1wk", moeda_base="USD")
    a.extrair_dados()
    df = a.processar_screener()
    assert "AAPL" in df.index
