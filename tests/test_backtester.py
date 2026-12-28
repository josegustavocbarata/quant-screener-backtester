"""Testes de integridade do Backtester: métricas, look-ahead, gap de abertura e sanidade vs B&H."""

import logging

import numpy as np
import pandas as pd
import pytest

from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester
from financas.config import ConfigBacktest


def _analista_sintetico(
    fecho,
    abertura=None,
    maxima=None,
    minima=None,
    volume=None,
    ticker="TEST",
    intervalo="1wk",
):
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
    if maxima is not None:
        a.dados_maxima = pd.DataFrame({ticker: maxima}, index=idx)
        a.maxima_nativa = a.dados_maxima.copy()
    if minima is not None:
        a.dados_minima = pd.DataFrame({ticker: minima}, index=idx)
        a.minima_nativa = a.dados_minima.copy()
    if volume is not None:
        a.dados_volume = pd.DataFrame({ticker: volume}, index=idx)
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


def test_stop_loss_fixo_intrabarra_e_cooldown():
    idx = pd.date_range("2025-01-06", periods=10, freq="W-MON")
    # sma_curta=1, sma_longa=2 => pos=1 sempre que close[k] > close[k-1]
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 112.0, 115.0, 120.0, 118.0, 125.0, 130.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 112.0, 115.0, 120.0, 118.0, 125.0], index=idx)
    maxima = pd.Series([100.0, 100.0, 100.0, 110.0, 112.0, 115.0, 120.0, 120.0, 125.0, 130.0], index=idx)
    minima = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 85.0, 115.0, 118.0, 118.0, 125.0], index=idx)

    a = _analista_sintetico(close, abert, maxima, minima)
    a.rsi_janela = 2
    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        stop_loss=0.10,
    )
    res = bt._rodar_ativo("TEST", min_barras=3)
    assert res is not None

    # Compra em idx[4] a 100 (gatilho=90). Em idx[5] abre a 112 e cai intrabarra a 85 -> sai em 90.
    assert res["stops"] == 1
    assert res["trades"] == 2
    assert np.isclose(res["vendas"].loc[idx[5]], 90.0, atol=1e-12)
    assert np.isclose(res["estrategia"].loc[idx[4]], 112.0 / 100.0 - 1.0, atol=1e-12)
    assert np.isclose(res["estrategia"].loc[idx[5]], 90.0 / 112.0 - 1.0, atol=1e-12)
    # Em idx[6] e idx[7] sinal ainda é 1 -> cool-down mantém em caixa (retorno 0)
    assert np.isclose(res["estrategia"].loc[idx[6]], 0.0, atol=1e-12)
    assert np.isclose(res["estrategia"].loc[idx[7]], 0.0, atol=1e-12)
    # Em idx[7] close 118 < 120 fecha sinal (pos=0) -> idx[8] limpa cool-down e gera novo sinal
    assert np.isclose(res["estrategia"].loc[idx[8]], 0.0, atol=1e-12)
    # Em idx[9] reentra a 125 e fecha em 130
    assert np.isclose(res["compras"].loc[idx[9]], 125.0, atol=1e-12)
    assert np.isclose(res["estrategia"].loc[idx[9]], 130.0 / 125.0 - 1.0, atol=1e-12)
    # 7 barras na janela (idx[3..9]): investido apenas em idx[4] e idx[9] (barra do stop idx[5] zera posição)
    assert np.isclose(res["tempo_investido"], 2.0 / 7.0, atol=1e-12)


def test_stop_loss_gap_abertura_abaixo_do_gatilho():
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 112.0, 115.0, 120.0, 125.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 82.0, 115.0, 120.0], index=idx)
    maxima = np.maximum(close, abert)
    minima = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 80.0, 115.0, 120.0], index=idx)

    a = _analista_sintetico(close, abert, maxima, minima)
    a.rsi_janela = 2
    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        stop_loss=0.10,
    )
    res = bt._rodar_ativo("TEST", min_barras=3)
    assert res is not None
    # Gatilho=90, mas abertura em idx[5] é 82 (gap abaixo) -> saída na abertura (82)
    assert res["stops"] == 1
    assert np.isclose(res["vendas"].loc[idx[5]], 82.0, atol=1e-12)
    assert np.isclose(res["estrategia"].loc[idx[5]], 82.0 / 112.0 - 1.0, atol=1e-12)


def test_trailing_stop_acompanha_pico_do_trade():
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 112.0, 140.0, 144.0, 148.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 115.0, 142.0, 144.0], index=idx)
    maxima = pd.Series([100.0, 100.0, 100.0, 110.0, 120.0, 150.0, 145.0, 148.0], index=idx)
    minima = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 112.0, 130.0, 144.0], index=idx)

    a = _analista_sintetico(close, abert, maxima, minima)
    a.rsi_janela = 2
    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        trailing_stop=0.10,
    )
    res = bt._rodar_ativo("TEST", min_barras=3)
    assert res is not None

    # Compra em idx[4] a 100 -> pico vira 120; em idx[5] gatilho=108 (min 112 sobrevive) -> pico vira 150.
    # Em idx[6] gatilho=150*0.9=135 -> min=130 aciona trailing stop em 135.
    assert res["stops"] == 1
    assert np.isclose(res["vendas"].loc[idx[6]], 135.0, atol=1e-12)
    assert np.isclose(res["estrategia"].loc[idx[6]], 135.0 / 140.0 - 1.0, atol=1e-12)
    equity_final = (1.0 + res["estrategia"]).prod()
    assert np.isclose(equity_final, 1.35, atol=1e-12)


def test_atr_stop_usa_atr_barra_anterior_sem_look_ahead():
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    close = pd.Series([100.0, 100.0, 100.0, 102.0, 104.0, 105.0, 106.0, 107.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 102.0, 104.0, 105.0, 106.0], index=idx)
    # Até idx[4], TR = 2.0 constante => ATR[4] = 2.0 exato.
    # Em idx[5], máxima dispara para 130 (alterando ATR[5]), mas gatilho deve usar ATR[4] = 2.0 e pico[4] = 104.
    maxima = pd.Series([101.0, 101.0, 101.0, 102.0, 104.0, 130.0, 106.0, 107.0], index=idx)
    minima = pd.Series([99.0, 99.0, 99.0, 100.0, 102.0, 99.0, 105.0, 106.0], index=idx)

    a = _analista_sintetico(close, abert, maxima, minima)
    a.rsi_janela = 2
    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        atr_mult=2.0,
        atr_janela=3,
    )
    res = bt._rodar_ativo("TEST", min_barras=3)
    assert res is not None

    # Em idx[5]: pico_trade=104, ATR[t-1]=2.0 => gatilho = 104 - 2*2 = 100.0; min=99 <= 100 -> sai em 100.0
    assert res["stops"] == 1
    assert np.isclose(res["vendas"].loc[idx[5]], 100.0, atol=1e-12)
    assert np.isclose(res["estrategia"].loc[idx[5]], 100.0 / 104.0 - 1.0, atol=1e-12)

    # Alterar máxima da própria barra idx[5] (que só fecha em t) não pode alterar a saída em idx[5]
    maxima_alt = maxima.copy()
    maxima_alt.loc[idx[5]] = 250.0
    a_alt = _analista_sintetico(close, abert, maxima_alt, minima)
    a_alt.rsi_janela = 2
    bt_alt = Backtester(
        a_alt,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        atr_mult=2.0,
        atr_janela=3,
    )
    res_alt = bt_alt._rodar_ativo("TEST", min_barras=3)
    assert res_alt is not None
    assert np.isclose(res_alt["vendas"].loc[idx[5]], 100.0, atol=1e-12)
    assert np.isclose(res_alt["estrategia"].loc[idx[5]], res["estrategia"].loc[idx[5]], atol=1e-12)


def test_slippage_proporcional_ao_volume():
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 110.0, 105.0, 105.0, 105.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 100.0, 100.0], index=idx)

    vol_alto = pd.Series(1_000_000.0, index=idx)
    vol_baixo = pd.Series(2_000.0, index=idx)

    a_liq = _analista_sintetico(close, abert, volume=vol_alto)
    a_liq.rsi_janela = 2
    a_iliq = _analista_sintetico(close, abert, volume=vol_baixo)
    a_iliq.rsi_janela = 2

    params = dict(
        estrategia="sma",
        custo=0.001,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        slippage_base=0.002,
        impacto_volume=0.1,
        capital_inicial=100_000.0,
    )
    res_liq = Backtester(a_liq, **params)._rodar_ativo("TEST", min_barras=3)
    res_iliq = Backtester(a_iliq, **params)._rodar_ativo("TEST", min_barras=3)
    assert res_liq is not None and res_iliq is not None

    # Em idx[4]: compra a 100 e fecha em 110.
    # Liquidez alta: vol_fin = 100_000_000 => taxa = 0.001 + 0.002 + 0.1 * (100_000 / 100_000_000) = 0.0031
    # Liquidez baixa: vol_fin = 200_000 => taxa = 0.001 + 0.002 + 0.1 * (100_000 / 200_000) = 0.053
    esperado_liq = (1.0 - 0.0031) * (110.0 / 100.0) - 1.0
    esperado_iliq = (1.0 - 0.053) * (110.0 / 100.0) - 1.0
    assert np.isclose(res_liq["estrategia"].loc[idx[4]], esperado_liq, atol=1e-12)
    assert np.isclose(res_iliq["estrategia"].loc[idx[4]], esperado_iliq, atol=1e-12)
    assert res_iliq["m_est"]["total"] < res_liq["m_est"]["total"]


def test_ir_compensacao_prejuizo_e_isencao_mensal():
    # Datas em meses distintos para isolar apuração mensal
    idx = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio (pos=0)
            "2025-01-07",  # sinal compra trade 1 (close 110 > 100)
            "2025-01-08",  # compra trade 1 a 100; fecha em 95 -> pos=0 (95 < 110)
            "2025-01-15",  # vende trade 1 na abertura a 90 (prejuizo -10%); fecha 90 -> pos=0
            "2025-02-03",  # sinal compra trade 2 (close 95 > 90)
            "2025-02-04",  # compra trade 2 a 90; fecha 105 -> pos=1
            "2025-02-05",  # fecha 100 < 105 -> pos=0 (sinal venda)
            "2025-02-10",  # vende trade 2 na abertura a 105 (lucro +15% sobre 90k -> 105k)
        ]
    )
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 95.0, 90.0, 95.0, 105.0, 100.0, 100.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 90.0, 90.0, 90.0, 105.0, 105.0], index=idx)

    a = _analista_sintetico(close, abert, intervalo="1d")
    a.rsi_janela = 2

    # 1) Compensação de prejuízo acumulado sem isenção mensal:
    # Trade 1: 100_000 -> 90_000 (prejuízo = 10_000, IR = 0)
    # Trade 2: 90_000 -> 105_000 (lucro = 15_000; compensa 10_000 => base = 5_000; IR 15% = 750)
    bt_comp = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=100_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=0.0,
    )
    res_comp = bt_comp._rodar_ativo("TEST", min_barras=3)
    assert res_comp is not None
    assert np.isclose(res_comp["ir_pago"], 750.0, atol=1e-9)
    equity_comp = 100_000.0 * (1.0 + res_comp["estrategia"]).prod()
    assert np.isclose(equity_comp, 104_250.0, atol=1e-9)

    # 2) Isenção mensal (restrita a ativos BR .SA em BRL): dois trades lucrativos em meses diferentes
    idx_is = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio
            "2025-01-07",  # sinal compra 1 (110 > 100)
            "2025-01-08",  # compra 1 a 100; fecha 105 (< 110 -> pos=0)
            "2025-01-15",  # vende 1 na abertura a 120 (venda=18_000 <= 20_000 => ISENTO); fecha 100 (pos=0)
            "2025-02-03",  # sinal compra 2 (125 > 100)
            "2025-02-04",  # compra 2 a 100; fecha 110 (< 125 -> pos=0)
            "2025-02-10",  # vende 2 na abertura a 125 (venda=22_500 > 20_000 => TRIBUTADO)
        ]
    )
    close_is = pd.Series([100.0, 100.0, 100.0, 110.0, 105.0, 100.0, 125.0, 110.0, 110.0], index=idx_is)
    abert_is = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 100.0, 100.0, 125.0], index=idx_is)
    a_is = _analista_sintetico(close_is, abert_is, ticker="PETR4.SA", intervalo="1d")
    a_is.moeda_efetiva = "BRL"
    a_is.mercado_de = {"PETR4.SA": "BR"}
    a_is.moeda_de = {"PETR4.SA": "BRL"}
    a_is.rsi_janela = 2

    # Capital inicial 15_000 BRL:
    # Trade 1 (Jan): 15_000 -> 18_000 (venda 18_000 <= 20_000 => isento para .SA, IR = 0)
    # Trade 2 (Fev): 18_000 -> 22_500 (venda 22_500 > 20_000 => lucro 4_500 * 15% = 675)
    bt_is = Backtester(
        a_is,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=15_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    res_is = bt_is._rodar_ativo("PETR4.SA", min_barras=3)
    assert res_is is not None
    assert np.isclose(res_is["ir_pago"], 675.0, atol=1e-9)
    equity_is = 15_000.0 * (1.0 + res_is["estrategia"]).prod()
    assert np.isclose(equity_is, 21_825.0, atol=1e-9)

    # 2b) Prejuízo no mesmo mês de um lucro anterior (estourando o limite mensal de vendas)
    # consolida o resultado líquido mensal (+3_000 - 1_800 = +1_200) e cobra IR sobre o lucro líquido do mês,
    # sem contaminar ret_trades individuais.
    idx_pm = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio (pos=0)
            "2025-01-07",  # sinal compra 1 (110 > 100)
            "2025-01-08",  # compra 1 a 100; fecha 105 (< 110 -> pos=0)
            "2025-01-09",  # vende 1 a 120 (venda=18_000 <= 20_000 -> lucro +3_000); fecha 120 (> 105 -> pos=1)
            "2025-01-10",  # compra 2 a 120; fecha 115 (< 120 -> pos=0)
            "2025-01-13",  # vende 2 a 108 (venda=16_200, mês=34_200 > 20_000, prejuízo -1_800 -> líquido +1_200)
        ]
    )
    close_pm = pd.Series([100.0, 100.0, 100.0, 110.0, 105.0, 120.0, 115.0, 108.0], index=idx_pm)
    abert_pm = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 120.0, 108.0], index=idx_pm)
    a_pm = _analista_sintetico(close_pm, abert_pm, intervalo="1d")
    a_pm.rsi_janela = 2
    bt_pm = Backtester(
        a_pm,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=15_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    res_pm = bt_pm._rodar_ativo("TEST", min_barras=3)
    assert res_pm is not None
    # Resultado líquido de janeiro = +3_000 - 1_800 = +1_200; vendas = 34_200 > 20_000 => IR = 180
    assert np.isclose(res_pm["ir_pago"], 180.0, atol=1e-9)
    equity_pm = 15_000.0 * (1.0 + res_pm["estrategia"]).prod()
    assert np.isclose(equity_pm, 16_020.0, atol=1e-9)
    # ret_trades individuais permanecem +20% e -10% (win_rate=50%, payoff=2.0)
    assert np.isclose(res_pm["win_rate"], 50.0, atol=1e-9)
    assert np.isclose(res_pm["payoff"], 2.0, atol=1e-9)

    # 3) Múltiplos stops simultâneos: saída ocorre no maior gatilho ativo
    idx_m = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    close_m = pd.Series([100.0, 100.0, 100.0, 110.0, 120.0, 125.0, 130.0, 135.0], index=idx_m)
    abert_m = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 125.0, 130.0], index=idx_m)
    max_m = pd.Series([100.0, 100.0, 100.0, 110.0, 120.0, 125.0, 130.0, 135.0], index=idx_m)
    min_m = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 125.0, 130.0], index=idx_m)
    a_m = _analista_sintetico(close_m, abert_m, max_m, min_m)
    a_m.rsi_janela = 2
    # Compra em idx_m[4] a 100 -> pico vira 120.
    # Em idx_m[5]: stop_loss=10% => 90; trailing_stop=5% => 120*0.95 = 114 (maior gatilho).
    # min_m[5]=100 <= 114 => deve sair exatamente em 114.
    bt_m = Backtester(
        a_m,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        stop_loss=0.10,
        trailing_stop=0.05,
    )
    res_m = bt_m._rodar_ativo("TEST", min_barras=3)
    assert res_m is not None
    assert res_m["stops"] == 1
    assert np.isclose(res_m["vendas"].loc[idx_m[5]], 114.0, atol=1e-12)


def test_compatibilidade_colunas_stops_ir_e_equivalencia_vetorizado():
    rng = np.random.default_rng(42)
    idx = pd.date_range("2022-01-03", periods=80, freq="W-MON")
    close = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.003, 0.025, 80)), index=idx)
    abert = close * (1.0 + rng.normal(0.0, 0.005, 80))
    a = _analista_sintetico(close, abert)

    bt_vet = Backtester(a, estrategia="sma", custo=0.001, sma_curta=4, sma_longa=12, caixa_rende_rf=False)
    df_vet = bt_vet.executar()
    assert "Stops" in df_vet.columns
    assert "IR_Pago" in df_vet.columns
    assert df_vet.loc["TEST", "Stops"] == 0
    assert df_vet.loc["TEST", "IR_Pago"] == 0.0

    # Motor de eventos com stop inalcançável (99%) deve coincidir exatamente com o vetorizado
    cfg = ConfigBacktest(
        estrategia="sma",
        custo=0.001,
        sma_curta=4,
        sma_longa=12,
        caixa_rende_rf=False,
        stop_loss=0.99,
    )
    bt_ev = Backtester.de_config(a, cfg)
    bt_ev.executar()
    pd.testing.assert_series_equal(
        bt_vet.resultados["TEST"]["estrategia"],
        bt_ev.resultados["TEST"]["estrategia"],
        atol=1e-12,
    )

    df_comp, _ = Backtester.comparar_estrategias(
        a, custo=0.001, sma_curta=4, sma_longa=12, caixa_rende_rf=False, stop_loss=0.10, aliquota_ir=0.15
    )
    assert "Stops" in df_comp.columns
    assert "IR_Pago" in df_comp.columns


def test_carteira_soma_ir_pago_dos_ativos():
    idx = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio (pos=0)
            "2025-01-07",  # sinal compra (close > 100)
            "2025-01-08",  # compra na abertura a 100; fecha abaixo do anterior -> pos=0
            "2025-01-09",  # vende na abertura com lucro (AAA: 120 -> IR 3_000; BBB: 110 -> IR 1_500)
            "2025-01-10",
        ]
    )
    close_df = pd.DataFrame(
        {
            "AAA": [100.0, 100.0, 100.0, 110.0, 105.0, 105.0, 105.0],
            "BBB": [100.0, 100.0, 100.0, 108.0, 104.0, 104.0, 104.0],
        },
        index=idx,
    )
    abert_df = pd.DataFrame(
        {
            "AAA": [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 105.0],
            "BBB": [100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 104.0],
        },
        index=idx,
    )
    a = AnalistaQuantitativo(["AAA", "BBB"], periodo="3y", intervalo="1d", moeda_base="USD")
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAA": "US", "BBB": "US"}
    a.moeda_de = {"AAA": "USD", "BBB": "USD"}
    a.escala_de = {"AAA": 1.0, "BBB": 1.0}
    a.dados_precos = close_df
    a.dados_abertura = abert_df
    a.precos_nativos = close_df.copy()
    a.abertura_nativa = abert_df.copy()
    a.taxas_livres = pd.DataFrame(0.0, index=idx, columns=["AAA", "BBB"])
    a.rsi_janela = 2

    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=100_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=0.0,
    )
    df = bt.executar(min_barras=3)
    assert "CARTEIRA (peso igual)" in df.index
    assert np.isclose(df.loc["AAA", "IR_Pago"], 3_000.0, atol=1e-9)
    assert np.isclose(df.loc["BBB", "IR_Pago"], 1_500.0, atol=1e-9)
    # Na CARTEIRA cada ativo opera com capital_inicial / 2 (50k):
    # AAA lucra 10k (IR 1.500) + BBB lucra 5k (IR 750) -> IR consolidado = 2.250
    assert np.isclose(df.loc["CARTEIRA (peso igual)", "IR_Pago"], 2_250.0, atol=1e-9)


def test_max_dd_duracao_recuperada_e_aberta_ate_final():
    idx = pd.date_range("2024-01-01", periods=10, freq="W-MON")
    a = _analista_sintetico(pd.Series(100.0, index=idx))
    bt = Backtester(a, estrategia="sma", custo=0.0, caixa_rende_rf=False)

    # 1) Sem drawdown: apenas altas -> duração 0
    m_alta = bt._metricas(pd.Series([0.05, 0.05, 0.05], index=idx[:3]), 0.0)
    assert m_alta["max_dd_duracao"] == 0

    # 2) Drawdown recuperado: 1.0 -> 1.20 (pico) -> 0.90 (1) -> 0.99 (2) -> 1.287 (recupera) -> 1.35
    ret_rec = pd.Series([0.20, -0.25, 0.10, 0.30, 0.05], index=idx[:5])
    m_rec = bt._metricas(ret_rec, 0.0)
    assert m_rec["max_dd_duracao"] == 2

    # 3) Dois drawdowns: primeiro recuperado (1 barra), segundo aberto até o fim (4 barras)
    ret_aberto = pd.Series([0.20, -0.10, 0.20, -0.20, 0.05, -0.05, 0.02], index=idx[:7])
    m_aberto = bt._metricas(ret_aberto, 0.0)
    assert m_aberto["max_dd_duracao"] == 4

    # 4) Queda desde a 1ª barra abaixo do patrimônio inicial (1.0) sem recuperação
    ret_ini = pd.Series([-0.10, 0.05, -0.02], index=idx[:3])
    m_ini = bt._metricas(ret_ini, 0.0)
    assert m_ini["max_dd_duracao"] == 3


def test_turnover_anual_conhecido_vetorizado_e_eventos():
    # 13 barras totais; rsi_janela=2, sma_curta=1, sma_longa=2 => inicio = idx[2], janela = 10 barras (idx[3..12])
    idx = pd.date_range("2025-01-06", periods=13, freq="W-MON")
    # pos[k] = 1 quando close[k] > close[k-1]
    # idx[2]=100 (pos=0)
    # idx[3]=110 (pos=1) -> entra em idx[4] (+1 troca)
    # idx[4]=115 (pos=1) -> mantém em idx[5]
    # idx[5]=105 (pos=0) -> sai em idx[6] (+1 troca)
    # idx[6]=100 (pos=0) -> caixa em idx[7]
    # idx[7]=110 (pos=1) -> entra em idx[8] (+1 troca)
    # idx[8..12] crescentes -> mantém comprado até o fim
    # Total na janela de 10 barras = 3 trocas => turnover_anual = (3 / 10) * 52 = 15.6
    close = pd.Series(
        [100.0, 100.0, 100.0, 110.0, 115.0, 105.0, 100.0, 110.0, 112.0, 114.0, 116.0, 118.0, 120.0],
        index=idx,
    )
    abert = close.shift(1).fillna(100.0)
    a = _analista_sintetico(close, abert)
    a.rsi_janela = 2

    bt_vet = Backtester(
        a, estrategia="sma", custo=0.0, sma_curta=1, sma_longa=2, caixa_rende_rf=False, execucao="abertura"
    )
    df_vet = bt_vet.executar(min_barras=5)
    assert np.isclose(bt_vet.resultados["TEST"]["turnover_anual"], 15.6, atol=1e-12)
    assert np.isclose(df_vet.loc["TEST", "Turnover_Anual"], 15.6, atol=1e-2)

    # Motor de eventos sem acionar stop deve produzir o mesmo turnover exato
    bt_ev = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        stop_loss=0.99,
    )
    df_ev = bt_ev.executar(min_barras=5)
    assert np.isclose(bt_ev.resultados["TEST"]["turnover_anual"], 15.6, atol=1e-12)
    assert np.isclose(df_ev.loc["TEST", "Turnover_Anual"], 15.6, atol=1e-2)

    # Motor de eventos com stop acionado contabiliza também a saída por stop como troca
    minima = close.copy()
    minima.loc[idx[9]] = 80.0  # aciona stop_loss=0.10 na 2ª entrada (abertura idx[8]=110 -> gatilho=99)
    a_stop = _analista_sintetico(close, abert, maxima=close.copy(), minima=minima)
    a_stop.rsi_janela = 2
    bt_stop = Backtester(
        a_stop,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        stop_loss=0.10,
    )
    bt_stop.executar(min_barras=5)
    # 2 entradas + 1 saída por sinal + 1 saída por stop = 4 trocas em 10 barras => (4 / 10) * 52 = 20.8
    assert bt_stop.resultados["TEST"]["stops"] == 1
    assert np.isclose(bt_stop.resultados["TEST"]["turnover_anual"], 20.8, atol=1e-12)


def test_metricas_benchmark_com_e_sem_benchmark_e_carteira():
    idx = pd.date_range("2023-01-02", periods=60, freq="W-MON")
    rng = np.random.default_rng(55)
    ret_bench = pd.Series(0.004 + rng.normal(0.0, 0.012, len(idx)), index=idx)
    bench_precos = pd.Series(100.0 * np.cumprod(1.0 + ret_bench.values), index=idx)

    # Dois ativos em tendência crescente com retornos proporcionais ao benchmark + alfa positivo
    ret_a = np.maximum(0.002, 1.5 * ret_bench.values + 0.004)
    ret_b = np.maximum(0.001, 0.5 * ret_bench.values + 0.002)
    close_df = pd.DataFrame(
        {
            "AAA": 100.0 * np.cumprod(1.0 + ret_a),
            "BBB": 100.0 * np.cumprod(1.0 + ret_b),
        },
        index=idx,
    )
    a = AnalistaQuantitativo(["AAA", "BBB"], periodo="2y", intervalo="1wk", moeda_base="USD")
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAA": "US", "BBB": "US"}
    a.moeda_de = {"AAA": "USD", "BBB": "USD"}
    a.escala_de = {"AAA": 1.0, "BBB": 1.0}
    a.dados_precos = close_df
    a.dados_abertura = close_df.copy()
    a.precos_nativos = close_df.copy()
    a.abertura_nativa = close_df.copy()
    a.taxas_livres = pd.DataFrame(0.0, index=idx, columns=["AAA", "BBB"])

    # 1) Sem benchmark carregado: não quebra e colunas de benchmark ficam NaN
    bt_sem = Backtester(
        a, estrategia="sma", custo=0.0, sma_curta=3, sma_longa=8, caixa_rende_rf=False, execucao="fechamento"
    )
    df_sem = bt_sem.executar()
    novas_cols = [
        "MaxDD_Duracao_Estrat",
        "MaxDD_Duracao_BH",
        "Turnover_Anual",
        "Excesso_Bench_%",
        "Info_Ratio",
        "Beta_Bench",
    ]
    for col in novas_cols:
        assert col in df_sem.columns
    assert "CARTEIRA (peso igual)" in df_sem.index
    assert df_sem["Excesso_Bench_%"].isna().all()
    assert df_sem["Info_Ratio"].isna().all()
    assert df_sem["Beta_Bench"].isna().all()
    assert df_sem["MaxDD_Duracao_Estrat"].notna().all()
    assert df_sem["Turnover_Anual"].notna().all()

    # 2) Com benchmark disponível (^GSPC): calcula excesso, IR e beta para ativos e carteira
    a.precos_benchmarks = pd.DataFrame({"^GSPC": bench_precos}, index=idx)
    bt_com = Backtester(
        a, estrategia="sma", custo=0.0, sma_curta=3, sma_longa=8, caixa_rende_rf=False, execucao="fechamento"
    )
    df_com = bt_com.executar()
    assert df_com["Excesso_Bench_%"].notna().all()
    assert df_com["Info_Ratio"].notna().all()
    assert df_com["Beta_Bench"].notna().all()
    assert df_com.loc["AAA", "Beta_Bench"] > df_com.loc["BBB", "Beta_Bench"]
    assert df_com.loc["CARTEIRA (peso igual)", "Excesso_Bench_%"] > 0.0

    # 3) comparar_estrategias também expõe as novas colunas sem quebrar
    df_comp, _ = Backtester.comparar_estrategias(
        a, custo=0.0, sma_curta=3, sma_longa=8, caixa_rende_rf=False, execucao="fechamento"
    )
    for col in novas_cols:
        assert col in df_comp.columns


def test_backtester_avaliar_significancia():
    idx = pd.date_range("2022-01-03", periods=100, freq="W-MON")
    rng = np.random.default_rng(17)
    close_df = pd.DataFrame(
        {
            "AAA": 100.0 * np.cumprod(1.0 + rng.normal(0.01, 0.01, len(idx))),
            "BBB": 100.0 * np.cumprod(1.0 + rng.normal(0.008, 0.012, len(idx))),
        },
        index=idx,
    )
    a = AnalistaQuantitativo(["AAA", "BBB"], periodo="2y", intervalo="1wk", moeda_base="USD")
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAA": "US", "BBB": "US"}
    a.moeda_de = {"AAA": "USD", "BBB": "USD"}
    a.escala_de = {"AAA": 1.0, "BBB": 1.0}
    a.dados_precos = close_df
    a.dados_abertura = close_df.copy()
    a.precos_nativos = close_df.copy()
    a.abertura_nativa = close_df.copy()
    a.taxas_livres = pd.DataFrame(0.0, index=idx, columns=["AAA", "BBB"])

    bt = Backtester(a, estrategia="sma", custo=0.0, sma_curta=3, sma_longa=8, caixa_rende_rf=False)
    with pytest.raises(ValueError):
        bt.avaliar_significancia()

    bt.executar()
    sig1 = bt.avaliar_significancia(n_amostras=300, seed=42)
    sig2 = bt.avaliar_significancia(n_amostras=300, seed=42)

    pd.testing.assert_frame_equal(sig1, sig2)
    assert list(sig1.index) == ["AAA", "BBB", "CARTEIRA (peso igual)"]
    assert list(sig1.columns) == ["Sharpe_Obs", "IC_Inf", "IC_Sup", "P_Valor", "Tamanho_Bloco"]
    assert np.isclose(sig1.loc["AAA", "Sharpe_Obs"], bt.resultados["AAA"]["m_est"]["sharpe"], atol=1e-12)
    assert (sig1["IC_Inf"] <= sig1["IC_Sup"]).all()


def test_carteira_calendarios_distintos_b3_eua_preserva_retornos_sem_ffill_ohlc(monkeypatch):
    """Achado #1: CARTEIRA (B3 x EUA em 1d) preserva saltos em feriados sem dropna nem ffill nos OHLC."""
    idx = pd.bdate_range("2025-01-02", periods=30)
    feriado_us = idx[15]  # EUA fechado, B3 sobe +20%
    feriado_b3 = idx[20]  # B3 fechada, EUA sobe +25%

    # Tendência estritamente crescente garante sinal SMA=1 durante toda a janela após warmup
    petr_c = pd.Series(30.0 * np.cumprod(np.full(len(idx), 1.005)), index=idx)
    aapl_c = pd.Series(100.0 * np.cumprod(np.full(len(idx), 1.005)), index=idx)
    bvsp_c = pd.Series(100_000.0 * np.cumprod(np.full(len(idx), 1.002)), index=idx)
    gspc_c = pd.Series(5_000.0 * np.cumprod(np.full(len(idx), 1.002)), index=idx)

    petr_c.loc[feriado_us:] *= 1.20
    bvsp_c.loc[feriado_us:] *= 1.10
    aapl_c.loc[feriado_b3:] *= 1.25
    gspc_c.loc[feriado_b3:] *= 1.12

    aapl_c.loc[feriado_us] = np.nan
    gspc_c.loc[feriado_us] = np.nan
    petr_c.loc[feriado_b3] = np.nan
    bvsp_c.loc[feriado_b3] = np.nan

    close_df = pd.DataFrame(
        {"PETR4.SA": petr_c, "AAPL": aapl_c, "^BVSP": bvsp_c, "^GSPC": gspc_c},
        index=idx,
    )
    open_df = close_df.copy()
    high_df = close_df * 1.01
    low_df = close_df * 0.99
    vol_df = pd.DataFrame(
        {
            "PETR4.SA": np.where(petr_c.notna(), 10_000_000.0, np.nan),
            "AAPL": np.where(aapl_c.notna(), 20_000_000.0, np.nan),
            "^BVSP": 0.0,
            "^GSPC": 0.0,
        },
        index=idx,
    )
    multi = pd.concat(
        {"Close": close_df, "Open": open_df, "High": high_df, "Low": low_df, "Volume": vol_df},
        axis=1,
    )

    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", lambda *a, **kw: multi)
    monkeypatch.setattr(
        "financas.analista.buscar_infos_paralelo",
        lambda tickers: {"PETR4.SA": {"currency": "BRL"}, "AAPL": {"currency": "USD"}},
    )
    monkeypatch.setattr(
        "financas.analista.baixar_cambios",
        lambda moedas, **kw: (
            {"BRL": pd.Series(0.20, index=idx)},
            {"BRL": pd.Series(0.20, index=idx)},
            [],
        ),
    )

    a = AnalistaQuantitativo(
        tickers=["PETR4.SA", "AAPL"],
        periodo="1y",
        intervalo="1d",
        rsi_janela=3,
        moeda_base="BRL",
        taxas_livres_manuais={"BRL": 0.0},
    )
    a.extrair_dados()

    # Nenhum ffill sintético nos OHLC nativos
    assert pd.isna(a.precos_nativos.loc[feriado_b3, "PETR4.SA"])
    assert pd.isna(a.precos_nativos.loc[feriado_us, "AAPL"])

    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=2,
        sma_longa=5,
        caixa_rende_rf=False,
        execucao="fechamento",
    )
    bt.executar(min_barras=10)
    assert bt.carteira is not None

    # Cada ativo roda somente nos seus pregões reais (sem barra sintética no próprio feriado)
    assert feriado_b3 not in bt.resultados["PETR4.SA"]["estrategia"].index
    assert feriado_us not in bt.resultados["AAPL"]["estrategia"].index

    # A carteira mantém ambos os feriados no calendário unificado (sem dropna sobre retornos)
    ret_cart = bt.carteira["estrategia"]
    assert feriado_us in ret_cart.index
    assert feriado_b3 in ret_cart.index

    # O retorno composto final da carteira deve coincidir exatamente com a média 1/N dos patrimônios
    inicio_comum = max(r["estrategia"].index[0] for r in bt.resultados.values())
    eq_petr = (1.0 + bt.resultados["PETR4.SA"]["estrategia"].loc[inicio_comum:]).prod()
    eq_aapl = (1.0 + bt.resultados["AAPL"]["estrategia"].loc[inicio_comum:]).prod()
    eq_cart_esperado = 0.5 * (eq_petr + eq_aapl)
    eq_cart_obs = (1.0 + ret_cart).prod()
    assert np.isclose(eq_cart_obs, eq_cart_esperado, atol=1e-12)

    # Mesmo princípio preservado em Buy & Hold e Benchmark da carteira
    eq_bh_petr = (1.0 + bt.resultados["PETR4.SA"]["r_bruto"].loc[inicio_comum:]).prod()
    eq_bh_aapl = (1.0 + bt.resultados["AAPL"]["r_bruto"].loc[inicio_comum:]).prod()
    assert np.isclose((1.0 + bt.carteira["bh"]).prod(), 0.5 * (eq_bh_petr + eq_bh_aapl), atol=1e-12)
    assert "benchmark" in bt.carteira
    eq_b_petr = (1.0 + bt.resultados["PETR4.SA"]["benchmark"].dropna().loc[inicio_comum:]).prod()
    eq_b_aapl = (1.0 + bt.resultados["AAPL"]["benchmark"].dropna().loc[inicio_comum:]).prod()
    assert np.isclose((1.0 + bt.carteira["benchmark"]).prod(), 0.5 * (eq_b_petr + eq_b_aapl), atol=1e-12)


def test_ir_apuracao_mensal_lucro_liquido_sem_credito_falso_e_ret_trades_isolado():
    """Achado #2: liquidação mensal consolida lucro/prejuízo do mês sem gerar crédito falso para o mês seguinte."""
    idx = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio (pos=0)
            "2025-01-07",  # sinal compra 1 (110 > 100)
            "2025-01-08",  # compra 1 a 100 (15_000 -> 150 ações); fecha 105 (< 110 -> pos=0)
            "2025-01-09",  # vende 1 a 120 (venda=18_000, lucro=+3_000); fecha 120 (> 105 -> pos=1)
            "2025-01-10",  # compra 2 a 120 (18_000 -> 150 ações); fecha 115 (< 120 -> pos=0)
            "2025-01-13",  # vende 2 a 108 (venda=16_200, prejuízo=-1_800; jan vendas=34_200, liq=+1_200 -> IR=180)
            "2025-02-03",  # sinal compra 3 (112 > 108)
            "2025-02-04",  # compra 3 a 100 (caixa pós-IR=16_020); fecha 105 (< 112 -> pos=0)
            "2025-02-10",  # vende 3 a 130 (venda=20_826 > 20_000, lucro=+4_806 -> IR integral 15%=720.90)
        ]
    )
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 105.0, 120.0, 115.0, 108.0, 112.0, 105.0, 105.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 120.0, 108.0, 108.0, 100.0, 130.0], index=idx)

    a = _analista_sintetico(close, abert, intervalo="1d")
    a.rsi_janela = 2
    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=15_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    res = bt._rodar_ativo("TEST", min_barras=3)
    assert res is not None

    # Janeiro paga 15% de +1_200 = 180 (prejuizo_acumulado fica 0).
    # Fevereiro entra com 16_020 -> vende por 20_826 (+4_806) -> paga 15% integral = 720.90 (sem crédito falso!).
    ir_jan = 180.0
    ir_fev = 0.15 * (16_020.0 * 0.30)
    assert np.isclose(res["ir_pago"], ir_jan + ir_fev, atol=1e-9)

    equity_final = 15_000.0 * (1.0 + res["estrategia"]).prod()
    assert np.isclose(equity_final, 16_020.0 * 1.30 - ir_fev, atol=1e-9)

    # ret_trades individuais: [+20%, -10%, +30%] -> win_rate = 66.67%, payoff = mean(0.20, 0.30) / 0.10 = 2.5
    assert np.isclose(res["win_rate"], (2.0 / 3.0) * 100.0, atol=1e-9)
    assert np.isclose(res["payoff"], 2.5, atol=1e-9)


def test_sem_look_ahead_slippage_volume_e_cambio_stop_intrabarra():
    """Achado #4: slippage por volume usa liquidez causal e stop intrabarra usa câmbio causal (fx_open/fx_prev)."""
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")

    # 1) Salto de volume na própria barra k (idx[4]) com execucao="abertura" em 1wk não pode alterar slippage de k
    close_v = pd.Series([100.0, 100.0, 100.0, 110.0, 110.0, 105.0, 105.0, 105.0], index=idx)
    abert_v = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 100.0, 100.0], index=idx)
    vol_const = pd.Series(2_000.0, index=idx)
    vol_salto_k = vol_const.copy()
    vol_salto_k.loc[idx[4]] = 5_000_000.0  # salto contemporâneo na barra de entrada

    a_v1 = _analista_sintetico(close_v, abert_v, volume=vol_const, intervalo="1wk")
    a_v1.rsi_janela = 2
    a_v2 = _analista_sintetico(close_v, abert_v, volume=vol_salto_k, intervalo="1wk")
    a_v2.rsi_janela = 2

    params_v = dict(
        estrategia="sma",
        custo=0.001,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        slippage_base=0.002,
        impacto_volume=0.1,
        capital_inicial=100_000.0,
    )
    res_v1 = Backtester(a_v1, **params_v)._rodar_ativo("TEST", min_barras=3)
    res_v2 = Backtester(a_v2, **params_v)._rodar_ativo("TEST", min_barras=3)
    assert res_v1 is not None and res_v2 is not None
    # Entrada em idx[4] deve ser idêntica (usa volume anterior = 2_000, nunca o volume futuro de idx[4])
    assert np.isclose(res_v1["estrategia"].loc[idx[4]], res_v2["estrategia"].loc[idx[4]], atol=1e-12)

    # 2) Câmbio em stop intrabarra: alteração de fx_close na barra do stop não pode alterar o preço de saída
    close_n = pd.Series([100.0, 100.0, 100.0, 110.0, 112.0, 115.0, 120.0, 125.0], index=idx)
    abert_n = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 112.0, 115.0, 120.0], index=idx)
    max_n = pd.Series([100.0, 100.0, 100.0, 110.0, 112.0, 115.0, 120.0, 125.0], index=idx)
    min_n = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 85.0, 115.0, 120.0], index=idx)

    fx_open = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0, 5.2, 5.2, 5.2], index=idx)
    fx_close_normal = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0, 5.2, 5.2, 5.2], index=idx)
    fx_close_salto = fx_close_normal.copy()
    fx_close_salto.loc[idx[5]] = 10.0  # câmbio dobra no fechamento da barra do stop

    def _analista_fx(fx_c: pd.Series, com_abertura: bool = True) -> AnalistaQuantitativo:
        an = AnalistaQuantitativo(["AAPL"], periodo="1y", intervalo="1wk", moeda_base="BRL")
        an.moeda_efetiva = "BRL"
        an.mercado_de = {"AAPL": "US"}
        an.moeda_de = {"AAPL": "USD"}
        an.escala_de = {"AAPL": 1.0}
        an.precos_nativos = pd.DataFrame({"AAPL": close_n}, index=idx)
        an.dados_precos = pd.DataFrame({"AAPL": close_n * fx_c}, index=idx)
        if com_abertura:
            an.abertura_nativa = pd.DataFrame({"AAPL": abert_n}, index=idx)
            an.dados_abertura = pd.DataFrame({"AAPL": abert_n * fx_open}, index=idx)
        an.maxima_nativa = pd.DataFrame({"AAPL": max_n}, index=idx)
        an.minima_nativa = pd.DataFrame({"AAPL": min_n}, index=idx)
        an.dados_maxima = pd.DataFrame({"AAPL": max_n * fx_c}, index=idx)
        an.dados_minima = pd.DataFrame({"AAPL": min_n * fx_c}, index=idx)
        an.taxas_livres = pd.DataFrame({"AAPL": pd.Series(0.0, index=idx)}, index=idx)
        an.rsi_janela = 2
        return an

    params_fx = dict(
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        stop_loss=0.10,
    )
    res_fx1 = Backtester(_analista_fx(fx_close_normal), **params_fx)._rodar_ativo("AAPL", min_barras=3)
    res_fx2 = Backtester(_analista_fx(fx_close_salto), **params_fx)._rodar_ativo("AAPL", min_barras=3)
    assert res_fx1 is not None and res_fx2 is not None
    # Stop em idx[5] aciona em gatilho=90; saída em BRL usa fx_open=5.2 -> 468.0 (vs 112*5.0=560.0)
    esperado_stop = (90.0 * 5.2) / (112.0 * 5.0) - 1.0
    assert np.isclose(res_fx1["estrategia"].loc[idx[5]], esperado_stop, atol=1e-12)
    assert np.isclose(res_fx2["estrategia"].loc[idx[5]], esperado_stop, atol=1e-12)

    # Sem abertura (execucao="fechamento"), fallback deve usar fx_prev=5.0, nunca fx_close=10.0
    params_fx_fech = dict(params_fx, execucao="fechamento")
    res_fx_f1 = Backtester(_analista_fx(fx_close_normal, com_abertura=False), **params_fx_fech)._rodar_ativo(
        "AAPL", min_barras=3
    )
    res_fx_f2 = Backtester(_analista_fx(fx_close_salto, com_abertura=False), **params_fx_fech)._rodar_ativo(
        "AAPL", min_barras=3
    )
    assert res_fx_f1 is not None and res_fx_f2 is not None
    assert np.isclose(res_fx_f1["estrategia"].loc[idx[5]], res_fx_f2["estrategia"].loc[idx[5]], atol=1e-12)


def test_slippage_volume_zero_fallback_causal_e_penalidade_conservadora(caplog):
    """Achado #5: Volume == 0 com impacto_volume > 0 não zera slippage; usa fallback causal ou penalidade."""
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 110.0, 105.0, 105.0, 105.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 100.0, 100.0], index=idx)

    vol_const = pd.Series(2_000.0, index=idx)
    vol_com_zeros = vol_const.copy()
    vol_com_zeros.loc[idx[3]] = 0.0
    vol_com_zeros.loc[idx[4]] = 0.0
    vol_tudo_zero = pd.Series(0.0, index=idx)

    params = dict(
        estrategia="sma",
        custo=0.001,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        slippage_base=0.002,
        impacto_volume=0.1,
        capital_inicial=100_000.0,
    )

    # 1) Com histórico positivo anterior (idx[2]=2_000), zeros em idx[3..4] mantêm continuidade causal
    a_const = _analista_sintetico(close, abert, volume=vol_const)
    a_const.rsi_janela = 2
    a_zero = _analista_sintetico(close, abert, volume=vol_com_zeros)
    a_zero.rsi_janela = 2

    res_const = Backtester(a_const, **params)._rodar_ativo("TEST", min_barras=3)
    res_zero = Backtester(a_zero, **params)._rodar_ativo("TEST", min_barras=3)
    assert res_const is not None and res_zero is not None
    assert np.isclose(res_zero["estrategia"].loc[idx[4]], res_const["estrategia"].loc[idx[4]], atol=1e-12)

    # 2) Sem nenhum histórico positivo (volume todo 0): emite logger.warning e aplica penalidade conservadora
    a_sem_vol = _analista_sintetico(close, abert, volume=vol_tudo_zero)
    a_sem_vol.rsi_janela = 2
    with caplog.at_level(logging.WARNING, logger="financas.backtester"):
        res_sem_vol = Backtester(a_sem_vol, **params)._rodar_ativo("TEST", min_barras=3)
    assert res_sem_vol is not None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)
    # Sem zerar o impacto: taxa = custo(0.001) + slippage_base(0.002) + penalidade_sem_volume(0.01) = 0.013
    esperado_conservador = (1.0 - 0.013) * (110.0 / 100.0) - 1.0
    assert np.isclose(res_sem_vol["estrategia"].loc[idx[4]], esperado_conservador, atol=1e-12)


def test_avisos_dinamicos_e_calmar_tolerancia_ruido():
    """Achado #15: Backtester.avisos() reflete IR/slippage ativos e calmar usa tolerância max_dd < -1e-12."""
    idx = pd.date_range("2024-01-01", periods=10, freq="W-MON")
    a = _analista_sintetico(pd.Series(100.0, index=idx))

    # 1) Calmar ignora ruído numérico de ponto flutuante (max_dd = -1e-15 > -1e-12)
    bt_base = Backtester(a, estrategia="sma", custo=0.0, caixa_rende_rf=False)
    m_ruido = bt_base._metricas(pd.Series([0.05, -1e-15, 0.05], index=idx[:3]), 0.0)
    assert m_ruido["max_dd_duracao"] == 0
    assert np.isnan(m_ruido["calmar"])

    m_real = bt_base._metricas(pd.Series([0.05, -0.05, 0.05], index=idx[:3]), 0.0)
    assert np.isfinite(m_real["calmar"])
    assert np.isclose(m_real["calmar"], m_real["cagr"] / 0.05, atol=1e-12)

    # 2) avisos() dinâmico conforme IR e spread/slippage
    texto_sem = " ".join(bt_base.avisos()).lower()
    assert "sem imposto de renda" in texto_sem
    assert "spread/slippage" in texto_sem

    bt_ir = Backtester(a, estrategia="sma", custo=0.0, caixa_rende_rf=False, aliquota_ir=0.15)
    texto_ir = " ".join(bt_ir.avisos()).lower()
    assert "sem imposto de renda" not in texto_ir
    assert "ir" in texto_ir
    assert "sem spread/slippage" in texto_ir

    bt_slip = Backtester(a, estrategia="sma", custo=0.0, caixa_rende_rf=False, slippage_base=0.002)
    texto_slip = " ".join(bt_slip.avisos()).lower()
    assert "sem spread/slippage" not in texto_slip
    assert "sem imposto de renda" in texto_slip

    bt_ambos = Backtester(
        a, estrategia="sma", custo=0.0, caixa_rende_rf=False, aliquota_ir=0.15, impacto_volume=0.1
    )
    texto_ambos = " ".join(bt_ambos.avisos()).lower()
    assert "sem imposto de renda" not in texto_ambos
    assert "sem spread/slippage" not in texto_ambos


def test_premissa_ir_carteira_documentada_e_avisada(caplog):
    """Premissa de IR na CARTEIRA: livro fiscal mensal consolidado com compensação cruzada e isenção só .SA."""
    doc_executar = (Backtester.executar.__doc__ or "").lower()
    assert "consolidada" in doc_executar
    assert "compensação cruzada" in doc_executar
    assert "isenção" in doc_executar

    idx = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio (pos=0)
            "2025-01-07",  # sinal compra (close > 100)
            "2025-01-08",  # compra na abertura a 100; fecha abaixo do anterior -> pos=0
            "2025-01-09",  # PETR4.SA vende com prejuízo (-10%), VALE3.SA vende com lucro (+10%)
            "2025-01-10",
        ]
    )
    close_df = pd.DataFrame(
        {
            "PETR4.SA": [100.0, 100.0, 100.0, 110.0, 105.0, 90.0, 90.0],
            "VALE3.SA": [100.0, 100.0, 100.0, 110.0, 105.0, 110.0, 110.0],
        },
        index=idx,
    )
    abert_df = pd.DataFrame(
        {
            "PETR4.SA": [100.0, 100.0, 100.0, 100.0, 100.0, 90.0, 90.0],
            "VALE3.SA": [100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 110.0],
        },
        index=idx,
    )
    a = AnalistaQuantitativo(["PETR4.SA", "VALE3.SA"], periodo="3y", intervalo="1d", moeda_base="BRL")
    a.moeda_efetiva = "BRL"
    a.mercado_de = {"PETR4.SA": "BR", "VALE3.SA": "BR"}
    a.moeda_de = {"PETR4.SA": "BRL", "VALE3.SA": "BRL"}
    a.escala_de = {"PETR4.SA": 1.0, "VALE3.SA": 1.0}
    a.dados_precos = close_df
    a.dados_abertura = abert_df
    a.precos_nativos = close_df.copy()
    a.abertura_nativa = abert_df.copy()
    a.taxas_livres = pd.DataFrame(0.0, index=idx, columns=["PETR4.SA", "VALE3.SA"])
    a.rsi_janela = 2

    # 1) Multi-ativo com IR ativo: prejuízo em PETR4.SA (-5k) compensa lucro em VALE3.SA (+5k) => IR = 0
    bt_ir = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=100_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=0.0,
    )
    with caplog.at_level(logging.WARNING, logger="financas.backtester"):
        df_ir = bt_ir.executar(min_barras=3)

    assert np.isclose(df_ir.loc["PETR4.SA", "IR_Pago"], 0.0, atol=1e-9)
    assert np.isclose(df_ir.loc["VALE3.SA", "IR_Pago"], 1_500.0, atol=1e-9)
    assert np.isclose(df_ir.loc["CARTEIRA (peso igual)", "IR_Pago"], 0.0, atol=1e-9)

    avisos_ir = " ".join(bt_ir.avisos()).lower()
    assert "consolidado" in avisos_ir
    assert "compensação cruzada" in avisos_ir
    assert "isenção" in avisos_ir
    assert any("compensação cruzada" in rec.message.lower() for rec in caplog.records)

    # 2) Sem IR (aliquota_ir=0) ou com ativo único, o aviso específico de IR da CARTEIRA não é emitido
    bt_sem_ir = Backtester(
        a, estrategia="sma", custo=0.0, sma_curta=1, sma_longa=2, caixa_rende_rf=False, aliquota_ir=0.0
    )
    bt_sem_ir.executar(min_barras=3)
    assert "compensação cruzada" not in " ".join(bt_sem_ir.avisos()).lower()

    a_unico = _analista_sintetico(close_df["VALE3.SA"], abert_df["VALE3.SA"], ticker="VALE3.SA", intervalo="1d")
    a_unico.rsi_janela = 2
    bt_unico = Backtester(
        a_unico, estrategia="sma", custo=0.0, sma_curta=1, sma_longa=2, caixa_rende_rf=False, aliquota_ir=0.15
    )
    bt_unico.executar(min_barras=3)
    assert "compensação cruzada" not in " ".join(bt_unico.avisos()).lower()


def test_carteira_aloca_capital_dividido_por_n_no_impacto_volume():
    """Passo 2 A1: CARTEIRA com N ativos aloca capital_inicial/N por ativo sem inflar impacto_volume por N."""
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON")
    close_s = pd.Series([100.0, 100.0, 100.0, 110.0, 110.0, 105.0, 105.0, 105.0], index=idx)
    abert_s = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 100.0, 100.0], index=idx)
    vol_s = pd.Series(2_000.0, index=idx)

    # Dois ativos idênticos: na carteira cada ativo opera com capital_inicial / 2 = 50_000
    a_cart = AnalistaQuantitativo(["AAA", "BBB"], periodo="1y", intervalo="1wk", moeda_base="USD")
    a_cart.moeda_efetiva = "USD"
    a_cart.mercado_de = {"AAA": "US", "BBB": "US"}
    a_cart.moeda_de = {"AAA": "USD", "BBB": "USD"}
    a_cart.escala_de = {"AAA": 1.0, "BBB": 1.0}
    a_cart.dados_precos = pd.DataFrame({"AAA": close_s, "BBB": close_s}, index=idx)
    a_cart.dados_abertura = pd.DataFrame({"AAA": abert_s, "BBB": abert_s}, index=idx)
    a_cart.precos_nativos = a_cart.dados_precos.copy()
    a_cart.abertura_nativa = a_cart.dados_abertura.copy()
    a_cart.dados_volume = pd.DataFrame({"AAA": vol_s, "BBB": vol_s}, index=idx)
    a_cart.taxas_livres = pd.DataFrame(0.0, index=idx, columns=["AAA", "BBB"])
    a_cart.rsi_janela = 2

    a_ref = _analista_sintetico(close_s, abert_s, volume=vol_s, ticker="AAA", intervalo="1wk")
    a_ref.rsi_janela = 2

    params = dict(
        estrategia="sma",
        custo=0.001,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        slippage_base=0.002,
        impacto_volume=0.1,
    )
    bt_cart = Backtester(a_cart, capital_inicial=100_000.0, **params)
    bt_cart.executar(min_barras=3)
    assert bt_cart.carteira is not None

    # Referência com capital = 50_000 (exatamente 1/2 do capital da carteira)
    bt_meio = Backtester(a_ref, capital_inicial=50_000.0, **params)
    res_meio = bt_meio._rodar_ativo("AAA", min_barras=3)
    assert res_meio is not None

    # A carteira de dois ativos idênticos deve reproduzir o retorno com 50_000 por ativo (não 100_000)
    pd.testing.assert_series_equal(
        bt_cart.carteira["estrategia"],
        res_meio["estrategia"],
        atol=1e-12,
        check_names=False,
        check_freq=False,
    )
    # E deve sofrer menor impacto de liquidez (maior retorno) do que o ativo isolado com 100_000
    assert bt_cart.carteira["estrategia"].loc[idx[4]] > bt_cart.resultados["AAA"]["estrategia"].loc[idx[4]]


def test_carteira_ir_consolidado_compensacao_cruzada_isencao_br_e_conversao_brl():
    """Passo 2 A1, M4, M5: livro fiscal mensal consolidado da CARTEIRA (compensação, isenção só BR e BRL)."""
    idx = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio
            "2025-01-07",  # sinal compra 1 (close > 100)
            "2025-01-08",  # compra na abertura a 100; fecha abaixo do anterior -> pos=0
            "2025-01-09",  # venda 1 na abertura
            "2025-01-10",
        ]
    )

    def _montar_analista_2(t1, t2, close1, close2, ab1, ab2, moeda_base="BRL", fx_brl=None):
        a = AnalistaQuantitativo([t1, t2], periodo="1y", intervalo="1d", moeda_base=moeda_base)
        a.moeda_efetiva = moeda_base
        m1 = "BR" if t1.endswith(".SA") else "US"
        m2 = "BR" if t2.endswith(".SA") else "US"
        cur1 = "BRL" if m1 == "BR" else "USD"
        cur2 = "BRL" if m2 == "BR" else "USD"
        a.mercado_de = {t1: m1, t2: m2}
        a.moeda_de = {t1: cur1, t2: cur2}
        a.escala_de = {t1: 1.0, t2: 1.0}
        close_df = pd.DataFrame({t1: close1, t2: close2}, index=idx)
        abert_df = pd.DataFrame({t1: ab1, t2: ab2}, index=idx)
        a.dados_precos = close_df
        a.dados_abertura = abert_df
        if fx_brl is not None and moeda_base == "USD":
            # Preços nativos em BRL para .SA; para US nativo == USD
            nat_c = close_df.copy()
            nat_a = abert_df.copy()
            if cur1 == "BRL":
                nat_c[t1] = close_df[t1] * fx_brl
                nat_a[t1] = abert_df[t1] * fx_brl
            if cur2 == "BRL":
                nat_c[t2] = close_df[t2] * fx_brl
                nat_a[t2] = abert_df[t2] * fx_brl
            a.precos_nativos = nat_c
            a.abertura_nativa = nat_a
        else:
            a.precos_nativos = close_df.copy()
            a.abertura_nativa = abert_df.copy()
        a.taxas_livres = pd.DataFrame(0.0, index=idx, columns=[t1, t2])
        a.rsi_janela = 2
        return a

    # 1) Compensação cruzada no mesmo mês: PETR4.SA perde -10% (-5k em 50k) e VALE3.SA ganha +10% (+5k em 50k)
    a_comp = _montar_analista_2(
        "PETR4.SA",
        "VALE3.SA",
        [100.0, 100.0, 100.0, 110.0, 105.0, 90.0, 90.0],
        [100.0, 100.0, 100.0, 110.0, 105.0, 110.0, 110.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 90.0, 90.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 110.0],
        moeda_base="BRL",
    )
    bt_comp = Backtester(
        a_comp,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=100_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=0.0,
    )
    df_comp = bt_comp.executar(min_barras=3)
    assert np.isclose(df_comp.loc["CARTEIRA (peso igual)", "IR_Pago"], 0.0, atol=1e-9)

    # 2) Isenção mensal global única para ativos BR:
    # Capital=25_000 -> 12_500 por ativo; ambos sobem +20% (venda total=30_000 > 20_000 -> TRIBUTADO!)
    a_br = _montar_analista_2(
        "PETR4.SA",
        "VALE3.SA",
        [100.0, 100.0, 100.0, 110.0, 105.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 110.0, 105.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 120.0],
        moeda_base="BRL",
    )
    bt_br = Backtester(
        a_br,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=25_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    df_br = bt_br.executar(min_barras=3)
    # Lucro consolidado = 2 * 2_500 = 5_000; vendas = 30_000 > 20_000 => IR = 15% * 5_000 = 750
    assert np.isclose(df_br.loc["CARTEIRA (peso igual)", "IR_Pago"], 750.0, atol=1e-9)

    # 3) Isenção mensal NÃO se aplica a ativos não-BR (ex.: AAPL, MSFT vendendo total 12_000 <= 20_000):
    a_us = _montar_analista_2(
        "AAPL",
        "MSFT",
        [100.0, 100.0, 100.0, 110.0, 105.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 110.0, 105.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 120.0],
        moeda_base="BRL",
    )
    bt_us = Backtester(
        a_us,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=10_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    df_us = bt_us.executar(min_barras=3)
    # Lucro total = 2_000 (vendas 12_000 <= 20_000, mas ativos US não são isentos!) => IR = 300
    assert np.isclose(df_us.loc["CARTEIRA (peso igual)", "IR_Pago"], 300.0, atol=1e-9)

    # 4) Cálculo de IR em BRL mesmo quando moeda_base="USD":
    # USDBRL=5.0 constante; capital=10_000 USD -> 5_000 USD por ativo (= R$ 25_000).
    # PETR4.SA sobe +20% (venda = 6_000 USD = R$ 30_000 > R$ 20_000 -> NÃO isento!).
    # AAPL fica flat em USD (5_000 -> 5_000), lucro 0.
    fx_const = pd.Series(5.0, index=idx)
    a_usd = _montar_analista_2(
        "PETR4.SA",
        "AAPL",
        [100.0, 100.0, 100.0, 110.0, 105.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 110.0, 105.0, 100.0, 100.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 120.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        moeda_base="USD",
        fx_brl=fx_const,
    )
    bt_usd = Backtester(
        a_usd,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=10_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    df_usd = bt_usd.executar(min_barras=3)
    # Em USD, venda de 6_000 pareceria <= 20_000, mas em BRL é 30_000 > 20_000!
    # IR em BRL = 15% * R$ 5_000 = R$ 750 => em USD = $150.00
    assert np.isclose(df_usd.loc["CARTEIRA (peso igual)", "IR_Pago"], 150.0, atol=1e-9)
    assert np.isclose(bt_usd.carteira["ir_pago_brl"], 750.0, atol=1e-9)

    # 5) Ganho cambial tributável em BRL com moeda_base="USD":
    # USDBRL sobe de 5.0 na compra (idx[4]) para 6.0 na venda (idx[5]); AAPL fica flat em USD ($5_000 -> $5_000)
    # Em BRL: comprou por R$ 25_000 e vendeu por R$ 30_000 => ganho R$ 5_000 => IR BRL = R$ 750 (USD = $125)
    fx_deprec = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0], index=idx)
    a_fx_gain = _montar_analista_2(
        "PETR4.SA",
        "AAPL",
        # PETR4.SA cai em USD de 100 -> 83.3333 (flat em BRL: 500 -> 500 -> lucro BRL = 0!)
        [100.0, 100.0, 100.0, 110.0, 105.0, 500.0 / 6.0, 500.0 / 6.0],
        [100.0, 100.0, 100.0, 110.0, 105.0, 100.0, 100.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 500.0 / 6.0, 500.0 / 6.0],
        [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        moeda_base="USD",
        fx_brl=fx_deprec,
    )
    bt_fx_gain = Backtester(
        a_fx_gain,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=10_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=0.0,
    )
    df_fx_gain = bt_fx_gain.executar(min_barras=3)
    assert np.isclose(bt_fx_gain.carteira["ir_pago_brl"], 750.0, atol=1e-6)
    assert np.isclose(df_fx_gain.loc["CARTEIRA (peso igual)", "IR_Pago"], 125.0, atol=1e-6)


def test_rf_composta_atraves_de_feriados_nao_comuns_b3_eua():
    """Passo 2 A2: RF é composta através de feriados não comuns entre B3 e EUA sem perder dias de juros."""
    idx_uniao = pd.bdate_range("2025-01-02", periods=25)
    feriado_b3 = idx_uniao[12]
    dia_pos_b3 = idx_uniao[13]
    feriado_us = idx_uniao[17]
    dia_pos_us = idx_uniao[18]

    # Série constante/decrescente garante 100% em caixa (pos=0) -> retorno da estratégia == RF!
    petr = pd.Series(np.linspace(50.0, 40.0, len(idx_uniao)), index=idx_uniao)
    aapl = pd.Series(np.linspace(200.0, 180.0, len(idx_uniao)), index=idx_uniao)
    petr.loc[feriado_b3] = np.nan
    aapl.loc[feriado_us] = np.nan

    a = AnalistaQuantitativo(["PETR4.SA", "AAPL"], periodo="1y", intervalo="1d", moeda_base="BRL")
    a.moeda_efetiva = "BRL"
    a.mercado_de = {"PETR4.SA": "BR", "AAPL": "US"}
    a.moeda_de = {"PETR4.SA": "BRL", "AAPL": "USD"}
    a.escala_de = {"PETR4.SA": 1.0, "AAPL": 1.0}
    a.dados_precos = pd.DataFrame({"PETR4.SA": petr, "AAPL": aapl}, index=idx_uniao)
    a.dados_abertura = a.dados_precos.copy()
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_precos.copy()
    # Taxa diária conhecida de 0.1% ao dia no calendário unificado
    a.taxas_livres = pd.DataFrame(0.001, index=idx_uniao, columns=["PETR4.SA", "AAPL"])
    a.rsi_janela = 2

    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.0,
        sma_curta=2,
        sma_longa=4,
        caixa_rende_rf=True,
        execucao="fechamento",
    )
    bt.executar(min_barras=5)

    esperado_2dias = (1.0 + 0.001) ** 2 - 1.0
    # Na barra imediatamente posterior ao feriado local, a RF deve compor os 2 dias (feriado + pregão)
    assert np.isclose(bt.resultados["PETR4.SA"]["rf"].loc[dia_pos_b3], esperado_2dias, atol=1e-12)
    assert np.isclose(bt.resultados["PETR4.SA"]["estrategia"].loc[dia_pos_b3], esperado_2dias, atol=1e-12)
    assert np.isclose(bt.resultados["AAPL"]["rf"].loc[dia_pos_us], esperado_2dias, atol=1e-12)
    assert np.isclose(bt.resultados["AAPL"]["estrategia"].loc[dia_pos_us], esperado_2dias, atol=1e-12)


def test_backtester_recusa_rf_plano_b_em_historico_longo_com_caixa_rende_rf(monkeypatch, caplog):
    """Passo 2 M1: rejeita fallback estático ('Plano B') > 5 barras quando caixa_rende_rf=True."""
    idx = pd.date_range("2024-01-01", periods=30, freq="W-MON")
    base = np.linspace(100.0, 130.0, len(idx))
    df_c = pd.DataFrame({"PETR4.SA": base, "^BVSP": base * 1000.0}, index=idx)
    multi = pd.concat({"Close": df_c, "Open": df_c, "High": df_c, "Low": df_c, "Volume": df_c * 1000.0}, axis=1)

    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", lambda *a, **kw: multi)
    monkeypatch.setattr("financas.analista.buscar_infos_paralelo", lambda tickers: {"PETR4.SA": {"currency": "BRL"}})
    monkeypatch.setattr(
        "financas.analista.taxa_da_moeda",
        lambda moeda, indice, fim, fator, taxas_manuais=None: (
            pd.Series(0.002, index=indice),
            "plano B (CDI atual BCB: 10.50% a.a. constante)",
            False,
        ),
    )

    a = AnalistaQuantitativo(["PETR4.SA"], periodo="1y", intervalo="1wk", moeda_base="BRL", usar_cache=False)
    with caplog.at_level(logging.WARNING, logger="financas.analista"):
        a.extrair_dados()

    assert "BRL" in a.rf_fallback
    assert any("plano b" in rec.message.lower() for rec in caplog.records)

    # Com caixa_rende_rf=True e > 5 barras, o Backtester deve recusar o fallback constante
    bt_rf = Backtester(a, estrategia="sma", sma_curta=2, sma_longa=5, caixa_rende_rf=True)
    with pytest.raises(ValueError, match="(?i)plano b|fallback"):
        bt_rf.executar(min_barras=5)

    # Com caixa_rende_rf=False, o backtest pode executar normalmente
    bt_sem_rf = Backtester(a, estrategia="sma", sma_curta=2, sma_longa=5, caixa_rende_rf=False)
    res = bt_sem_rf.executar(min_barras=5)
    assert "PETR4.SA" in res.index


def test_slippage_volume_zero_limite_ffill_5_e_penalidade_sem_volume(caplog):
    """Passo 2 M2, M3: ffill de volume positivo limitado a 5 barras e penalidade_sem_volume dedicada."""
    cfg_default = ConfigBacktest()
    assert np.isclose(cfg_default.penalidade_sem_volume, 0.01, atol=1e-12)
    with pytest.raises(ValueError):
        ConfigBacktest(penalidade_sem_volume=-0.01)
    with pytest.raises(ValueError):
        ConfigBacktest(penalidade_sem_volume=1.0)
    with pytest.raises(ValueError):
        ConfigBacktest(penalidade_sem_volume=float("nan"))

    # 12 barras: volume positivo apenas em idx[2] (=2_000), depois 0.0 em idx[3..11]
    # ffill(limit=5) cobre idx[3..7] (shift(1) -> idx[4..8]); em idx[9] (> 5 zeros), cai em penalidade_sem_volume!
    idx = pd.date_range("2025-01-06", periods=12, freq="W-MON")
    close = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 110.0, 105.0, 105.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 110.0, 100.0], index=idx)
    vol = pd.Series([0.0, 0.0, 2_000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=idx)

    a = _analista_sintetico(close, abert, volume=vol)
    a.rsi_janela = 2

    # sinal compra em idx[8] (close 110 > 100) -> entrada em idx[9] (6 barras após último volume positivo!)
    # impacto_volume=0.8 (alto), mas penalidade_sem_volume=0.01 (default) deve limitar a penalidade!
    bt = Backtester(
        a,
        estrategia="sma",
        custo=0.001,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        slippage_base=0.002,
        impacto_volume=0.8,
        penalidade_sem_volume=0.01,
        capital_inicial=100_000.0,
    )
    with caplog.at_level(logging.WARNING, logger="financas.backtester"):
        res = bt._rodar_ativo("TEST", min_barras=3)
    assert res is not None
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)
    # Taxa aplicada na entrada em idx[9]: custo(0.001) + slippage_base(0.002) + penalidade_sem_volume(0.01) = 0.013
    esperado_idx9 = (1.0 - 0.013) * (110.0 / 100.0) - 1.0
    assert np.isclose(res["estrategia"].loc[idx[9]], esperado_idx9, atol=1e-12)


@pytest.mark.network
def test_integracao_rede_yahoo_smoke():
    a = AnalistaQuantitativo(["AAPL"], periodo="1y", intervalo="1wk", moeda_base="USD")
    a.extrair_dados()
    df = a.processar_screener()
    assert "AAPL" in df.index


def test_isencao_mensal_ir_restrita_a_sa_em_brl_nas_linhas_individuais():
    """B2: isencao_mensal_ir só vale para .SA (em BRL) nas linhas individuais e docstrings cobrem inicio_comum."""
    assert "inicio_comum" in (Backtester.executar.__doc__ or "")
    assert "inicio_comum" in (Backtester._simular_carteira_consolidada.__doc__ or "")

    idx = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio
            "2025-01-07",  # sinal compra (110 > 100)
            "2025-01-08",  # compra a 100; fecha 105 (< 110 -> pos=0)
            "2025-01-15",  # vende a 120 (+20%)
            "2025-01-16",
        ]
    )
    close = pd.Series([100.0, 100.0, 100.0, 110.0, 105.0, 100.0, 100.0], index=idx)
    abert = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 100.0], index=idx)

    # 1) Ativo não-.SA (AAPL) em BRL vendendo R$ 12_000 (<= R$ 20_000) NÃO é isento
    a_us = _analista_sintetico(close, abert, ticker="AAPL", intervalo="1d")
    a_us.moeda_efetiva = "BRL"
    a_us.rsi_janela = 2
    bt_us = Backtester(
        a_us,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=10_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    res_us = bt_us._rodar_ativo("AAPL", min_barras=3)
    assert res_us is not None
    assert np.isclose(res_us["ir_pago"], 300.0, atol=1e-9)

    # 2) Ativo .SA em moeda_base="USD" com USDBRL=5.0:
    # capital = $5_000 (R$ 25_000) -> venda = $6_000 (R$ 30_000 > R$ 20_000) => TRIBUTADO ($150)
    a_br_usd = _analista_sintetico(close, abert, ticker="PETR4.SA", intervalo="1d")
    a_br_usd.moeda_efetiva = "USD"
    a_br_usd.mercado_de = {"PETR4.SA": "BR"}
    a_br_usd.moeda_de = {"PETR4.SA": "BRL"}
    a_br_usd.precos_nativos = a_br_usd.dados_precos * 5.0
    a_br_usd.abertura_nativa = a_br_usd.dados_abertura * 5.0
    a_br_usd.rsi_janela = 2

    bt_tributado = Backtester(
        a_br_usd,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=5_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    res_trib = bt_tributado._rodar_ativo("PETR4.SA", min_barras=3)
    assert res_trib is not None
    assert np.isclose(res_trib["ir_pago"], 150.0, atol=1e-9)

    # capital = $3_000 (R$ 15_000) -> venda = $3_600 (R$ 18_000 <= R$ 20_000) => ISENTO ($0)
    bt_isento = Backtester(
        a_br_usd,
        estrategia="sma",
        custo=0.0,
        sma_curta=1,
        sma_longa=2,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=3_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    res_isento = bt_isento._rodar_ativo("PETR4.SA", min_barras=3)
    assert res_isento is not None
    assert np.isclose(res_isento["ir_pago"], 0.0, atol=1e-9)
