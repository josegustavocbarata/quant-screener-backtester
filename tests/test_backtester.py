"""Testes de integridade do Backtester: métricas, look-ahead, gap de abertura e sanidade vs B&H."""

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

    # 2) Isenção mensal: dois trades lucrativos em meses diferentes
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
    a_is = _analista_sintetico(close_is, abert_is, intervalo="1d")
    a_is.rsi_janela = 2

    # Capital inicial 15_000:
    # Trade 1 (Jan): 15_000 -> 18_000 (venda 18_000 <= 20_000 => isento, IR = 0)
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
    res_is = bt_is._rodar_ativo("TEST", min_barras=3)
    assert res_is is not None
    assert np.isclose(res_is["ir_pago"], 675.0, atol=1e-9)
    equity_is = 15_000.0 * (1.0 + res_is["estrategia"]).prod()
    assert np.isclose(equity_is, 21_825.0, atol=1e-9)

    # 2b) Prejuízo no mesmo mês de um lucro isento anterior (estourando o limite mensal de vendas)
    # não deve cobrar IR na operação encerrada no prejuízo.
    idx_pm = pd.to_datetime(
        [
            "2025-01-02",
            "2025-01-03",
            "2025-01-06",  # inicio (pos=0)
            "2025-01-07",  # sinal compra 1 (110 > 100)
            "2025-01-08",  # compra 1 a 100; fecha 105 (< 110 -> pos=0)
            "2025-01-09",  # vende 1 a 120 (venda=18_000 <= 20_000 -> lucro +3_000 isento); fecha 120 (> 105 -> pos=1)
            "2025-01-10",  # compra 2 a 120; fecha 115 (< 120 -> pos=0)
            "2025-01-13",  # vende 2 a 108 (venda=16_200, mês=34_200 > 20_000, prejuízo -1_800 -> IR=0)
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
    assert np.isclose(res_pm["ir_pago"], 0.0, atol=1e-9)
    equity_pm = 15_000.0 * (1.0 + res_pm["estrategia"]).prod()
    assert np.isclose(equity_pm, 16_200.0, atol=1e-9)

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
    assert np.isclose(
        df.loc["CARTEIRA (peso igual)", "IR_Pago"],
        sum(r["ir_pago"] for r in bt.resultados.values()),
        atol=1e-9,
    )
    assert np.isclose(df.loc["CARTEIRA (peso igual)", "IR_Pago"], 4_500.0, atol=1e-9)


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


@pytest.mark.network
def test_integracao_rede_yahoo_smoke():
    a = AnalistaQuantitativo(["AAPL"], periodo="1y", intervalo="1wk", moeda_base="USD")
    a.extrair_dados()
    df = a.processar_screener()
    assert "AAPL" in df.index
