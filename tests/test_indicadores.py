"""Testes de indicadores técnicos (RSI, ATR, drawdown) e pipeline OHLCV com fixture via monkeypatch."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from financas.analista import AnalistaQuantitativo


def test_rsi_serie_so_de_alta_retorna_100():
    idx = pd.date_range("2024-01-01", periods=30, freq="W-MON")
    alta = pd.Series(np.linspace(10.0, 40.0, 30), index=idx)
    rsi = AnalistaQuantitativo.calcular_rsi(alta, janela=14)
    assert np.isclose(rsi.iloc[-1], 100.0, atol=1e-9)


def test_rsi_serie_constante_sem_erro():
    idx = pd.date_range("2024-01-01", periods=30, freq="W-MON")
    constante = pd.Series(50.0, index=idx)
    rsi = AnalistaQuantitativo.calcular_rsi(constante, janela=14)
    assert rsi.isna().all()


def test_atr_amplitude_constante_e_gap():
    idx = pd.date_range("2024-01-01", periods=20, freq="W-MON")
    # Barras sempre com High - Low = 2.0 e fechamento constante em 100.0 (sem gaps)
    close = pd.Series(100.0, index=idx)
    high = pd.Series(101.0, index=idx)
    low = pd.Series(99.0, index=idx)
    atr = AnalistaQuantitativo.calcular_atr(high, low, close, janela=14)
    assert np.isclose(atr.iloc[-1], 2.0, atol=1e-9)

    # Com gap de alta de +10 na última barra: High=111, Low=109, PrevClose=100 -> TR = 11.0
    high_gap = high.copy()
    low_gap = low.copy()
    high_gap.iloc[-1] = 111.0
    low_gap.iloc[-1] = 109.0
    atr_gap = AnalistaQuantitativo.calcular_atr(high_gap, low_gap, close, janela=14)
    esperado_ultimo = (13.0 / 14.0) * 2.0 + (1.0 / 14.0) * 11.0
    assert np.isclose(atr_gap.iloc[-1], esperado_ultimo, atol=1e-9)


def test_drawdown_conhecido():
    idx = pd.date_range("2024-01-01", periods=5, freq="W-MON")
    precos = pd.Series([100.0, 120.0, 90.0, 108.0, 150.0], index=idx)
    dd = AnalistaQuantitativo.calcular_drawdown(precos)
    assert np.isclose(dd.min(), -0.25, atol=1e-12)
    assert np.isclose(dd.iloc[-1], 0.0, atol=1e-12)


def test_extrair_ohlcv_e_screener_com_fixture_offline(monkeypatch):
    fixture = Path(__file__).parent / "fixtures" / "sample_prices.csv"
    raw = pd.read_csv(fixture, parse_dates=["Date"]).set_index("Date")

    multi = pd.concat(
        {
            "Close": pd.DataFrame(
                {
                    "AAPL": raw["AAPL_Close"],
                    "PETR4.SA": raw["PETR4.SA_Close"],
                    "^GSPC": raw["^GSPC_Close"],
                    "^BVSP": raw["^BVSP_Close"],
                }
            ),
            "Open": pd.DataFrame(
                {
                    "AAPL": raw["AAPL_Open"],
                    "PETR4.SA": raw["PETR4.SA_Open"],
                    "^GSPC": raw["^GSPC_Close"],
                    "^BVSP": raw["^BVSP_Close"],
                }
            ),
            "High": pd.DataFrame(
                {
                    "AAPL": raw["AAPL_High"],
                    "PETR4.SA": raw["PETR4.SA_High"],
                    "^GSPC": raw["^GSPC_Close"],
                    "^BVSP": raw["^BVSP_Close"],
                }
            ),
            "Low": pd.DataFrame(
                {
                    "AAPL": raw["AAPL_Low"],
                    "PETR4.SA": raw["PETR4.SA_Low"],
                    "^GSPC": raw["^GSPC_Close"],
                    "^BVSP": raw["^BVSP_Close"],
                }
            ),
            "Volume": pd.DataFrame(
                {
                    "AAPL": raw["AAPL_Volume"],
                    "PETR4.SA": raw["PETR4.SA_Volume"],
                    "^GSPC": 0.0,
                    "^BVSP": 0.0,
                }
            ),
        },
        axis=1,
    )

    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", lambda *a, **kw: multi)
    monkeypatch.setattr(
        "financas.analista.buscar_infos_paralelo",
        lambda tickers: {
            "AAPL": {"currency": "USD", "marketCap": 3e12, "trailingPE": 30.0, "returnOnEquity": 1.2},
            "PETR4.SA": {"currency": "BRL", "marketCap": 5e11, "trailingPE": 5.0, "returnOnEquity": 0.3},
        },
    )
    monkeypatch.setattr(
        "financas.analista.baixar_cambios",
        lambda moedas, **kw: (
            {"BRL": pd.Series(0.20, index=raw.index)},
            {"BRL": pd.Series(0.20, index=raw.index)},
            [],
        ),
    )

    analista = AnalistaQuantitativo(
        tickers=["AAPL", "PETR4.SA"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="BRL",
        taxas_livres_manuais={"BRL": 10.0},
    )
    analista.extrair_dados()
    df = analista.processar_screener()

    assert set(df.index) == {"AAPL", "PETR4.SA"}
    assert analista.moeda_efetiva == "BRL"
    assert (analista.maxima_nativa >= analista.precos_nativos).all().all()
    assert (analista.minima_nativa <= analista.precos_nativos).all().all()
    assert (analista.dados_maxima >= analista.dados_precos).all().all()
    assert (analista.dados_minima <= analista.dados_precos).all().all()
    # AAPL em BRL (1 USD = 5 BRL) -> dados_maxima deve ser 5x maxima_nativa
    assert np.allclose(analista.dados_maxima["AAPL"], analista.maxima_nativa["AAPL"] * 5.0)
    assert np.allclose(analista.dados_volume["AAPL"], raw["AAPL_Volume"])
    assert df["ATR_%"].notna().all()
    assert (df["ATR_%"] > 0).all()


def test_subunidade_gbp_escala_high_low_sem_escalar_volume(monkeypatch):
    idx = pd.date_range("2024-01-01", periods=10, freq="W-MON")
    multi = pd.concat(
        {
            "Close": pd.DataFrame({"SHEL.L": [2500.0] * 10, "^FTSE": [8000.0] * 10}, index=idx),
            "Open": pd.DataFrame({"SHEL.L": [2480.0] * 10, "^FTSE": [8000.0] * 10}, index=idx),
            "High": pd.DataFrame({"SHEL.L": [2550.0] * 10, "^FTSE": [8000.0] * 10}, index=idx),
            "Low": pd.DataFrame({"SHEL.L": [2450.0] * 10, "^FTSE": [8000.0] * 10}, index=idx),
            "Volume": pd.DataFrame({"SHEL.L": [1_000_000.0] * 10, "^FTSE": [0.0] * 10}, index=idx),
        },
        axis=1,
    )
    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", lambda *a, **kw: multi)
    monkeypatch.setattr(
        "financas.analista.buscar_infos_paralelo",
        lambda tickers: {"SHEL.L": {"currency": "GBp"}},
    )

    a = AnalistaQuantitativo(
        ["SHEL.L"], periodo="1y", intervalo="1wk", moeda_base="GBP", taxas_livres_manuais={"GBP": 4.0}
    )
    a.extrair_dados()

    assert np.isclose(a.maxima_nativa["SHEL.L"].iloc[0], 25.50)
    assert np.isclose(a.minima_nativa["SHEL.L"].iloc[0], 24.50)
    assert np.isclose(a.dados_volume["SHEL.L"].iloc[0], 1_000_000.0)


def test_betas_e_atr_indices_desalinhados_sem_pandas4warning():
    idx = pd.date_range("2024-01-01", periods=20, freq="W-MON")
    bench_ret = np.linspace(-0.02, 0.03, len(idx) - 1)
    bench_precos = pd.Series(100.0 * np.concatenate(([1.0], np.cumprod(1.0 + bench_ret))), index=idx)
    retornos_ativos = pd.DataFrame({"AAPL": 2.0 * bench_ret}, index=idx[1:])

    analista = AnalistaQuantitativo(["AAPL"])
    analista.mercado_de = {"AAPL": "US"}
    analista.precos_benchmarks = pd.DataFrame({"^GSPC": bench_precos})

    close = pd.Series(100.0, index=idx)
    high = pd.Series(101.0, index=idx[1:])
    low = pd.Series(99.0, index=idx[1:])

    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        betas = analista._betas(retornos_ativos)
        atr = AnalistaQuantitativo.calcular_atr(high, low, close, janela=14)

    assert not avisos
    assert np.isclose(betas["AAPL"], 2.0, atol=1e-12)
    assert np.isclose(atr.iloc[-1], 2.0, atol=1e-9)
