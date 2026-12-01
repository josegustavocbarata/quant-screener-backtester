"""Testes de indicadores técnicos (RSI, drawdown) e pipeline com fixture via monkeypatch."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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


def test_drawdown_conhecido():
    idx = pd.date_range("2024-01-01", periods=5, freq="W-MON")
    precos = pd.Series([100.0, 120.0, 90.0, 108.0, 150.0], index=idx)
    dd = AnalistaQuantitativo.calcular_drawdown(precos)
    assert np.isclose(dd.min(), -0.25, atol=1e-12)
    assert np.isclose(dd.iloc[-1], 0.0, atol=1e-12)


def test_extrair_e_screener_com_fixture_offline(monkeypatch):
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
    assert df["CAGR_%"].notna().all()
    assert df["RSI"].between(0, 100).all()
