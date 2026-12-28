"""Testes de integridade do AnalistaQuantitativo: calendários multi-mercado e normalização de cache."""

from __future__ import annotations

import numpy as np
import pandas as pd

from financas.analista import AnalistaQuantitativo
from financas.cache import gerar_chave_cache, normalizar_payload_chave


def test_extrair_dados_preserva_nan_feriados_b3_eua_sem_ffill_ohlc(monkeypatch):
    """Achado #1: OHLC nativos e convertidos não devem injetar barras sintéticas em feriados."""
    idx = pd.bdate_range("2025-01-02", periods=30)
    feriado_b3 = idx[12]  # B3 fechada, EUA aberto com alta forte
    feriado_us = idx[18]  # EUA fechado, B3 aberta com alta forte

    petr_c = pd.Series(30.0 * np.cumprod(np.full(len(idx), 1.005)), index=idx)
    aapl_c = pd.Series(200.0 * np.cumprod(np.full(len(idx), 1.004)), index=idx)
    bvsp_c = pd.Series(120_000.0 * np.cumprod(np.full(len(idx), 1.003)), index=idx)
    gspc_c = pd.Series(5_000.0 * np.cumprod(np.full(len(idx), 1.003)), index=idx)

    # Salto forte no mercado aberto enquanto o outro está em feriado
    aapl_c.loc[feriado_b3:] *= 1.15
    gspc_c.loc[feriado_b3:] *= 1.08
    petr_c.loc[feriado_us:] *= 1.12
    bvsp_c.loc[feriado_us:] *= 1.06

    petr_c.loc[feriado_b3] = np.nan
    bvsp_c.loc[feriado_b3] = np.nan
    aapl_c.loc[feriado_us] = np.nan
    gspc_c.loc[feriado_us] = np.nan

    close_df = pd.DataFrame(
        {"PETR4.SA": petr_c, "AAPL": aapl_c, "^BVSP": bvsp_c, "^GSPC": gspc_c},
        index=idx,
    )
    open_df = close_df * 0.995
    high_df = close_df * 1.01
    low_df = close_df * 0.99
    vol_df = pd.DataFrame(
        {
            "PETR4.SA": np.where(petr_c.notna(), 10_000_000.0, np.nan),
            "AAPL": np.where(aapl_c.notna(), 50_000_000.0, np.nan),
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
        lambda tickers: {
            "PETR4.SA": {"currency": "BRL", "marketCap": 5e11},
            "AAPL": {"currency": "USD", "marketCap": 3e12},
        },
    )
    monkeypatch.setattr(
        "financas.analista.baixar_cambios",
        lambda moedas, **kw: (
            {"BRL": pd.Series(0.20, index=idx)},
            {"BRL": pd.Series(0.20, index=idx)},
            [],
        ),
    )

    analista = AnalistaQuantitativo(
        tickers=["PETR4.SA", "AAPL"],
        periodo="1y",
        intervalo="1d",
        moeda_base="BRL",
        taxas_livres_manuais={"BRL": 0.0},
    )
    analista.extrair_dados()
    screener = analista.processar_screener()

    # Nenhuma barra sintética injetada via ffill nos feriados
    for df_ohlc in (
        analista.precos_nativos,
        analista.abertura_nativa,
        analista.maxima_nativa,
        analista.minima_nativa,
        analista.dados_precos,
        analista.dados_abertura,
        analista.dados_maxima,
        analista.dados_minima,
    ):
        assert pd.isna(df_ohlc.loc[feriado_b3, "PETR4.SA"])
        assert pd.isna(df_ohlc.loc[feriado_us, "AAPL"])

    assert pd.isna(analista.precos_benchmarks.loc[feriado_b3, "^BVSP"])
    assert pd.isna(analista.precos_benchmarks.loc[feriado_us, "^GSPC"])

    # Retornos no dia de feriado permanecem NaN (não 0%), e o dia seguinte captura o retorno real
    assert pd.isna(analista.retornos.loc[feriado_b3, "PETR4.SA"])
    assert pd.isna(analista.retornos.loc[feriado_us, "AAPL"])
    dia_pos_b3 = idx[13]
    dia_pos_us = idx[19]
    assert np.isclose(
        analista.retornos.loc[dia_pos_b3, "PETR4.SA"],
        petr_c.loc[dia_pos_b3] / petr_c.loc[idx[11]] - 1.0,
        atol=1e-12,
    )
    assert np.isclose(
        analista.retornos.loc[dia_pos_us, "AAPL"],
        aapl_c.loc[dia_pos_us] / aapl_c.loc[idx[17]] - 1.0,
        atol=1e-12,
    )

    # Alinhamento pareado de correlação e beta funciona sem erro nem NaN indevido
    assert set(screener.index) == {"PETR4.SA", "AAPL"}
    assert screener["Beta"].notna().all()
    assert analista.retornos.corr().notna().all().all()


def test_normalizar_payload_chave_caixa_periodo_intervalo():
    """Achado #15: periodo e intervalo normalizados em minúsculas no payload e chave de cache."""
    payload = normalizar_payload_chave(
        tickers=[" petr4.sa ", "AAPL", "aapl"],
        periodo=" 3Y ",
        intervalo=" 1WK ",
        moeda_base="BRL",
        tipo_serie="PRECOS",
    )
    assert payload["periodo"] == "3y"
    assert payload["intervalo"] == "1wk"
    assert payload["moeda_base"] == "brl"
    assert payload["tipo_serie"] == "precos"
    assert payload["tickers"] == ["AAPL", "PETR4.SA"]

    chave_upper = gerar_chave_cache(
        tickers=["PETR4.SA", "AAPL"],
        periodo="3Y",
        intervalo="1WK",
        moeda_base="BRL",
        tipo_serie="PRECOS",
    )
    chave_lower = gerar_chave_cache(
        tickers=["aapl", "petr4.sa"],
        periodo="3y",
        intervalo="1wk",
        moeda_base="brl",
        tipo_serie="precos",
    )
    assert chave_upper == chave_lower
