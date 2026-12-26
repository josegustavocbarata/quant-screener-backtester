"""Testes regressivos de normalização temporal, câmbio e acumulação de taxas (Achados #8 e #12)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from financas.cache import normalizar_indice_temporal
from financas.cambio import baixar_cambios, fator_cambio
from financas.dados import tornar_naive
from financas.taxas import acumular_taxa


def test_normalizar_indice_e_tornar_naive_alinhados_em_utc():
    """Achado #8: tornar_naive e normalizar_indice_temporal devem produzir o mesmo DatetimeIndex UTC naive."""
    idx_sp = pd.DatetimeIndex(["2025-01-06 00:00:00", "2025-01-13 00:00:00"], tz="America/Sao_Paulo", name="Date")
    df = pd.DataFrame({"PETR4.SA": [30.0, 31.0]}, index=idx_sp)

    res_cache = normalizar_indice_temporal(df)
    res_dados = tornar_naive(df)

    pd.testing.assert_frame_equal(res_cache, res_dados)
    assert list(res_dados.index) == list(pd.DatetimeIndex(["2025-01-06 03:00:00", "2025-01-13 03:00:00"], name="Date"))


def test_normalizar_indice_e_tornar_naive_tratam_offsets_mistos_duplicados_e_nat():
    """Achado #8: deve aceitar offsets mistos (DST/bolsas), remover NaT e deduplicar mantendo último valor."""
    idx_misto = pd.Index(
        [
            "2025-01-13 10:00:00-05:00",  # 15:00 UTC
            "2025-01-06 10:00:00-03:00",  # 13:00 UTC (1ª ocorrência)
            "2025-01-06 10:00:00-03:00",  # 13:00 UTC (duplicada -> manter valor 99.0)
            pd.NaT,
        ],
        name="Date",
    )
    df = pd.DataFrame({"AAPL": [200.0, 100.0, 99.0, 50.0]}, index=idx_misto)

    for fn in (normalizar_indice_temporal, tornar_naive):
        res = fn(df)
        assert isinstance(res.index, pd.DatetimeIndex)
        assert res.index.tz is None
        assert not res.index.isna().any()
        assert not res.index.has_duplicates
        assert res.index.is_monotonic_increasing
        assert res.index.name == "Date"
        assert list(res["AAPL"]) == [99.0, 200.0]


def test_acumular_taxa_sem_deslocamento_quando_indice_tem_hora_utc():
    """Achado #8: timestamps deslocados para 03:00 UTC não devem deslocar searchsorted em 1 dia."""
    dias = pd.bdate_range("2025-01-06", "2025-01-10")
    # Taxa distinta em cada dia para detectar deslocamento de 1 dia
    diaria = pd.Series([0.001, 0.002, 0.003, 0.004, 0.005], index=dias)

    idx_meia_noite = pd.DatetimeIndex(["2025-01-07 00:00:00", "2025-01-08 00:00:00", "2025-01-09 00:00:00"])
    idx_utc_03h = pd.DatetimeIndex(["2025-01-07 03:00:00", "2025-01-08 03:00:00", "2025-01-09 03:00:00"])

    acum_00 = acumular_taxa(diaria, idx_meia_noite)
    acum_03 = acumular_taxa(diaria, idx_utc_03h)

    assert np.allclose(acum_03.values, acum_00.values, atol=1e-12)
    assert list(acum_03.index) == list(idx_utc_03h)


def test_baixar_cambios_filtra_close_nao_positivo_sem_inf(monkeypatch):
    """Achado #12: baixar_cambios deve filtrar c <= 0 antes de inverter 1/c."""
    idx = pd.date_range("2025-01-06", periods=4, freq="W-MON")
    multi = pd.concat(
        {
            "Close": pd.DataFrame({"USDBRL=X": [5.0, 0.0, -1.0, 5.2]}, index=idx),
            "Open": pd.DataFrame({"USDBRL=X": [5.0, 0.0, -1.0, 5.1]}, index=idx),
        },
        axis=1,
    )
    monkeypatch.setattr("financas.cambio.baixar_precos_yahoo", lambda *a, **kw: multi)

    usd_c, usd_a, falhas = baixar_cambios(["BRL"], periodo="1y", intervalo="1wk")
    assert falhas == []
    assert "BRL" in usd_c
    assert np.isfinite(usd_c["BRL"]).all()
    assert np.isfinite(usd_a["BRL"]).all()
    assert len(usd_c["BRL"]) == 2
    assert np.isclose(usd_c["BRL"].iloc[0], 0.20, atol=1e-12)


def test_fator_cambio_limita_bfill_e_emite_warning(caplog):
    """Achado #12: fator_cambio não deve fazer bfill ilimitado sobre histórico anterior à série de câmbio."""
    idx_longo = pd.date_range("2024-01-01", periods=20, freq="W-MON")
    # Série cambial só existe nas últimas 5 barras (barras 15..19); barras 0..9 ficam além do limit=5
    usd_por = {"BRL": pd.Series(0.20, index=idx_longo[15:])}

    with caplog.at_level(logging.WARNING, logger="financas.cambio"):
        fator = fator_cambio("USD", "BRL", usd_por, idx_longo)

    assert any("bfill" in rec.message.lower() for rec in caplog.records)
    # As barras muito anteriores (> 5 barras antes do início do FX) devem permanecer NaN
    assert fator.iloc[:10].isna().all()
    # As barras dentro do limite de 5 e o período coberto devem estar preenchidos
    assert np.allclose(fator.iloc[10:].values, 5.0, atol=1e-12)
