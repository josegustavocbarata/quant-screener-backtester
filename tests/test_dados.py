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


def test_acumular_taxa_alinhamento_1wk_1mo_e_atraso_trailing_bcb():
    """Passo 2 B1, B2: janela exata em 1wk/1mo e propagação da última taxa nos 1-2 dias de atraso final do BCB."""
    # 1) Semanal (1wk): bar de segunda-feira deve acumular a própria semana [Mon_i, Mon_{i+1})
    dias_sem = pd.bdate_range("2025-01-06", "2025-01-24")  # 3 semanas completas (5 + 5 + 5 dias úteis)
    taxas_sem = np.concatenate([np.full(5, 0.001), np.full(5, 0.002), np.full(5, 0.003)])
    diaria_sem = pd.Series(taxas_sem, index=dias_sem)
    idx_sem = pd.DatetimeIndex(["2025-01-06", "2025-01-13", "2025-01-20"])

    acum_sem = acumular_taxa(diaria_sem, idx_sem, intervalo="1wk")
    assert np.isclose(acum_sem.loc["2025-01-06"], (1.0 + 0.001) ** 5 - 1.0, atol=1e-12)
    assert np.isclose(acum_sem.loc["2025-01-13"], (1.0 + 0.002) ** 5 - 1.0, atol=1e-12)
    assert np.isclose(acum_sem.loc["2025-01-20"], (1.0 + 0.003) ** 5 - 1.0, atol=1e-12)

    # 2) Mensal (1mo): bar do dia 1º deve acumular os dias úteis do próprio mês
    dias_jan = pd.bdate_range("2025-01-01", "2025-01-31")
    dias_fev = pd.bdate_range("2025-02-01", "2025-02-28")
    dias_mar = pd.bdate_range("2025-03-01", "2025-03-31")
    diaria_mes = pd.concat(
        [
            pd.Series(0.0005, index=dias_jan),
            pd.Series(0.0010, index=dias_fev),
            pd.Series(0.0015, index=dias_mar),
        ]
    )
    idx_mes = pd.DatetimeIndex(["2025-01-01", "2025-02-01", "2025-03-01"])

    acum_mes = acumular_taxa(diaria_mes, idx_mes, intervalo="1mo")
    assert np.isclose(acum_mes.loc["2025-01-01"], (1.0 + 0.0005) ** len(dias_jan) - 1.0, atol=1e-12)
    assert np.isclose(acum_mes.loc["2025-02-01"], (1.0 + 0.0010) ** len(dias_fev) - 1.0, atol=1e-12)
    assert np.isclose(acum_mes.loc["2025-03-01"], (1.0 + 0.0015) ** len(dias_mar) - 1.0, atol=1e-12)

    # 3) Atraso trailing do BCB (2 dias úteis faltando no final): propaga última taxa conhecida sem zerar
    idx_1d = pd.bdate_range("2025-01-06", "2025-01-10")  # 5 dias úteis (Seg..Sex)
    diaria_lag_1d = pd.Series([0.0004, 0.0004, 0.0005], index=idx_1d[:3])  # falta Qui e Sex (2 dias de atraso)
    acum_1d = acumular_taxa(diaria_lag_1d, idx_1d, intervalo="1d")
    assert np.isclose(acum_1d.loc["2025-01-09"], 0.0005, atol=1e-12)
    assert np.isclose(acum_1d.loc["2025-01-10"], 0.0005, atol=1e-12)

    # Também em 1wk: faltando 2 dias úteis no fim da última semana (Qui e Sex de 2025-01-20)
    diaria_lag_sem = diaria_sem.iloc[:-2]
    acum_lag_sem = acumular_taxa(diaria_lag_sem, idx_sem, intervalo="1wk")
    assert np.isclose(acum_lag_sem.loc["2025-01-20"], (1.0 + 0.003) ** 5 - 1.0, atol=1e-12)


def test_descarte_barra_diaria_em_aberto_antes_do_cache(monkeypatch, tmp_path):
    """Passo 2 M6: barra diária ainda em aberto no dia corrente deve ser descartada antes de gravar no cache."""
    from datetime import datetime, timezone

    from financas.analista import AnalistaQuantitativo
    from financas.cache import CacheDados, gerar_chave_cache

    agora_simulado = datetime(2025, 1, 15, 15, 0, tzinfo=timezone.utc)
    idx_com_aberto = pd.DatetimeIndex(["2025-01-13", "2025-01-14", "2025-01-15"], name="Date")
    df_c = pd.DataFrame(
        {"PETR4.SA": [30.0, 31.0, 99.0], "^BVSP": [120_000.0, 121_000.0, 199_000.0]},
        index=idx_com_aberto,
    )
    multi = pd.concat({"Close": df_c, "Open": df_c, "High": df_c, "Low": df_c, "Volume": df_c * 1000.0}, axis=1)

    monkeypatch.setattr("financas.dados._agora_utc", lambda: agora_simulado)
    monkeypatch.setattr("financas.analista._agora_utc", lambda: agora_simulado)
    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", lambda *a, **kw: multi)
    monkeypatch.setattr("financas.analista.buscar_infos_paralelo", lambda tickers: {"PETR4.SA": {"currency": "BRL"}})

    cache_dir = tmp_path / "open_bar_cache"
    a = AnalistaQuantitativo(
        ["PETR4.SA"],
        periodo="1mo",
        intervalo="1d",
        moeda_base="BRL",
        taxas_livres_manuais={"BRL": 10.0},
        cache_dir=cache_dir,
    )
    a.extrair_dados()

    # A barra de 2025-01-15 (dia corrente ainda em aberto) deve ser descartada em memória e no cache
    assert pd.Timestamp("2025-01-15") not in a.dados_precos.index
    assert list(a.dados_precos.index) == [pd.Timestamp("2025-01-13"), pd.Timestamp("2025-01-14")]

    chave = gerar_chave_cache(
        tickers=["PETR4.SA", "^BVSP"],
        periodo="1mo",
        intervalo="1d",
        moeda_base="BRL",
        tipo_serie="precos",
    )
    df_cache = CacheDados(cache_dir=cache_dir).carregar(chave, agora=agora_simulado)
    assert df_cache is not None
    assert pd.Timestamp("2025-01-15") not in df_cache.index
    assert list(df_cache.index) == [pd.Timestamp("2025-01-13"), pd.Timestamp("2025-01-14")]


def test_sincronizacao_timestamp_precos_e_cambio_no_cache(monkeypatch, tmp_path, caplog):
    """Passo 2 M6: preços e câmbio devem compartilhar o instante de captura e recoletar FX se dessincronizado."""
    import json
    from datetime import datetime, timedelta, timezone

    from financas.analista import AnalistaQuantitativo
    from financas.cache import CacheDados, gerar_chave_cache

    idx = pd.DatetimeIndex(["2025-01-10", "2025-01-13", "2025-01-14"], name="Date")
    df_c = pd.DataFrame(
        {
            "AAPL": [200.0, 202.0, 204.0],
            "PETR4.SA": [30.0, 31.0, 32.0],
            "^GSPC": [5000.0, 5010.0, 5020.0],
            "^BVSP": [120000.0, 120500.0, 121000.0],
        },
        index=idx,
    )
    multi = pd.concat({"Close": df_c, "Open": df_c, "High": df_c, "Low": df_c, "Volume": df_c * 1000.0}, axis=1)

    contadores = {"precos": 0, "fx": 0}
    fx_val = {"brl": 0.20}
    relogio = {"agora": datetime(2025, 1, 15, 12, 0, tzinfo=timezone.utc)}

    def fake_precos(*args, **kwargs):
        contadores["precos"] += 1
        return multi

    def fake_cambios(moedas, **kwargs):
        contadores["fx"] += 1
        s = pd.Series(fx_val["brl"], index=idx)
        return {"BRL": s}, {"BRL": s}, []

    monkeypatch.setattr("financas.dados._agora_utc", lambda: relogio["agora"])
    monkeypatch.setattr("financas.analista._agora_utc", lambda: relogio["agora"])
    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", fake_precos)
    monkeypatch.setattr("financas.analista.baixar_cambios", fake_cambios)
    monkeypatch.setattr(
        "financas.analista.buscar_infos_paralelo",
        lambda tickers: {"AAPL": {"currency": "USD"}, "PETR4.SA": {"currency": "BRL"}},
    )

    cache_dir = tmp_path / "sync_fx_cache"
    a1 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"],
        periodo="1mo",
        intervalo="1d",
        moeda_base="BRL",
        taxas_livres_manuais={"BRL": 10.0},
        cache_dir=cache_dir,
    )
    a1.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1}
    assert a1.captura_precos_utc == a1.captura_fx_utc == relogio["agora"]

    # Envelhece apenas o metadado do cache de FX em 2 horas (ainda dentro do TTL de 24h, mas dessincronizado!)
    chave_fx = gerar_chave_cache(
        tickers=["BRL", "USD"],
        periodo="1mo",
        intervalo="1d",
        moeda_base="BRL",
        tipo_serie="fx",
    )
    _, meta_fx_path = CacheDados(cache_dir=cache_dir).caminhos(chave_fx)
    meta_fx = json.loads(meta_fx_path.read_text(encoding="utf-8"))
    ts_antigo = (relogio["agora"] - timedelta(hours=2)).isoformat()
    meta_fx["criado_em"] = ts_antigo
    if "extras" in meta_fx:
        meta_fx["extras"]["capturado_em"] = ts_antigo
    meta_fx_path.write_text(json.dumps(meta_fx), encoding="utf-8")

    fx_val["brl"] = 0.25  # 1 USD = 4.0 BRL no novo FX sincronizado
    a2 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"],
        periodo="1mo",
        intervalo="1d",
        moeda_base="BRL",
        taxas_livres_manuais={"BRL": 10.0},
        cache_dir=cache_dir,
    )
    with caplog.at_level(logging.WARNING, logger="financas.analista"):
        a2.extrair_dados()

    # Preços continuam vindo do cache, mas FX dessincronizado deve ser recoletado e ressincronizado
    assert contadores["precos"] == 1
    assert contadores["fx"] == 2
    assert any("dessincron" in rec.message.lower() or "sincron" in rec.message.lower() for rec in caplog.records)
    assert np.isclose(a2.dados_precos["AAPL"].iloc[0], 200.0 * 4.0, atol=1e-12)
