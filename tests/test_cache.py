"""Testes do cache local persistente (Parquet + JSON, TTL, escrita atómica e integração)."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from financas.analista import AnalistaQuantitativo
from financas.cache import (
    CACHE_DIR_PADRAO,
    ENV_CACHE_DIR,
    CacheDados,
    gerar_chave_cache,
    resolver_diretorio_cache,
)
from financas.config import ConfigAnalise


def _montar_ohlcv_sintetico(fator_preco: float = 1.0, idx: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    if idx is None:
        idx = pd.date_range("2025-01-06", periods=8, freq="W-MON", name="Date")
    base = np.linspace(100.0, 114.0, len(idx)) * fator_preco
    return pd.concat(
        {
            "Close": pd.DataFrame(
                {
                    "AAPL": base,
                    "PETR4.SA": base * 0.4,
                    "^GSPC": base * 50.0,
                    "^BVSP": base * 1200.0,
                },
                index=idx,
            ),
            "Open": pd.DataFrame(
                {
                    "AAPL": base * 0.99,
                    "PETR4.SA": base * 0.395,
                    "^GSPC": base * 50.0,
                    "^BVSP": base * 1200.0,
                },
                index=idx,
            ),
            "High": pd.DataFrame(
                {
                    "AAPL": base * 1.02,
                    "PETR4.SA": base * 0.41,
                    "^GSPC": base * 50.5,
                    "^BVSP": base * 1210.0,
                },
                index=idx,
            ),
            "Low": pd.DataFrame(
                {
                    "AAPL": base * 0.98,
                    "PETR4.SA": base * 0.39,
                    "^GSPC": base * 49.5,
                    "^BVSP": base * 1190.0,
                },
                index=idx,
            ),
            "Volume": pd.DataFrame(
                {
                    "AAPL": np.full(len(idx), 1_000_000.0),
                    "PETR4.SA": np.full(len(idx), 5_000_000.0),
                    "^GSPC": np.zeros(len(idx)),
                    "^BVSP": np.zeros(len(idx)),
                },
                index=idx,
            ),
        },
        axis=1,
    )


def _patch_coletores(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fator_estado: dict[str, float],
    contadores: dict[str, int],
) -> None:
    def fake_precos(simbolos, **kw):
        contadores["precos"] += 1
        return _montar_ohlcv_sintetico(fator_preco=fator_estado["preco"])

    def fake_infos(tickers):
        return {
            "AAPL": {"currency": "USD", "marketCap": 3e12, "trailingPE": 30.0, "returnOnEquity": 1.2},
            "PETR4.SA": {"currency": "BRL", "marketCap": 5e11, "trailingPE": 5.0, "returnOnEquity": 0.3},
        }

    def fake_cambios(moedas, **kw):
        contadores["fx"] += 1
        idx = pd.date_range("2025-01-06", periods=8, freq="W-MON", name="Date")
        taxa_brl = fator_estado["fx_brl"]
        return (
            {"BRL": pd.Series(taxa_brl, index=idx)},
            {"BRL": pd.Series(taxa_brl, index=idx)},
            [],
        )

    def fake_rf(moeda, indice, fim, fator, taxas_manuais=None):
        contadores["rf"] += 1
        return (
            pd.Series(fator_estado["rf"], index=indice),
            f"mock-{moeda}",
            False,
        )

    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", fake_precos)
    monkeypatch.setattr("financas.analista.buscar_infos_paralelo", fake_infos)
    monkeypatch.setattr("financas.analista.baixar_cambios", fake_cambios)
    monkeypatch.setattr("financas.analista.taxa_da_moeda", fake_rf)


def test_resolver_diretorio_cache_precedencia_e_caminho_relativo(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_CACHE_DIR, raising=False)
    padrao = resolver_diretorio_cache()
    assert padrao == CACHE_DIR_PADRAO
    assert not padrao.is_absolute()

    env_path = tmp_path / "via_env"
    monkeypatch.setenv(ENV_CACHE_DIR, str(env_path))
    assert resolver_diretorio_cache() == env_path

    param_path = tmp_path / "via_param"
    assert resolver_diretorio_cache(param_path) == param_path


def test_config_analise_parametros_cache_e_de_config(tmp_path):
    cfg = ConfigAnalise(tickers=["AAPL"])
    assert cfg.usar_cache is True
    assert cfg.forcar_atualizacao is False
    assert cfg.cache_ttl_horas == 24.0
    assert cfg.cache_dir is None

    with pytest.raises(ValueError):
        ConfigAnalise(tickers=["AAPL"], cache_ttl_horas=-1.0)

    cfg_custom = ConfigAnalise(
        tickers=["AAPL"],
        usar_cache=False,
        forcar_atualizacao=True,
        cache_ttl_horas=12.5,
        cache_dir=tmp_path / "custom",
    )
    analista = AnalistaQuantitativo.de_config(cfg_custom)
    assert analista.usar_cache is False
    assert analista.forcar_atualizacao is True
    assert analista.cache_ttl_horas == 12.5
    assert analista.cache_dir == tmp_path / "custom"


def test_cache_hit_sem_nova_chamada_de_coletor(monkeypatch):
    estado = {"preco": 1.0, "fx_brl": 0.20, "rf": 0.002}
    contadores = {"precos": 0, "fx": 0, "rf": 0}
    _patch_coletores(monkeypatch, fator_estado=estado, contadores=contadores)

    a1 = AnalistaQuantitativo(["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL")
    a1.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1, "rf": 1}

    # Segunda execução (inclusive com tickers em ordem diferente) deve acertar o cache sem chamar coletores
    a2 = AnalistaQuantitativo(["PETR4.SA", "AAPL"], periodo="2y", intervalo="1wk", moeda_base="BRL")
    a2.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1, "rf": 1}

    pd.testing.assert_frame_equal(
        a1.dados_precos[["AAPL", "PETR4.SA"]],
        a2.dados_precos[["AAPL", "PETR4.SA"]],
        check_freq=False,
    )
    pd.testing.assert_frame_equal(
        a1.dados_abertura[["AAPL", "PETR4.SA"]],
        a2.dados_abertura[["AAPL", "PETR4.SA"]],
        check_freq=False,
    )
    pd.testing.assert_frame_equal(
        a1.taxas_livres[["AAPL", "PETR4.SA"]],
        a2.taxas_livres[["AAPL", "PETR4.SA"]],
        check_freq=False,
    )


def test_expiracao_por_ttl_forca_recoleta(monkeypatch, tmp_path):
    cache_dir = tmp_path / "ttl_cache"
    estado = {"preco": 1.0, "fx_brl": 0.20, "rf": 0.002}
    contadores = {"precos": 0, "fx": 0, "rf": 0}
    _patch_coletores(monkeypatch, fator_estado=estado, contadores=contadores)

    a1 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="BRL",
        cache_ttl_horas=24.0,
        cache_dir=cache_dir,
    )
    a1.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1, "rf": 1}

    # Envelhece os metadados de todas as entradas em 25h (> TTL de 24h)
    expirado = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
    for meta_path in cache_dir.glob("*.meta.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["criado_em"] = expirado
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    estado["preco"] = 2.0
    estado["rf"] = 0.004
    a2 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="BRL",
        cache_ttl_horas=24.0,
        cache_dir=cache_dir,
    )
    a2.extrair_dados()

    assert contadores == {"precos": 2, "fx": 2, "rf": 2}
    assert np.isclose(a2.precos_nativos["AAPL"].iloc[0], a1.precos_nativos["AAPL"].iloc[0] * 2.0)
    assert np.isclose(a2.taxas_livres["AAPL"].iloc[0], 0.004)


def test_forcar_atualizacao_sobrescreve_entrada_valida(monkeypatch, tmp_path):
    cache_dir = tmp_path / "force_cache"
    estado = {"preco": 1.0, "fx_brl": 0.20, "rf": 0.002}
    contadores = {"precos": 0, "fx": 0, "rf": 0}
    _patch_coletores(monkeypatch, fator_estado=estado, contadores=contadores)

    a1 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir
    )
    a1.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1, "rf": 1}

    # Força atualização mesmo com entrada válida no TTL
    estado["preco"] = 1.5
    estado["rf"] = 0.005
    a2 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="BRL",
        forcar_atualizacao=True,
        cache_dir=cache_dir,
    )
    a2.extrair_dados()
    assert contadores == {"precos": 2, "fx": 2, "rf": 2}
    assert np.isclose(a2.precos_nativos["AAPL"].iloc[0], a1.precos_nativos["AAPL"].iloc[0] * 1.5)

    # Leitura subsequente deve usar o valor sobrescrito sem novas chamadas
    a3 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir
    )
    a3.extrair_dados()
    assert contadores == {"precos": 2, "fx": 2, "rf": 2}
    pd.testing.assert_frame_equal(a2.dados_precos, a3.dados_precos, check_freq=False)
    pd.testing.assert_frame_equal(a2.taxas_livres, a3.taxas_livres, check_freq=False)


def test_isolamento_chave_entre_moeda_base_usd_brl_e_auto(monkeypatch, tmp_path):
    chave_usd = gerar_chave_cache(
        tickers=["PETR4.SA", "AAPL"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="USD",
        tipo_serie="precos",
    )
    chave_usd_lower = gerar_chave_cache(
        tickers=[" aapl ", "petr4.sa", "AAPL"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="usd",
        tipo_serie="precos",
    )
    chave_brl = gerar_chave_cache(
        tickers=["AAPL", "PETR4.SA"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="BRL",
        tipo_serie="precos",
    )
    chave_auto = gerar_chave_cache(
        tickers=["AAPL", "PETR4.SA"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="auto",
        tipo_serie="precos",
    )

    assert len(chave_usd) == 16
    assert chave_usd == chave_usd_lower
    assert len({chave_usd, chave_brl, chave_auto}) == 3

    # Isolamento ponta a ponta em extrair_dados()
    cache_dir = tmp_path / "moeda_cache"
    estado = {"preco": 1.0, "fx_brl": 0.20, "rf": 0.002}
    contadores = {"precos": 0, "fx": 0, "rf": 0}
    _patch_coletores(monkeypatch, fator_estado=estado, contadores=contadores)

    a_usd = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="USD", cache_dir=cache_dir
    )
    a_usd.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1, "rf": 1}

    a_brl = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir
    )
    a_brl.extrair_dados()
    # Não pode reutilizar entrada de USD quando moeda_base muda para BRL
    assert contadores == {"precos": 2, "fx": 2, "rf": 2}
    assert a_usd.moeda_efetiva == "USD"
    assert a_brl.moeda_efetiva == "BRL"
    assert np.isclose(a_brl.dados_precos["AAPL"].iloc[0], a_usd.dados_precos["AAPL"].iloc[0] * 5.0)


def test_preservacao_datetimeindex_ordenacao_nome_e_timezone(tmp_path):
    cache = CacheDados(cache_dir=tmp_path / "dt_cache")
    # Índice tz-aware (America/Sao_Paulo = UTC-3), fora de ordem e com nome explícito
    datas_desordenadas = pd.DatetimeIndex(
        [
            "2025-01-20 10:00:00",
            "2025-01-06 10:00:00",
            "2025-01-13 10:00:00",
        ],
        tz="America/Sao_Paulo",
        name="DataPregao",
    )
    df_orig = pd.DataFrame({"AAPL": [120.0, 100.0, 110.0]}, index=datas_desordenadas)

    chave = gerar_chave_cache(
        tickers=["AAPL"],
        periodo="1y",
        intervalo="1wk",
        moeda_base="USD",
        tipo_serie="precos",
    )
    salvou = cache.salvar(chave, df_orig, parametros={"tickers": ["AAPL"]})
    assert salvou is True

    lido = cache.carregar(chave)
    assert lido is not None
    assert isinstance(lido.index, pd.DatetimeIndex)
    assert lido.index.tz is None
    assert lido.index.is_monotonic_increasing
    assert lido.index.name == "DataPregao"

    # 10:00 em America/Sao_Paulo (UTC-3) deve virar 13:00 UTC naive, ordenado
    esperado_idx = pd.DatetimeIndex(
        ["2025-01-06 13:00:00", "2025-01-13 13:00:00", "2025-01-20 13:00:00"],
        name="DataPregao",
    )
    assert list(lido.index) == list(esperado_idx)
    assert list(lido["AAPL"]) == [100.0, 110.0, 120.0]


@pytest.mark.parametrize("modo_corrupcao", ["parquet", "json", "schema"])
def test_recuperacao_limpa_de_cache_corrompido_ou_schema_incompativel(
    monkeypatch, tmp_path, caplog, modo_corrupcao
):
    cache_dir = tmp_path / f"corrupt_{modo_corrupcao}"
    estado = {"preco": 1.0, "fx_brl": 0.20, "rf": 0.002}
    contadores = {"precos": 0, "fx": 0, "rf": 0}
    _patch_coletores(monkeypatch, fator_estado=estado, contadores=contadores)

    a1 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir
    )
    a1.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1, "rf": 1}

    chave_precos = gerar_chave_cache(
        tickers=["AAPL", "PETR4.SA", "^GSPC", "^BVSP"],
        periodo="2y",
        intervalo="1wk",
        moeda_base="BRL",
        tipo_serie="precos",
    )
    cache = CacheDados(cache_dir=cache_dir)
    parquet_path, meta_path = cache.caminhos(chave_precos)
    assert parquet_path.exists() and meta_path.exists()

    if modo_corrupcao == "parquet":
        parquet_path.write_bytes(b"conteudo-parquet-invalido-truncado")
    elif modo_corrupcao == "json":
        meta_path.write_text("{json invalido", encoding="utf-8")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["versao_schema"] = 999
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Leitura direta deve avisar, remover os arquivos corrompidos e devolver None
    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.carregar(chave_precos) is None
    assert not parquet_path.exists()
    assert not meta_path.exists()
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # Recoleta automática via extrair_dados() deve recuperar e regravar a entrada íntegra
    a2 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir
    )
    a2.extrair_dados()
    assert contadores["precos"] == 2
    assert contadores["fx"] == 1  # FX continuou íntegro no cache
    assert contadores["rf"] == 1  # RF continuou íntegro no cache
    assert parquet_path.exists() and meta_path.exists()
    assert cache.carregar(chave_precos) is not None


def test_usar_cache_false_ignora_leitura_e_escrita(monkeypatch, tmp_path):
    cache_dir = tmp_path / "sem_cache"
    estado = {"preco": 1.0, "fx_brl": 0.20, "rf": 0.002}
    contadores = {"precos": 0, "fx": 0, "rf": 0}
    _patch_coletores(monkeypatch, fator_estado=estado, contadores=contadores)

    for _ in range(2):
        a = AnalistaQuantitativo(
            ["AAPL", "PETR4.SA"],
            periodo="2y",
            intervalo="1wk",
            moeda_base="BRL",
            usar_cache=False,
            cache_dir=cache_dir,
        )
        a.extrair_dados()

    assert contadores == {"precos": 2, "fx": 2, "rf": 2}
    assert not cache_dir.exists()


def test_fallback_seguro_quando_motor_parquet_ausente(monkeypatch, tmp_path, caplog):
    cache = CacheDados(cache_dir=tmp_path / "no_pyarrow")
    idx = pd.date_range("2025-01-06", periods=4, freq="W-MON")
    df = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0, 103.0]}, index=idx)

    def _sem_parquet(self, *args, **kwargs):
        raise ImportError("Unable to find a usable engine; tried using: 'pyarrow', 'fastparquet'.")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", _sem_parquet)

    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.salvar("abcd1234ef567890", df, parametros={"tickers": ["AAPL"]}) is False
    assert any("pyarrow" in rec.message for rec in caplog.records)


def test_rf_cache_ativo_recente_nao_vaza_bfill_para_ativo_antigo(monkeypatch, tmp_path):
    """Achado #3: RF cacheada de ativo de 6m não pode ser reutilizada com bfill em ativo de 3y."""
    cache_dir = tmp_path / "rf_iso_cache"
    idx_6m = pd.date_range("2025-07-07", periods=26, freq="W-MON", name="Date")
    idx_3y = pd.date_range("2023-01-02", periods=156, freq="W-MON", name="Date")

    def fake_precos(simbolos, **kw):
        if "IPO6M.SA" in simbolos:
            idx = idx_6m
            cols = ["IPO6M.SA", "^BVSP"]
        else:
            idx = idx_3y
            cols = ["PETR4.SA", "^BVSP"]
        base = np.linspace(10.0, 20.0, len(idx))
        df_c = pd.DataFrame({c: base for c in cols}, index=idx)
        return pd.concat({"Close": df_c, "Open": df_c, "High": df_c, "Low": df_c, "Volume": df_c * 1000}, axis=1)

    chamadas_rf: list[int] = []

    def fake_rf(moeda, indice, fim, fator, taxas_manuais=None):
        chamadas_rf.append(len(indice))
        # Taxa diferente em 2023 (0.001) vs 2025 (0.005)
        valores = np.where(indice.year < 2025, 0.001, 0.005)
        return pd.Series(valores, index=indice), f"hist-{moeda}", False

    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", fake_precos)
    monkeypatch.setattr(
        "financas.analista.buscar_infos_paralelo",
        lambda tickers: {t: {"currency": "BRL"} for t in tickers},
    )
    monkeypatch.setattr("financas.analista.taxa_da_moeda", fake_rf)

    a_ipo = AnalistaQuantitativo(["IPO6M.SA"], periodo="3y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir)
    a_ipo.extrair_dados()

    a_antigo = AnalistaQuantitativo(["PETR4.SA"], periodo="3y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir)
    a_antigo.extrair_dados()

    assert chamadas_rf == [26, 156]
    # 2023 deve manter a taxa histórica de 2023 (0.001), jamais bfill da taxa de 2025 (0.005)
    assert np.isclose(a_antigo.taxas_livres["PETR4.SA"].iloc[0], 0.001, atol=1e-12)
    assert np.isclose(a_antigo.taxas_livres["PETR4.SA"].iloc[-1], 0.005, atol=1e-12)


def test_falhas_parciais_fx_precos_e_plano_b_nao_sao_cacheados(monkeypatch, tmp_path):
    """Achado #9: falhas parciais de FX/preços e taxa fallback Plano B não devem ser gravadas no cache."""
    cache_dir = tmp_path / "no_partial_cache"
    idx = pd.date_range("2025-01-06", periods=8, freq="W-MON", name="Date")
    contadores = {"precos": 0, "fx": 0, "rf": 0}
    falhar_agora = {"precos": True, "fx": True, "rf": True}

    def fake_precos(simbolos, **kw):
        contadores["precos"] += 1
        df = _montar_ohlcv_sintetico(idx=idx)
        if falhar_agora["precos"]:
            # Simula falha transitória em PETR4.SA (toda a coluna NaN)
            df = df.copy()
            for campo in ("Close", "Open", "High", "Low"):
                df[(campo, "PETR4.SA")] = np.nan
        return df

    def fake_infos(tickers):
        return {
            "AAPL": {"currency": "USD"},
            "PETR4.SA": {"currency": "BRL"},
        }

    def fake_cambios(moedas, **kw):
        contadores["fx"] += 1
        if falhar_agora["fx"]:
            return {"BRL": pd.Series(0.20, index=idx)}, {"BRL": pd.Series(0.20, index=idx)}, ["EUR"]
        return {"BRL": pd.Series(0.20, index=idx)}, {"BRL": pd.Series(0.20, index=idx)}, []

    def fake_rf(moeda, indice, fim, fator, taxas_manuais=None):
        contadores["rf"] += 1
        if falhar_agora["rf"]:
            return pd.Series(0.002, index=indice), "plano B (CDI atual BCB: 10.00% a.a. constante)", False
        return pd.Series(0.003, index=indice), "CDI (Banco Central, SGS 12) | histórico", False

    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", fake_precos)
    monkeypatch.setattr("financas.analista.buscar_infos_paralelo", fake_infos)
    monkeypatch.setattr("financas.analista.baixar_cambios", fake_cambios)
    monkeypatch.setattr("financas.analista.taxa_da_moeda", fake_rf)

    a1 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir
    )
    a1.extrair_dados()
    assert contadores == {"precos": 1, "fx": 1, "rf": 1}

    # Na 2ª chamada, rede recuperou: nenhum dos 3 deve ter sido cacheado com erro/fallback
    falhar_agora["precos"] = False
    falhar_agora["fx"] = False
    falhar_agora["rf"] = False
    a2 = AnalistaQuantitativo(
        ["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="BRL", cache_dir=cache_dir
    )
    a2.extrair_dados()
    assert contadores == {"precos": 2, "fx": 2, "rf": 2}
    assert set(a2.tickers) == {"AAPL", "PETR4.SA"}
    assert np.isclose(a2.taxas_livres["AAPL"].iloc[0], 0.003, atol=1e-12)


def test_cache_io_remover_oserror_ttl_nan_agora_naive_e_ttl_zero(monkeypatch, tmp_path, caplog):
    """Achados #10 e #15: OSError em remover(), ttl=NaN, agora naive, ttl=0 sem escrita e chave."""
    cache_dir = tmp_path / "edge_cache"
    cache = CacheDados(cache_dir=cache_dir, ttl_horas=24.0)
    idx = pd.date_range("2025-01-06", periods=4, freq="W-MON")
    df = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0, 103.0]}, index=idx)

    # 1) Chave case-insensitive para periodo e intervalo
    k1 = gerar_chave_cache(tickers=["AAPL"], periodo="3Y", intervalo="1WK", moeda_base="USD", tipo_serie="precos")
    k2 = gerar_chave_cache(tickers=["AAPL"], periodo="3y", intervalo="1wk", moeda_base="usd", tipo_serie="precos")
    assert k1 == k2

    # 2) ttl_horas=NaN deve rejeitar com ValueError em carregar()
    assert cache.salvar(k1, df, parametros={"tickers": ["AAPL"]}) is True
    with pytest.raises(ValueError):
        cache.carregar(k1, ttl_horas=float("nan"), agora=datetime(2099, 1, 1, tzinfo=timezone.utc))

    # 3) agora naive deve ser interpretado como UTC (igual a criado_em)
    _, meta_path = cache.caminhos(k1)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["criado_em"] = "2025-01-10T12:00:00+00:00"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    # 23h59 após criado_em em UTC (naive) -> ainda válido; 24h01 -> expirado
    assert cache.carregar(k1, ttl_horas=24.0, agora=datetime(2025, 1, 11, 11, 59, 0)) is not None
    assert cache.carregar(k1, ttl_horas=24.0, agora=datetime(2025, 1, 11, 12, 1, 0)) is None

    # 4) OSError em unlink() dentro de remover() não deve propagar exceção
    def _unlink_bloqueado(self, *args, **kwargs):
        raise PermissionError("arquivo bloqueado")

    monkeypatch.setattr("pathlib.Path.unlink", _unlink_bloqueado)
    meta_path.write_text("{json invalido", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.carregar(k1) is None

    # 5) ttl_horas == 0.0 não deve gravar arquivos em disco
    cache_zero_dir = tmp_path / "ttl_zero_cache"
    cache_zero = CacheDados(cache_dir=cache_zero_dir, ttl_horas=0.0)
    assert cache_zero.salvar(k1, df, parametros={"tickers": ["AAPL"]}) is False
    assert not cache_zero_dir.exists()
    assert cache_zero.carregar(k1) is None


def test_idade_negativa_criado_em_no_futuro_expira_entrada(tmp_path, caplog):
    """Lote C: timestamp criado_em no futuro (idade negativa) deve expirar a entrada do cache."""
    cache = CacheDados(cache_dir=tmp_path / "future_cache", ttl_horas=24.0)
    idx = pd.date_range("2025-01-06", periods=4, freq="W-MON")
    df = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0, 103.0]}, index=idx)
    chave = gerar_chave_cache(tickers=["AAPL"], periodo="1y", intervalo="1wk", moeda_base="USD", tipo_serie="precos")

    agora = datetime(2025, 1, 10, 12, 0, 0, tzinfo=timezone.utc)
    futuro = agora + timedelta(minutes=10)
    assert cache.salvar(chave, df, parametros={"tickers": ["AAPL"]}, criado_em=futuro) is True

    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.carregar(chave, ttl_horas=24.0, agora=agora) is None
    assert any("futuro" in r.message.lower() or "negativa" in r.message.lower() for r in caplog.records)

    # Entrada continua íntegra se o relógio alcançar o timestamp gravado dentro do TTL
    lido = cache.carregar(chave, ttl_horas=24.0, agora=futuro + timedelta(minutes=1))
    assert lido is not None
    pd.testing.assert_frame_equal(lido, df, check_freq=False)


def test_falha_os_replace_windows_nao_apaga_entrada_valida_e_retry_transitorio(monkeypatch, tmp_path, caplog):
    """Lote C: falha de os.replace no Windows não destrói cache válido e retry recupera falha transitória."""
    cache_dir = tmp_path / "win_replace_cache"
    cache = CacheDados(cache_dir=cache_dir, ttl_horas=24.0)
    idx = pd.date_range("2025-01-06", periods=4, freq="W-MON")
    df_v1 = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0, 103.0]}, index=idx)
    df_v2 = pd.DataFrame({"AAPL": [200.0, 201.0, 202.0, 203.0]}, index=idx)
    chave = gerar_chave_cache(tickers=["AAPL"], periodo="1y", intervalo="1wk", moeda_base="USD", tipo_serie="precos")

    assert cache.salvar(chave, df_v1, parametros={"tickers": ["AAPL"]}) is True
    parquet_path, meta_path = cache.caminhos(chave)

    # 1) Falha persistente de PermissionError em os.replace (arquivo bloqueado por leitor concorrente)
    replace_real = os.replace

    def _replace_bloqueado(src, dst):
        raise PermissionError("[WinError 5] Acesso negado durante os.replace")

    monkeypatch.setattr(os, "replace", _replace_bloqueado)
    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.salvar(chave, df_v2, parametros={"tickers": ["AAPL"]}) is False

    # Entrada anterior deve permanecer intacta e nenhum arquivo .tmp deve restar
    assert parquet_path.exists()
    assert meta_path.exists()
    assert list(cache_dir.glob("*.tmp")) == []

    monkeypatch.setattr(os, "replace", replace_real)
    lido_v1 = cache.carregar(chave)
    assert lido_v1 is not None
    pd.testing.assert_frame_equal(lido_v1, df_v1, check_freq=False)

    # 2) Falha transitória (falha 1 vez em os.replace e depois sucede): retry conclui atualização
    tentativas = {"n": 0}

    def _replace_transitorio(src, dst):
        tentativas["n"] += 1
        if tentativas["n"] == 1:
            raise PermissionError("[WinError 5] Bloqueio transitório")
        return replace_real(src, dst)

    monkeypatch.setattr(os, "replace", _replace_transitorio)
    assert cache.salvar(chave, df_v2, parametros={"tickers": ["AAPL"]}) is True
    assert tentativas["n"] >= 2

    monkeypatch.setattr(os, "replace", replace_real)
    lido_v2 = cache.carregar(chave)
    assert lido_v2 is not None
    pd.testing.assert_frame_equal(lido_v2, df_v2, check_freq=False)


def test_leitura_concorrente_metadados_ou_parquet_nao_apaga_entrada_valida(monkeypatch, tmp_path, caplog):
    """Lote C: erro transitório de leitura concorrente (PermissionError/incompleto) não apaga cache válido."""
    cache_dir = tmp_path / "concurrent_read_cache"
    cache = CacheDados(cache_dir=cache_dir, ttl_horas=24.0)
    idx = pd.date_range("2025-01-06", periods=4, freq="W-MON")
    df = pd.DataFrame({"AAPL": [100.0, 101.0, 102.0, 103.0]}, index=idx)
    chave = gerar_chave_cache(tickers=["AAPL"], periodo="1y", intervalo="1wk", moeda_base="USD", tipo_serie="precos")

    assert cache.salvar(chave, df, parametros={"tickers": ["AAPL"]}) is True
    parquet_path, meta_path = cache.caminhos(chave)

    # 1) PermissionError ao ler .meta.json concorrentemente -> retorna None sem apagar arquivos
    read_text_real = Path.read_text

    def _read_text_bloqueado(self, *args, **kwargs):
        if self == meta_path:
            raise PermissionError("[WinError 32] Arquivo usado por outro processo")
        return read_text_real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _read_text_bloqueado)
    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.carregar(chave) is None
    assert parquet_path.exists() and meta_path.exists()

    monkeypatch.setattr(Path, "read_text", read_text_real)
    assert cache.carregar(chave) is not None

    # 2) PermissionError ao ler .parquet concorrentemente -> retorna None sem apagar arquivos
    read_parquet_real = pd.read_parquet

    def _read_parquet_bloqueado(path, *args, **kwargs):
        raise PermissionError("[WinError 32] Parquet bloqueado por escritor concorrente")

    monkeypatch.setattr(pd, "read_parquet", _read_parquet_bloqueado)
    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.carregar(chave) is None
    assert parquet_path.exists() and meta_path.exists()

    monkeypatch.setattr(pd, "read_parquet", read_parquet_real)
    lido = cache.carregar(chave)
    assert lido is not None
    pd.testing.assert_frame_equal(lido, df, check_freq=False)

    # 3) Janela intermediária de escrita concorrente (parquet presente, meta ainda não promovido): não apaga parquet
    meta_backup = meta_path.read_text(encoding="utf-8")
    meta_path.unlink()
    with caplog.at_level(logging.WARNING, logger="financas.cache"):
        assert cache.carregar(chave) is None
    assert parquet_path.exists()
    meta_path.write_text(meta_backup, encoding="utf-8")
    assert cache.carregar(chave) is not None
