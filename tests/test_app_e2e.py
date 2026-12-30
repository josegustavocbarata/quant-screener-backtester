"""Testes E2E offline da aplicação Streamlit (`app.py`) usando `AppTest`."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from financas import (
    AnalistaQuantitativo,
    Backtester,
    ConfigAnalise,
    ConfigBacktest,
    ConfigWalkForward,
    ValidadorWalkForward,
)
from financas.mercados import PARES_USD

RAIZ_REPO = Path(__file__).resolve().parent.parent
APP_PATH = RAIZ_REPO / "app.py"
DEFAULT_TIMEOUT = 15

_AGORA_UTC_FIXO = datetime(2026, 1, 15, 12, 0, tzinfo=timezone.utc)

_TICKERS_INVALIDOS: frozenset[str] = frozenset(
    {"INVALIDO999", "NAOEXISTE.ZZ", "TICKER_QUEBRADO", "XXXINVALID"}
)

_PARES_FX_PRECO_BASE: dict[str, float] = {
    "USDBRL=X": 5.10,
    "EURUSD=X": 1.08,
    "GBPUSD=X": 1.27,
    "USDJPY=X": 150.0,
    "USDCHF=X": 0.89,
    "USDCAD=X": 1.36,
    "AUDUSD=X": 0.66,
    "NZDUSD=X": 0.61,
    "USDCNY=X": 7.20,
    "USDHKD=X": 7.80,
    "USDINR=X": 83.5,
    "USDKRW=X": 1350.0,
    "USDSGD=X": 1.34,
    "USDTWD=X": 32.0,
    "USDMXN=X": 17.5,
    "USDSEK=X": 10.6,
    "USDNOK=X": 10.8,
    "USDDKK=X": 6.9,
    "USDSAR=X": 3.75,
    "USDZAR=X": 18.5,
    "USDILS=X": 3.7,
}

_N_BARRAS_POR_PERIODO: dict[str, dict[str, int]] = {
    "1d": {
        "6mo": 126,
        "1y": 252,
        "2y": 300,
        "3y": 340,
        "5y": 380,
        "10y": 420,
        "ytd": 40,
        "max": 420,
    },
    "1wk": {
        "6mo": 26,
        "1y": 52,
        "2y": 104,
        "3y": 130,
        "5y": 156,
        "10y": 200,
        "ytd": 18,
        "max": 200,
    },
    "1mo": {
        "6mo": 6,
        "1y": 12,
        "2y": 24,
        "3y": 36,
        "5y": 60,
        "10y": 84,
        "ytd": 6,
        "max": 96,
    },
}


def _seed_deterministico(texto: str) -> int:
    digest = hashlib.sha256(texto.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def _gerar_indice_temporal(periodo: str, intervalo: str) -> pd.DatetimeIndex:
    int_norm = str(intervalo).strip().lower()
    per_norm = str(periodo or "5y").strip().lower()
    n_barras = _N_BARRAS_POR_PERIODO.get(int_norm, _N_BARRAS_POR_PERIODO["1wk"]).get(per_norm, 120)
    if int_norm == "1d":
        return pd.bdate_range(end="2025-12-31", periods=n_barras)
    if int_norm == "1mo":
        return pd.date_range(end="2025-12-01", periods=n_barras, freq="MS")
    return pd.date_range(end="2025-12-29", periods=n_barras, freq="W-MON")


def _gerar_ohlcv_simbolo(simbolo: str, idx: pd.DatetimeIndex) -> dict[str, pd.Series]:
    n = len(idx)
    rng = np.random.default_rng(_seed_deterministico(f"ohlcv:{simbolo}:{n}"))
    t = np.arange(n, dtype=float)

    if simbolo in _PARES_FX_PRECO_BASE:
        base = _PARES_FX_PRECO_BASE[simbolo]
        onda = 0.03 * np.sin(2.0 * np.pi * t / max(12.0, n / 4.0))
        tend = 0.0004 * t
        close = pd.Series(base * np.exp(tend + onda), index=idx, dtype=float)
        open_s = close.shift(1).fillna(close.iloc[0]) * (1.0 + rng.normal(0.0, 0.001, size=n))
        high_s = np.maximum(close, open_s) * 1.004
        low_s = np.minimum(close, open_s) * 0.996
        vol_s = pd.Series(0.0, index=idx, dtype=float)
        return {"Close": close, "Open": open_s, "High": high_s, "Low": low_s, "Volume": vol_s}

    eh_bench = simbolo.startswith("^")
    seed_num = _seed_deterministico(simbolo)
    fase = (seed_num % 100) / 15.0
    ciclo = 12.0 + (seed_num % 7) * 2.0
    amp = 0.10 if eh_bench else 0.22
    tend = 0.0015 + ((seed_num % 5) * 0.0004)
    ruido = rng.normal(0.0, 0.008 if eh_bench else 0.014, size=n)

    preco_inicial = 5_000.0 if eh_bench else (40.0 + (seed_num % 120))
    if simbolo.endswith(".L"):
        preco_inicial = 2_400.0  # cotação em pence (GBp)
    elif simbolo.endswith(".T"):
        preco_inicial = 2_800.0  # JPY

    log_ret_acum = tend * t + amp * np.sin(2.0 * np.pi * t / ciclo + fase) + ruido
    close = pd.Series(preco_inicial * np.exp(log_ret_acum), index=idx, dtype=float)
    gap = rng.normal(0.0015, 0.012, size=n)
    open_s = (close.shift(1).fillna(close.iloc[0]) * (1.0 + gap)).clip(lower=0.1)
    spread = 0.018 if not eh_bench else 0.010
    high_s = np.maximum(close, open_s) * (1.0 + spread)
    low_s = np.minimum(close, open_s) * (1.0 - spread)
    vol_s = pd.Series(
        0.0 if eh_bench else 5_000_000.0 + float(seed_num % 3_000_000),
        index=idx,
        dtype=float,
    )
    return {"Close": close, "Open": open_s, "High": high_s, "Low": low_s, "Volume": vol_s}


def _fake_baixar_precos_yahoo(
    simbolos: list[str] | str,
    *,
    period: str | None = None,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1wk",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    _ = (start, end, auto_adjust)
    lista = [simbolos] if isinstance(simbolos, str) else list(simbolos)
    validos = [s for s in lista if s.strip().upper() not in _TICKERS_INVALIDOS]
    if not validos:
        return pd.DataFrame()

    idx = _gerar_indice_temporal(period or "5y", interval)
    campos: dict[str, dict[str, pd.Series]] = {
        "Close": {},
        "Open": {},
        "High": {},
        "Low": {},
        "Volume": {},
    }
    for simb in validos:
        ohlcv = _gerar_ohlcv_simbolo(simb, idx)
        for campo, serie in ohlcv.items():
            campos[campo][simb] = serie

    return pd.concat(
        {campo: pd.DataFrame(series_map, index=idx) for campo, series_map in campos.items()},
        axis=1,
    )


def _fake_buscar_infos_paralelo(tickers: list[str], max_workers: int = 8) -> dict[str, dict[str, Any]]:
    _ = max_workers
    infos: dict[str, dict[str, Any]] = {}
    for tk in tickers:
        tk_up = tk.strip().upper()
        if tk_up in _TICKERS_INVALIDOS:
            infos[tk] = {}
            continue
        if tk_up.endswith(".SA"):
            moeda = "BRL"
        elif tk_up.endswith(".DE"):
            moeda = "EUR"
        elif tk_up.endswith(".L"):
            moeda = "GBp"
        elif tk_up.endswith(".T"):
            moeda = "JPY"
        else:
            moeda = "USD"
        seed_num = _seed_deterministico(f"info:{tk_up}")
        infos[tk] = {
            "currency": moeda,
            "financialCurrency": moeda,
            "marketCap": float((50 + (seed_num % 400)) * 1e9),
            "trailingPE": float(12.0 + (seed_num % 20)),
            "priceToBook": float(1.5 + (seed_num % 50) / 10.0),
            "returnOnEquity": float(0.12 + (seed_num % 18) / 100.0),
            "averageVolume": float(5_000_000 + (seed_num % 2_000_000)),
        }
    return infos


def _serie_taxa_diaria_constante(taxa_anual: float, inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.Series:
    ini_ts = pd.Timestamp(inicio).normalize() - pd.Timedelta(days=15)
    fim_ts = max(pd.Timestamp(fim).normalize(), pd.Timestamp("2026-02-28"))
    dias = pd.bdate_range(ini_ts, fim_ts)
    diaria = (1.0 + taxa_anual) ** (1.0 / 252.0) - 1.0
    return pd.Series(diaria, index=dias, dtype=float)


def _bloquear_rede(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("Chamada de rede proibida durante a suíte E2E offline.")


@pytest.fixture(autouse=True)
def ambiente_mercado_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocka deterministicamente dados de mercado, FX e taxas sem qualquer acesso à rede."""
    st.cache_data.clear()

    # Preços OHLCV (ativos, benchmarks e pares FX)
    monkeypatch.setattr("financas.dados.baixar_precos_yahoo", _fake_baixar_precos_yahoo)
    monkeypatch.setattr("financas.analista.baixar_precos_yahoo", _fake_baixar_precos_yahoo)
    monkeypatch.setattr("financas.cambio.baixar_precos_yahoo", _fake_baixar_precos_yahoo)
    monkeypatch.setattr("financas.taxas.baixar_precos_yahoo", _fake_baixar_precos_yahoo)

    # Relógio UTC determinístico para descartar_barra_em_aberto
    monkeypatch.setattr("financas.dados._agora_utc", lambda: _AGORA_UTC_FIXO)
    monkeypatch.setattr("financas.analista._agora_utc", lambda: _AGORA_UTC_FIXO)

    # Metadados/fundamentos
    monkeypatch.setattr("financas.dados.buscar_infos_paralelo", _fake_buscar_infos_paralelo)
    monkeypatch.setattr("financas.analista.buscar_infos_paralelo", _fake_buscar_infos_paralelo)
    monkeypatch.setattr(
        "financas.dados.buscar_info_ticker",
        lambda tk: _fake_buscar_infos_paralelo([tk]).get(tk, {}),
    )

    # Taxas livres de risco históricas determinísticas (BCB / Yahoo ^IRX / FRED)
    monkeypatch.setattr(
        "financas.taxas.cdi_diario",
        lambda inicio, fim: _serie_taxa_diaria_constante(0.105, inicio, fim),
    )
    monkeypatch.setattr(
        "financas.taxas.treasury_diario",
        lambda inicio, fim: _serie_taxa_diaria_constante(0.045, inicio, fim),
    )
    monkeypatch.setattr(
        "financas.taxas.fred_diario",
        lambda _sids, inicio, fim: (_serie_taxa_diaria_constante(0.030, inicio, fim), ""),
    )
    monkeypatch.setattr("financas.taxas.taxa_cdi_anual", lambda: 0.105)
    monkeypatch.setattr("financas.taxas.taxa_treasury_anual", lambda: 0.045)

    # Garantia rígida de que nenhuma requisição HTTP real escape
    monkeypatch.setattr("financas.dados.sessao_http", _bloquear_rede)
    monkeypatch.setattr("financas.taxas.sessao_http", _bloquear_rede)

    # Valida que todos os pares FX esperados têm preço base configurado
    for _moeda, (simb_fx, _inv) in PARES_USD.items():
        assert simb_fx in _PARES_FX_PRECO_BASE

    yield
    st.cache_data.clear()


def _iniciar_app() -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=DEFAULT_TIMEOUT)
    at.run()
    return at


def _assert_sem_excecao_nem_traceback(at: AppTest) -> None:
    assert not at.exception, f"Exceções detectadas no AppTest: {list(at.exception)}"
    for colecao in (at.error, at.warning, at.info, at.markdown, at.caption):
        for elem in colecao:
            texto = str(elem.value)
            assert "Traceback (most recent call last):" not in texto
            assert "StreamlitValueBelowMinError" not in texto


def _clicar_carregar_dados(at: AppTest) -> AppTest:
    at.sidebar.button[0].click().run()
    return at


def _mapa_metricas(container: Any) -> dict[str, Any]:
    return {m.label: m for m in container.metric}


def _parse_metric_float(texto: str) -> float:
    limpo = texto.replace("%", "").replace(",", "").strip()
    return float(limpo)


def _assert_metrica_paridade(
    valor_ui: str,
    valor_ref: float,
    *,
    casas: int = 2,
    sufixo: str = "",
    atol: float = 0.01,
) -> None:
    if not np.isfinite(valor_ref):
        assert valor_ui == "N/D"
        return
    esperado_str = f"{valor_ref:,.{casas}f}{sufixo}"
    assert valor_ui == esperado_str
    assert np.isclose(_parse_metric_float(valor_ui), valor_ref, atol=atol)


# ----------------------------------------------------------------------
# 1. Fluxo completo nas 3 abas (Screener, Backtest custos/IR e Walk-Forward)
# ----------------------------------------------------------------------
def test_fluxo_completo_tres_abas_com_custos_ir_e_walkforward() -> None:
    at = _iniciar_app()
    _assert_sem_excecao_nem_traceback(at)
    assert any("Carregar / Atualizar Dados" in msg.value for msg in at.info)

    # Carrega carteira híbrida B3 + EUA
    at.sidebar.text_area(key="tickers_texto").set_value("PETR4.SA, VALE3.SA, AAPL, MSFT")
    at.sidebar.selectbox(key="ana_periodo").select("5y")
    at.sidebar.selectbox(key="ana_intervalo").select("1wk")
    at.sidebar.selectbox(key="ana_moeda").select("BRL")
    _clicar_carregar_dados(at)

    _assert_sem_excecao_nem_traceback(at)
    assert not at.error
    assert len(at.tabs) == 3

    # Aba 1: Screener & Correlação
    aba_sc = at.tabs[0]
    metricas_sc = _mapa_metricas(aba_sc)
    assert metricas_sc["Ativos válidos"].value == "4"
    assert metricas_sc["Moeda efetiva"].value == "BRL"
    assert len(aba_sc.dataframe) >= 1
    df_sc = aba_sc.dataframe[0].value
    assert set(df_sc.index) == {"PETR4.SA", "VALE3.SA", "AAPL", "MSFT"}

    # Interage com seletor de ativo na Aba 1
    aba_sc.selectbox(key="sc_ticker_detalhe").select("AAPL").run()
    _assert_sem_excecao_nem_traceback(at)

    # Aba 2: Backtest com custos, slippage e IR
    at.selectbox(key="bt_estrategia").select("sma")
    at.selectbox(key="bt_execucao").select("abertura")
    at.number_input(key="bt_custo_pct").set_value(0.10)
    at.number_input(key="bt_slip_pct").set_value(0.05)
    at.number_input(key="bt_ir_pct").set_value(15.0)
    at.number_input(key="bt_isencao_ir").set_value(20_000.0)
    at.number_input(key="bt_bs_n").set_value(100)
    at.button(key="btn_executar_bt").click().run()

    _assert_sem_excecao_nem_traceback(at)
    assert not at.error
    aba_bt = at.tabs[1]
    metricas_bt = _mapa_metricas(aba_bt)
    assert "CAGR (CARTEIRA (peso igual))" in metricas_bt
    assert "Sharpe Estratégia" in metricas_bt
    assert "Sharpe Buy & Hold" in metricas_bt
    assert "Max Drawdown" in metricas_bt
    assert "IR Pago" in metricas_bt
    assert len(aba_bt.dataframe) >= 2
    df_bt = aba_bt.dataframe[0].value
    assert "CARTEIRA (peso igual)" in df_bt.index

    # Troca ativo do gráfico na Aba 2
    at.selectbox(key="bt_ticker_plot").select("MSFT").run()
    _assert_sem_excecao_nem_traceback(at)

    # Aba 3: Walk-Forward & Bootstrap (herda estratégia `sma` e custos/IR)
    at.number_input(key="wf_janela_treino").set_value(50)
    at.number_input(key="wf_janela_teste").set_value(12)
    at.number_input(key="wf_bs").set_value(100)
    at.text_input(key="wf_grid_smac").set_value("5, 10")
    at.text_input(key="wf_grid_smal").set_value("20, 30")
    at.button(key="btn_executar_wf").click().run()

    _assert_sem_excecao_nem_traceback(at)
    assert not at.error
    aba_wf = at.tabs[2]
    metricas_wf = _mapa_metricas(aba_wf)
    assert "CAGR OOS (CARTEIRA (peso igual))" in metricas_wf
    assert "CAGR B&H OOS" in metricas_wf
    assert "Sharpe OOS" in metricas_wf
    assert "Max DD OOS" in metricas_wf
    assert "WFE Sharpe" in metricas_wf
    assert "p-valor Bootstrap" in metricas_wf
    # Bootstrap avulso também renderizado na Aba 3
    assert "Sharpe Observado" in metricas_wf
    assert "IC 95% Inferior" in metricas_wf
    assert "IC 95% Superior" in metricas_wf
    assert "p-valor (Sharpe <= 0)" in metricas_wf
    assert len(aba_wf.dataframe) >= 3
    df_wf = aba_wf.dataframe[0].value
    assert "CARTEIRA (peso igual)" in df_wf.index

    # Interage com seletores de curva e folds na Aba 3
    at.selectbox(key="wf_alvo_curva").select("PETR4.SA")
    at.selectbox(key="wf_ativo_fold").select("AAPL").run()
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error


# ----------------------------------------------------------------------
# 2. Regressões da auditoria
# ----------------------------------------------------------------------
def test_regressao_intervalo_1mo_aba3_sem_value_below_min_error() -> None:
    """Trocar para `intervalo='1mo'` na Aba 3 não deve disparar `StreamlitValueBelowMinError`."""
    at = _iniciar_app()

    # Primeiro carrega em 1wk para popular chaves da Aba 3 no session_state
    at.sidebar.text_area(key="tickers_texto").set_value("PETR4.SA, AAPL")
    at.sidebar.selectbox(key="ana_periodo").select("5y")
    at.sidebar.selectbox(key="ana_intervalo").select("1wk")
    _clicar_carregar_dados(at)
    _assert_sem_excecao_nem_traceback(at)
    assert at.number_input(key="wf_janela_treino").value == 60

    # Alterna para 1mo (60 barras mensais) e recarrega
    at.sidebar.selectbox(key="ana_intervalo").select("1mo")
    _clicar_carregar_dados(at)
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error

    # Janelas padrão para 1mo devem respeitar min_value (treino=36 >= 25, teste=6 >= 2)
    assert at.number_input(key="wf_janela_treino").value == 36
    assert at.number_input(key="wf_janela_teste").value == 6

    # Executa Walk-Forward em 1mo com grade compacta
    at.selectbox(key="bt_estrategia").select("sma").run()
    _assert_sem_excecao_nem_traceback(at)
    at.number_input(key="wf_bs").set_value(100)
    at.text_input(key="wf_grid_smac").set_value("2, 3")
    at.text_input(key="wf_grid_smal").set_value("6, 10")
    at.button(key="btn_executar_wf").click().run()

    _assert_sem_excecao_nem_traceback(at)
    assert not at.error
    aba_wf = at.tabs[2]
    assert "Sharpe OOS" in _mapa_metricas(aba_wf)
    assert len(aba_wf.dataframe) >= 1


def test_regressao_troca_dinamica_preset_tickers_estrategia_sem_dessincronizacao() -> None:
    """Trocar preset, tickers manuais e estratégia não deve deixar `session_state` órfão."""
    at = _iniciar_app()

    # 1. Carrega preset inicial (Híbrida B3 + EUA) e executa backtest
    _clicar_carregar_dados(at)
    _assert_sem_excecao_nem_traceback(at)
    at.selectbox(key="sc_ticker_detalhe").select("PETR4.SA")
    at.number_input(key="bt_bs_n").set_value(100)
    at.button(key="btn_executar_bt").click().run()
    _assert_sem_excecao_nem_traceback(at)
    at.selectbox(key="bt_ticker_plot").select("PETR4.SA").run()
    assert at.session_state["bt_ticker_plot"] == "PETR4.SA"

    # 2. Troca preset para Big Tech EUA -> tickers_texto sincroniza imediatamente
    at.sidebar.selectbox(key="preset_carteira").select("Big Tech EUA").run()
    _assert_sem_excecao_nem_traceback(at)
    assert "NVDA" in at.sidebar.text_area(key="tickers_texto").value
    assert "PETR4.SA" not in at.sidebar.text_area(key="tickers_texto").value
    assert any("parâmetros da barra lateral foram alterados" in w.value for w in at.warning)

    # Recarrega dados: estado dependente da carteira anterior é limpo sem erro
    _clicar_carregar_dados(at)
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error
    assert "bt_ativo_chave" not in at.session_state
    assert at.selectbox(key="sc_ticker_detalhe").value in {"AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"}

    # 3. Troca manual de tickers para outro conjunto disjunto
    at.sidebar.text_area(key="tickers_texto").set_value("PETR4.SA, VALE3.SA")
    _clicar_carregar_dados(at)
    _assert_sem_excecao_nem_traceback(at)
    assert set(at.tabs[0].dataframe[0].value.index) == {"PETR4.SA", "VALE3.SA"}

    # 4. Troca dinâmica de estratégia (sma_rsi -> rsi -> sma) com indicadores customizados
    at.checkbox(key="bt_custom_ind").set_value(True).run()
    _assert_sem_excecao_nem_traceback(at)
    assert at.number_input(key="bt_rsi_e").value == 45.0
    assert at.text_input(key="wf_grid_rsie").value == "40, 45"

    at.selectbox(key="bt_estrategia").select("rsi").run()
    _assert_sem_excecao_nem_traceback(at)
    assert at.number_input(key="bt_rsi_e").value == 30.0
    assert at.number_input(key="bt_rsi_s").value == 55.0
    assert at.text_input(key="wf_grid_rsie").value == "25, 30, 35"

    at.number_input(key="bt_bs_n").set_value(100)
    at.checkbox(key="bt_comparar_todas").set_value(False)
    at.button(key="btn_executar_bt").click().run()
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error

    at.selectbox(key="bt_estrategia").select("sma").run()
    _assert_sem_excecao_nem_traceback(at)
    assert any("foram alterados desde a última execução" in info.value for info in at.tabs[1].info)
    at.button(key="btn_executar_bt").click().run()
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error


def test_regressao_taxas_livres_manuais_com_e_sem_percentual() -> None:
    """`taxas_livres_manuais` com e sem `%` devem produzir exatamente os mesmos resultados."""

    def _rodar_com_taxas(texto_taxas: str) -> tuple[AppTest, pd.DataFrame, pd.DataFrame]:
        st.cache_data.clear()
        at = _iniciar_app()
        at.sidebar.text_area(key="tickers_texto").set_value("PETR4.SA, AAPL")
        at.sidebar.selectbox(key="ana_moeda").select("BRL")
        at.sidebar.text_input(key="ana_taxas_manuais").set_value(texto_taxas)
        _clicar_carregar_dados(at)
        _assert_sem_excecao_nem_traceback(at)
        assert not at.error

        at.selectbox(key="bt_estrategia").select("sma")
        at.checkbox(key="bt_comparar_todas").set_value(False)
        at.number_input(key="bt_bs_n").set_value(100)
        at.button(key="btn_executar_bt").click().run()
        _assert_sem_excecao_nem_traceback(at)
        assert not at.error

        return at, at.tabs[0].dataframe[0].value.copy(), at.tabs[1].dataframe[0].value.copy()

    at_sem_pct, sc_sem, bt_sem = _rodar_com_taxas("BRL=11.5, USD=4.25")
    at_com_pct, sc_com, bt_com = _rodar_com_taxas("BRL=11.5%, USD=4.25%")

    assert at_sem_pct.session_state["analise_params"][5] == (("BRL", 11.5), ("USD", 4.25))
    assert at_com_pct.session_state["analise_params"][5] == (("BRL", 11.5), ("USD", 4.25))
    pd.testing.assert_frame_equal(sc_sem, sc_com)
    pd.testing.assert_frame_equal(bt_sem, bt_com)

    # Entrada malformada exibe st.error amigável sem traceback
    at_err = _iniciar_app()
    at_err.sidebar.text_input(key="ana_taxas_manuais").set_value("BRL_SEM_IGUAL")
    _clicar_carregar_dados(at_err)
    _assert_sem_excecao_nem_traceback(at_err)
    assert any("Parâmetros de análise inválidos" in e.value for e in at_err.error)


@pytest.mark.parametrize(
    ("tickers_txt", "moeda_base", "esperado_curto", "esperado_help"),
    [
        ("PETR4.SA, VALE3.SA", "local", "Original (BRL)", "moeda original de cada ativo"),
        ("PETR4.SA, AAPL", "local", "Original (mista)", "moeda original de cada ativo"),
        ("AAPL, MSFT", "auto", "Original (USD)", "moeda original de cada ativo"),
        ("PETR4.SA, AAPL", "BRL", "BRL", "BRL"),
    ],
)
def test_regressao_rotulo_curto_card_moeda_efetiva(
    tickers_txt: str,
    moeda_base: str,
    esperado_curto: str,
    esperado_help: str,
) -> None:
    """Card `Moeda efetiva` deve exibir rótulo curto e preservar descrição completa no tooltip."""
    at = _iniciar_app()
    at.sidebar.text_area(key="tickers_texto").set_value(tickers_txt)
    at.sidebar.selectbox(key="ana_moeda").select(moeda_base)
    _clicar_carregar_dados(at)

    _assert_sem_excecao_nem_traceback(at)
    assert not at.error
    metrica = _mapa_metricas(at.tabs[0])["Moeda efetiva"]
    assert metrica.value == esperado_curto
    assert len(metrica.value) <= 18
    assert metrica.help == esperado_help


# ----------------------------------------------------------------------
# 3. Oráculo de paridade numérica (AppTest vs Backtester / ValidadorWalkForward)
# ----------------------------------------------------------------------
def test_oraculo_paridade_numerica_backtest_e_walkforward() -> None:
    """Valores renderizados em `st.metric` e tabelas devem bater com a API direta `financas`."""
    tickers = ["PETR4.SA", "VALE3.SA", "AAPL"]
    periodo = "5y"
    intervalo = "1wk"
    moeda_base = "BRL"
    taxas_manuais = {"BRL": 10.5}
    custo_pct = 0.15
    slippage_pct = 0.05
    aliquota_ir_pct = 15.0
    isencao_mensal_ir = 20_000.0
    capital_inicial = 100_000.0
    n_amostras_bs = 150
    seed_bs = 42
    janela_treino = 50
    janela_teste = 12
    grade = {"sma_curta": [5, 10], "sma_longa": [20, 30]}

    # --- Lado A: Execução via AppTest ---
    at = _iniciar_app()
    at.sidebar.text_area(key="tickers_texto").set_value(", ".join(tickers))
    at.sidebar.selectbox(key="ana_periodo").select(periodo)
    at.sidebar.selectbox(key="ana_intervalo").select(intervalo)
    at.sidebar.selectbox(key="ana_moeda").select(moeda_base)
    at.sidebar.text_input(key="ana_taxas_manuais").set_value("BRL=10.5%")
    _clicar_carregar_dados(at)
    _assert_sem_excecao_nem_traceback(at)

    # Configura e executa Backtest na Aba 2
    at.selectbox(key="bt_estrategia").select("sma")
    at.selectbox(key="bt_execucao").select("abertura")
    at.checkbox(key="bt_caixa_rf").set_value(True)
    at.number_input(key="bt_capital").set_value(capital_inicial)
    at.number_input(key="bt_custo_pct").set_value(custo_pct)
    at.number_input(key="bt_slip_pct").set_value(slippage_pct)
    at.number_input(key="bt_impacto_vol").set_value(0.0)
    at.number_input(key="bt_ir_pct").set_value(aliquota_ir_pct)
    at.number_input(key="bt_isencao_ir").set_value(isencao_mensal_ir)
    at.number_input(key="bt_bs_n").set_value(n_amostras_bs)
    at.number_input(key="bt_bs_b").set_value(0)
    at.number_input(key="bt_bs_seed").set_value(seed_bs)
    at.checkbox(key="bt_comparar_todas").set_value(False)
    at.button(key="btn_executar_bt").click().run()
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error

    # Configura e executa Walk-Forward na Aba 3
    at.selectbox(key="wf_modo").select("rolling")
    at.selectbox(key="wf_criterio").select("sharpe")
    at.number_input(key="wf_min_tr").set_value(1)
    at.number_input(key="wf_janela_treino").set_value(janela_treino)
    at.number_input(key="wf_janela_teste").set_value(janela_teste)
    at.number_input(key="wf_passo").set_value(0)
    at.number_input(key="wf_bs").set_value(n_amostras_bs)
    at.number_input(key="wf_bloco").set_value(0)
    at.number_input(key="wf_seed").set_value(seed_bs)
    at.text_input(key="wf_grid_smac").set_value("5, 10")
    at.text_input(key="wf_grid_smal").set_value("20, 30")
    at.button(key="btn_executar_wf").click().run()
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error

    # --- Lado B: Oráculo direto via API pública `financas` ---
    cfg_a = ConfigAnalise(
        tickers=tickers,
        periodo=periodo,
        intervalo=intervalo,
        moeda_base=moeda_base,
        taxas_livres_manuais=taxas_manuais,
        usar_cache=False,
    )
    analista_ref = AnalistaQuantitativo.de_config(cfg_a)
    analista_ref.extrair_dados()
    screener_ref = analista_ref.processar_screener()

    cfg_bt_ref = ConfigBacktest(
        estrategia="sma",
        custo=custo_pct / 100.0,
        caixa_rende_rf=True,
        execucao="abertura",
        slippage_base=slippage_pct / 100.0,
        impacto_volume=0.0,
        capital_inicial=capital_inicial,
        aliquota_ir=aliquota_ir_pct / 100.0,
        isencao_mensal_ir=isencao_mensal_ir,
        penalidade_sem_volume=0.01,
    )
    bt_ref = Backtester.de_config(analista_ref, cfg_bt_ref)
    resumo_bt_ref = bt_ref.executar()
    sig_bt_ref = bt_ref.avaliar_significancia(n_amostras=n_amostras_bs, tamanho_bloco=None, seed=seed_bs)

    cfg_wf_ref = ConfigWalkForward(
        modo="rolling",
        janela_treino=janela_treino,
        janela_teste=janela_teste,
        passo=None,
        grade_parametros=grade,
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=n_amostras_bs,
        tamanho_bloco_bootstrap=None,
        seed_bootstrap=seed_bs,
    )
    wf_ref = ValidadorWalkForward.de_config(analista_ref, cfg_bt_ref, cfg_wf_ref)
    resumo_wf_ref = wf_ref.executar()
    sig_wf_ref = wf_ref.avaliar_significancia(n_amostras=n_amostras_bs, tamanho_bloco=None, seed=seed_bs)

    # --- Comparação de paridade: Screener ---
    df_sc_ui = at.tabs[0].dataframe[0].value
    pd.testing.assert_frame_equal(df_sc_ui, screener_ref, check_dtype=False, rtol=1e-9, atol=1e-9)

    # --- Comparação de paridade: Backtest (st.metric + tabelas) ---
    aba_bt = at.tabs[1]
    metricas_bt = _mapa_metricas(aba_bt)
    linha_bt = resumo_bt_ref.loc["CARTEIRA (peso igual)"]

    _assert_metrica_paridade(
        metricas_bt["CAGR (CARTEIRA (peso igual))"].value,
        float(linha_bt["CAGR_Estrat_%"]),
        sufixo="%",
    )
    _assert_metrica_paridade(metricas_bt["Sharpe Estratégia"].value, float(linha_bt["Sharpe_Estrat"]))
    _assert_metrica_paridade(metricas_bt["Sharpe Buy & Hold"].value, float(linha_bt["Sharpe_BH"]))
    _assert_metrica_paridade(metricas_bt["Max Drawdown"].value, float(linha_bt["MaxDD_Estrat_%"]), sufixo="%")
    _assert_metrica_paridade(metricas_bt["IR Pago"].value, float(linha_bt["IR_Pago"]))

    df_bt_ui = aba_bt.dataframe[0].value
    df_sig_bt_ui = aba_bt.dataframe[1].value
    pd.testing.assert_frame_equal(df_bt_ui, resumo_bt_ref, check_dtype=False, rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(df_sig_bt_ui, sig_bt_ref.round(4), check_dtype=False, rtol=1e-9, atol=1e-9)

    # --- Comparação de paridade: Walk-Forward (st.metric + tabelas) ---
    aba_wf = at.tabs[2]
    metricas_wf = _mapa_metricas(aba_wf)
    linha_wf = resumo_wf_ref.loc["CARTEIRA (peso igual)"]

    _assert_metrica_paridade(
        metricas_wf["CAGR OOS (CARTEIRA (peso igual))"].value,
        float(linha_wf["CAGR_OOS_%"]),
        sufixo="%",
    )
    _assert_metrica_paridade(metricas_wf["CAGR B&H OOS"].value, float(linha_wf["CAGR_BH_OOS_%"]), sufixo="%")
    _assert_metrica_paridade(metricas_wf["Sharpe OOS"].value, float(linha_wf["Sharpe_OOS"]))
    _assert_metrica_paridade(metricas_wf["Max DD OOS"].value, float(linha_wf["MaxDD_OOS_%"]), sufixo="%")
    _assert_metrica_paridade(metricas_wf["WFE Sharpe"].value, float(linha_wf["WFE_Sharpe"]))
    _assert_metrica_paridade(
        metricas_wf["p-valor Bootstrap"].value,
        float(linha_wf["Bootstrap_P_Valor"]),
        casas=3,
        atol=0.001,
    )

    df_wf_ui = aba_wf.dataframe[0].value
    df_sig_wf_ui = aba_wf.dataframe[2].value
    pd.testing.assert_frame_equal(df_wf_ui, resumo_wf_ref.round(3), check_dtype=False, rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(df_sig_wf_ui, sig_wf_ref.round(4), check_dtype=False, rtol=1e-9, atol=1e-9)


# ----------------------------------------------------------------------
# 4. Matriz parametrizada de casos de borda
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("cenario", "tickers_txt", "periodo", "intervalo", "moeda_base", "execucao", "esperado"),
    [
        pytest.param(
            "tickers_vazios",
            "   ",
            "5y",
            "1wk",
            "auto",
            "abertura",
            {"erro_carregamento": True},
            id="tickers_vazios",
        ),
        pytest.param(
            "ticker_invalido_misturado_com_valido",
            "AAPL, INVALIDO999, MSFT",
            "5y",
            "1wk",
            "auto",
            "abertura",
            {"n_ativos": 2, "ativos_esperados": {"AAPL", "MSFT"}, "tem_carteira": True},
            id="ticker_invalido_misturado",
        ),
        pytest.param(
            "carteira_um_unico_ativo",
            "AAPL",
            "5y",
            "1wk",
            "auto",
            "abertura",
            {"n_ativos": 1, "ativos_esperados": {"AAPL"}, "tem_carteira": False},
            id="carteira_1_ativo",
        ),
        pytest.param(
            "moeda_auto_mista",
            "PETR4.SA, AAPL",
            "5y",
            "1wk",
            "auto",
            "abertura",
            {"n_ativos": 2, "moeda_card": "BRL", "tem_carteira": True},
            id="moeda_auto",
        ),
        pytest.param(
            "moeda_local_mista",
            "PETR4.SA, AAPL",
            "5y",
            "1wk",
            "local",
            "abertura",
            {
                "n_ativos": 2,
                "moeda_card": "Original (mista)",
                "tem_carteira": True,
                "erro_wf_contem": "moedas mistas sem conversão cambial",
            },
            id="moeda_local_mista",
        ),
        pytest.param(
            "moeda_local_homogenea",
            "PETR4.SA, VALE3.SA",
            "5y",
            "1wk",
            "local",
            "abertura",
            {"n_ativos": 2, "moeda_card": "Original (BRL)", "tem_carteira": True},
            id="moeda_local_homogenea",
        ),
        pytest.param(
            "moeda_brl_explicita",
            "PETR4.SA, AAPL",
            "5y",
            "1wk",
            "BRL",
            "abertura",
            {"n_ativos": 2, "moeda_card": "BRL", "tem_carteira": True},
            id="moeda_brl",
        ),
        pytest.param(
            "execucao_abertura",
            "PETR4.SA, AAPL",
            "5y",
            "1wk",
            "BRL",
            "abertura",
            {"n_ativos": 2, "execucao": "abertura", "tem_carteira": True},
            id="execucao_abertura",
        ),
        pytest.param(
            "execucao_fechamento",
            "PETR4.SA, AAPL",
            "5y",
            "1wk",
            "BRL",
            "fechamento",
            {"n_ativos": 2, "execucao": "fechamento", "tem_carteira": True},
            id="execucao_fechamento",
        ),
        pytest.param(
            "janela_insuficiente_wf",
            "PETR4.SA, AAPL",
            "1y",
            "1wk",
            "BRL",
            "abertura",
            {
                "n_ativos": 2,
                "bt_sma_curta": 5,
                "bt_sma_longa": 15,
                "erro_wf_contem": "Erro na validação Walk-Forward",
                "tem_carteira": True,
            },
            id="janela_insuficiente_wf",
        ),
    ],
)
def test_matriz_casos_de_borda(
    cenario: str,
    tickers_txt: str,
    periodo: str,
    intervalo: str,
    moeda_base: str,
    execucao: str,
    esperado: dict[str, Any],
) -> None:
    """Cobre casos de borda da interface Streamlit sem exceções não tratadas."""
    _ = cenario
    at = _iniciar_app()
    at.sidebar.text_area(key="tickers_texto").set_value(tickers_txt)
    at.sidebar.selectbox(key="ana_periodo").select(periodo)
    at.sidebar.selectbox(key="ana_intervalo").select(intervalo)
    at.sidebar.selectbox(key="ana_moeda").select(moeda_base)
    _clicar_carregar_dados(at)
    _assert_sem_excecao_nem_traceback(at)

    if esperado.get("erro_carregamento"):
        assert any("Parâmetros de análise inválidos" in e.value for e in at.error)
        assert len(at.tabs) == 0
        return

    assert not at.error
    assert len(at.tabs) == 3

    aba_sc = at.tabs[0]
    metricas_sc = _mapa_metricas(aba_sc)
    assert metricas_sc["Ativos válidos"].value == str(esperado["n_ativos"])

    if "ativos_esperados" in esperado:
        assert set(aba_sc.dataframe[0].value.index) == esperado["ativos_esperados"]
    if "moeda_card" in esperado:
        assert metricas_sc["Moeda efetiva"].value == esperado["moeda_card"]

    if esperado["n_ativos"] == 1:
        assert any("pelo menos 2 ativos válidos" in info.value for info in aba_sc.info)

    # Executa Backtest na Aba 2
    at.selectbox(key="bt_estrategia").select("sma")
    at.selectbox(key="bt_execucao").select(execucao)
    if "bt_sma_curta" in esperado and "bt_sma_longa" in esperado:
        at.checkbox(key="bt_custom_ind").set_value(True).run()
        at.number_input(key="bt_sma_c").set_value(int(esperado["bt_sma_curta"]))
        at.number_input(key="bt_sma_l").set_value(int(esperado["bt_sma_longa"]))
    at.checkbox(key="bt_comparar_todas").set_value(False)
    at.number_input(key="bt_bs_n").set_value(100)
    at.button(key="btn_executar_bt").click().run()
    _assert_sem_excecao_nem_traceback(at)
    assert not at.error

    aba_bt = at.tabs[1]
    df_bt = aba_bt.dataframe[0].value
    if esperado["tem_carteira"]:
        assert "CARTEIRA (peso igual)" in df_bt.index
    else:
        assert "CARTEIRA (peso igual)" not in df_bt.index
        assert any("requer pelo menos 2 ativos válidos" in info.value for info in aba_bt.info)

    if "execucao" in esperado:
        assert any(f"execução `{esperado['execucao']}`" in cap.value for cap in at.tabs[2].caption)

    # Executa Walk-Forward na Aba 3
    at.number_input(key="wf_bs").set_value(100)
    at.text_input(key="wf_grid_smac").set_value("5, 10")
    at.text_input(key="wf_grid_smal").set_value("20, 30")
    erro_wf_contem = esperado.get("erro_wf_contem")
    if not erro_wf_contem:
        at.number_input(key="wf_janela_treino").set_value(50)
        at.number_input(key="wf_janela_teste").set_value(12)
    at.button(key="btn_executar_wf").click().run()
    _assert_sem_excecao_nem_traceback(at)

    aba_wf = at.tabs[2]
    if erro_wf_contem:
        assert any(erro_wf_contem in e.value for e in aba_wf.error)
    else:
        assert not aba_wf.error
        df_wf = aba_wf.dataframe[0].value
        if esperado["tem_carteira"]:
            assert "CARTEIRA (peso igual)" in df_wf.index
        else:
            assert "CARTEIRA (peso igual)" not in df_wf.index
            assert "CAGR OOS (AAPL)" in _mapa_metricas(aba_wf)


def test_execucao_abertura_vs_fechamento_produz_resultados_distintos_e_coerentes() -> None:
    """Confirma que alternar `execucao` entre `abertura` e `fechamento` altera o backtest no AppTest."""

    def _executar_modo(modo_exec: str) -> pd.DataFrame:
        st.cache_data.clear()
        at = _iniciar_app()
        at.sidebar.text_area(key="tickers_texto").set_value("PETR4.SA, AAPL")
        at.sidebar.selectbox(key="ana_moeda").select("BRL")
        _clicar_carregar_dados(at)
        at.selectbox(key="bt_estrategia").select("sma")
        at.selectbox(key="bt_execucao").select(modo_exec)
        at.checkbox(key="bt_comparar_todas").set_value(False)
        at.number_input(key="bt_bs_n").set_value(100)
        at.button(key="btn_executar_bt").click().run()
        _assert_sem_excecao_nem_traceback(at)
        assert not at.error
        return at.tabs[1].dataframe[0].value.copy()

    df_abertura = _executar_modo("abertura")
    df_fechamento = _executar_modo("fechamento")

    assert not np.isclose(
        float(df_abertura.loc["CARTEIRA (peso igual)", "CAGR_Estrat_%"]),
        float(df_fechamento.loc["CARTEIRA (peso igual)", "CAGR_Estrat_%"]),
        atol=1e-6,
    )
