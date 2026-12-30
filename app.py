"""Interface web Streamlit para o `quant-screener-backtester` (API pública de `financas`)."""

from __future__ import annotations

import logging
import math
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import plotly.graph_objects as go

try:
    import streamlit as st
except ModuleNotFoundError:  # pragma: no cover - permite importar contratos sem Streamlit instalado
    st = None  # type: ignore[assignment]

try:
    from financas import (
        AnalistaQuantitativo,
        Backtester,
        ConfigAnalise,
        ConfigBacktest,
        ConfigWalkForward,
        ResultadoWalkForward,
        ValidadorWalkForward,
        __version__,
        bootstrap_sharpe,
        configurar_logging,
        graficos,
        listar_mercados,
    )
except ModuleNotFoundError:  # pragma: no cover - fallback para execução direta a partir do repositório
    _src_dir = Path(__file__).resolve().parent / "src"
    if _src_dir.is_dir() and str(_src_dir) not in sys.path:
        sys.path.insert(0, str(_src_dir))
    from financas import (
        AnalistaQuantitativo,
        Backtester,
        ConfigAnalise,
        ConfigBacktest,
        ConfigWalkForward,
        ResultadoWalkForward,
        ValidadorWalkForward,
        __version__,
        bootstrap_sharpe,
        configurar_logging,
        graficos,
        listar_mercados,
    )

F = TypeVar("F", bound=Callable[..., Any])

CACHE_TTL_SEGUNDOS = 1800
CACHE_MAX_ENTRADAS = 16

PRESETS_CARTEIRAS: dict[str, list[str]] = {
    "Híbrida B3 + EUA": ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "AAPL", "MSFT", "SPY"],
    "Big Tech EUA": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN"],
    "Blue Chips B3": ["PETR4.SA", "VALE3.SA", "ITUB4.SA", "WEGE3.SA", "BOVA11.SA"],
    "Global Multi-Moeda": ["AAPL", "PETR4.SA", "SAP.DE", "SHEL.L", "7203.T"],
}

PERIODOS_VALIDOS: tuple[str, ...] = ("6mo", "1y", "2y", "3y", "5y", "10y", "ytd", "max")
INTERVALOS_VALIDOS: tuple[str, ...] = ("1d", "1wk", "1mo")
MOEDAS_BASE_OPCOES: tuple[str, ...] = ("auto", "local", *sorted(AnalistaQuantitativo.MOEDAS_SUPORTADAS))
ESTRATEGIAS_LABELS: dict[str, str] = {
    "sma": "SMA (Cruzamento de Médias)",
    "rsi": "RSI (Reversão à Média)",
    "sma_rsi": "SMA + RSI (Combinada)",
}
EXECUCOES_VALIDAS: tuple[str, ...] = ("abertura", "fechamento")
MODOS_WF_VALIDOS: tuple[str, ...] = ("rolling", "anchored")
CRITERIOS_WF_VALIDOS: tuple[str, ...] = ("sharpe", "retorno_total", "calmar", "sortino")
CRITERIOS_WF_LABELS: dict[str, str] = {
    "sharpe": "Sharpe",
    "retorno_total": "Retorno Total",
    "calmar": "Calmar",
    "sortino": "Sortino",
}

_RE_SEPARADOR_LISTA = re.compile(r"[\s,;]+")


def _cache_data(**kwargs: Any) -> Callable[[F], F]:
    """Aplica `st.cache_data` quando o Streamlit está disponível; caso contrário, no-op."""
    if st is not None and hasattr(st, "cache_data"):
        return st.cache_data(**kwargs)

    def _decorator(func: F) -> F:
        return func

    return _decorator


# ----------------------------------------------------------------------
# Parsers, construtores de configuração e helpers de formatação
# ----------------------------------------------------------------------
def parsear_tickers(texto: str) -> list[str]:
    """Extrai, normaliza (maiúsculas) e remove duplicatas de uma lista textual de tickers."""
    if not texto or not texto.strip():
        return []
    tokens = [tok.strip().upper() for tok in _RE_SEPARADOR_LISTA.split(texto.strip()) if tok.strip()]
    return list(dict.fromkeys(tokens))


def parsear_lista_numerica(texto: str, tipo: type[int] | type[float] = int) -> list[int | float]:
    """Converte uma sequência textual separada por vírgula/espaço em lista tipada e única."""
    if not texto or not texto.strip():
        raise ValueError("Informe ao menos um valor numérico na grade.")
    tokens = [tok.strip() for tok in _RE_SEPARADOR_LISTA.split(texto.strip()) if tok.strip()]
    valores: list[int | float] = []
    for tok in tokens:
        try:
            num = float(tok)
        except ValueError as exc:
            raise ValueError(f"Valor inválido na grade: '{tok}'.") from exc
        if not math.isfinite(num):
            raise ValueError(f"Valor não finito na grade: '{tok}'.")
        if tipo is int:
            if not num.is_integer():
                raise ValueError(f"Esperado número inteiro na grade, recebido: '{tok}'.")
            val: int | float = int(num)
        else:
            val = float(num)
        if val not in valores:
            valores.append(val)
    if not valores:
        raise ValueError("Informe ao menos um valor numérico válido na grade.")
    return valores


def parsear_taxas_manuais(texto: str) -> dict[str, float]:
    """Converte texto no formato `MOEDA=TAXA` (ex.: `BRL=11.5, INR=6.5`) em dicionário."""
    if not texto or not texto.strip():
        return {}
    resultado: dict[str, float] = {}
    itens = [item.strip() for item in re.split(r"[\n,;]+", texto.strip()) if item.strip()]
    for item in itens:
        if "=" not in item:
            raise ValueError(f"Formato inválido em taxas manuais: '{item}'. Use MOEDA=TAXA (ex.: INR=6.5).")
        moeda_raw, taxa_raw = item.split("=", maxsplit=1)
        moeda = moeda_raw.strip().upper()
        if not moeda:
            raise ValueError(f"Código de moeda vazio em '{item}'.")
        try:
            taxa = float(taxa_raw.strip().rstrip("%").strip())
        except ValueError as exc:
            raise ValueError(f"Taxa inválida para {moeda}: '{taxa_raw.strip()}'.") from exc
        if not math.isfinite(taxa):
            raise ValueError(f"Taxa não finita para {moeda}.")
        resultado[moeda] = taxa
    return resultado


def formatar_numero(
    valor: Any,
    *,
    casas: int = 2,
    prefixo: str = "",
    sufixo: str = "",
    fallback: str = "N/D",
) -> str:
    """Formata um número finito com segurança, retornando `fallback` para None/NaN/Inf."""
    if valor is None or isinstance(valor, bool):
        return fallback
    try:
        num = float(valor)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(num):
        return fallback
    return f"{prefixo}{num:,.{casas}f}{sufixo}"


def montar_config_analise(
    *,
    tickers: list[str],
    periodo: str = "5y",
    intervalo: str = "1wk",
    rsi_janela: int = 14,
    moeda_base: str = "auto",
    taxas_livres_manuais: dict[str, float] | None = None,
    usar_cache: bool = True,
    forcar_atualizacao: bool = False,
    cache_ttl_horas: float = 24.0,
) -> ConfigAnalise:
    """Constrói e valida `ConfigAnalise` a partir dos controles da interface."""
    return ConfigAnalise(
        tickers=tickers,
        periodo=periodo,
        intervalo=intervalo,
        rsi_janela=int(rsi_janela),
        moeda_base=moeda_base,
        taxas_livres_manuais=dict(taxas_livres_manuais or {}),
        usar_cache=bool(usar_cache),
        forcar_atualizacao=bool(forcar_atualizacao),
        cache_ttl_horas=float(cache_ttl_horas),
    )


def montar_config_backtest(
    *,
    estrategia: str = "sma_rsi",
    custo_pct: float = 0.10,
    sma_curta: int | None = None,
    sma_longa: int | None = None,
    rsi_entrada: float | None = None,
    rsi_saida: float | None = None,
    caixa_rende_rf: bool = True,
    execucao: str = "abertura",
    stop_loss_pct: float | None = None,
    trailing_stop_pct: float | None = None,
    atr_mult: float | None = None,
    atr_janela: int = 14,
    slippage_base_pct: float = 0.0,
    impacto_volume: float = 0.0,
    capital_inicial: float = 100_000.0,
    aliquota_ir_pct: float = 0.0,
    isencao_mensal_ir: float = 0.0,
    penalidade_sem_volume_pct: float = 1.0,
) -> ConfigBacktest:
    """Constrói e valida `ConfigBacktest` convertendo campos percentuais da UI para frações."""
    if stop_loss_pct is not None and float(stop_loss_pct) < 0.0:
        raise ValueError("`stop_loss_pct` deve ser >= 0 (use 0 para desativar).")
    if trailing_stop_pct is not None and float(trailing_stop_pct) < 0.0:
        raise ValueError("`trailing_stop_pct` deve ser >= 0 (use 0 para desativar).")
    if atr_mult is not None and float(atr_mult) < 0.0:
        raise ValueError("`atr_mult` deve ser >= 0 (use 0 para desativar).")

    sl = None if (stop_loss_pct is None or float(stop_loss_pct) == 0.0) else float(stop_loss_pct) / 100.0
    ts = None if (trailing_stop_pct is None or float(trailing_stop_pct) == 0.0) else float(trailing_stop_pct) / 100.0
    am = None if (atr_mult is None or float(atr_mult) == 0.0) else float(atr_mult)
    return ConfigBacktest(
        estrategia=estrategia,
        custo=float(custo_pct) / 100.0,
        sma_curta=sma_curta,
        sma_longa=sma_longa,
        rsi_entrada=rsi_entrada,
        rsi_saida=rsi_saida,
        caixa_rende_rf=bool(caixa_rende_rf),
        execucao=execucao,
        stop_loss=sl,
        trailing_stop=ts,
        atr_mult=am,
        atr_janela=int(atr_janela),
        slippage_base=float(slippage_base_pct) / 100.0,
        impacto_volume=float(impacto_volume),
        capital_inicial=float(capital_inicial),
        aliquota_ir=float(aliquota_ir_pct) / 100.0,
        isencao_mensal_ir=float(isencao_mensal_ir),
        penalidade_sem_volume=float(penalidade_sem_volume_pct) / 100.0,
    )


def montar_grade_walkforward(
    estrategia: str,
    *,
    sma_curta_texto: str = "5, 10, 15",
    sma_longa_texto: str = "20, 30, 40",
    rsi_entrada_texto: str = "25, 30, 35",
    rsi_saida_texto: str = "55, 65, 75",
) -> dict[str, list[int | float]]:
    """Monta o dicionário `grade_parametros` coerente com a estratégia selecionada."""
    est = str(estrategia).strip().lower()
    if est == "sma":
        return {
            "sma_curta": parsear_lista_numerica(sma_curta_texto, tipo=int),
            "sma_longa": parsear_lista_numerica(sma_longa_texto, tipo=int),
        }
    if est == "rsi":
        return {
            "rsi_entrada": parsear_lista_numerica(rsi_entrada_texto, tipo=float),
            "rsi_saida": parsear_lista_numerica(rsi_saida_texto, tipo=float),
        }
    if est == "sma_rsi":
        return {
            "sma_curta": parsear_lista_numerica(sma_curta_texto, tipo=int),
            "sma_longa": parsear_lista_numerica(sma_longa_texto, tipo=int),
            "rsi_entrada": parsear_lista_numerica(rsi_entrada_texto, tipo=float),
            "rsi_saida": parsear_lista_numerica(rsi_saida_texto, tipo=float),
        }
    raise ValueError(f"Estratégia inválida para grade walk-forward: '{estrategia}'.")


def montar_config_walkforward(
    *,
    modo: str = "rolling",
    janela_treino: int = 60,
    janela_teste: int = 13,
    passo: int | None = None,
    grade_parametros: dict[str, list[int | float]] | None = None,
    criterio_selecao: str = "sharpe",
    min_trades_treino: int = 1,
    n_amostras_bootstrap: int = 1000,
    tamanho_bloco_bootstrap: int | None = None,
    seed_bootstrap: int | None = 42,
) -> ConfigWalkForward:
    """Constrói e valida `ConfigWalkForward` para a camada de interface."""
    if tamanho_bloco_bootstrap is not None and int(tamanho_bloco_bootstrap) < 0:
        raise ValueError("`tamanho_bloco_bootstrap` deve ser >= 0 (use 0 para automático).")
    if passo is not None and int(passo) < 0:
        raise ValueError("`passo` deve ser >= 0 (use 0 para igual à janela de teste).")
    bloco = (
        None
        if (tamanho_bloco_bootstrap is None or int(tamanho_bloco_bootstrap) == 0)
        else int(tamanho_bloco_bootstrap)
    )
    passo_eff = None if (passo is None or int(passo) == 0) else int(passo)
    return ConfigWalkForward(
        modo=modo,
        janela_treino=int(janela_treino),
        janela_teste=int(janela_teste),
        passo=passo_eff,
        grade_parametros=grade_parametros,
        criterio_selecao=criterio_selecao,
        min_trades_treino=int(min_trades_treino),
        n_amostras_bootstrap=int(n_amostras_bootstrap),
        tamanho_bloco_bootstrap=bloco,
        seed_bootstrap=seed_bootstrap,
    )


# ----------------------------------------------------------------------
# Guardas seguros para figuras Plotly, KPIs e Bootstrap
# ----------------------------------------------------------------------
def preparar_figura_plotly(fig: go.Figure | None, *, altura: int | None = None) -> go.Figure | None:
    """Ajusta figura Plotly para largura responsiva no Streamlit, preservando `None`."""
    if fig is None:
        return None
    layout_kwargs: dict[str, Any] = {
        "autosize": True,
        "width": None,
        "margin": dict(l=40, r=20, t=55, b=40),
    }
    if altura is not None:
        layout_kwargs["height"] = altura
    fig.update_layout(**layout_kwargs)
    return fig


def formatar_moeda_efetiva(
    rotulo_api: str | None,
    screener: pd.DataFrame | None = None,
) -> tuple[str, str | None]:
    """Formata o rótulo curto de moeda efetiva e preserva a descrição original da API para tooltip."""
    if rotulo_api is None:
        return "N/D", None

    descricao_api = str(rotulo_api).strip()
    if not descricao_api or descricao_api.upper() == "N/D":
        return "N/D", None

    norm = descricao_api.lower()
    eh_original = norm in {"local", "auto"} or "original" in norm or "nativ" in norm
    if not eh_original:
        return descricao_api.upper(), descricao_api

    if screener is not None and not screener.empty and "Moeda_Orig" in screener.columns:
        moedas_validas = [
            str(valor).strip().upper()
            for valor in screener["Moeda_Orig"].dropna().tolist()
            if str(valor).strip() and str(valor).strip().upper() not in {"NAN", "NONE", "N/D"}
        ]
        moedas_unicas = list(dict.fromkeys(moedas_validas))
        if len(moedas_unicas) == 1:
            return f"Original ({moedas_unicas[0]})", descricao_api
        if len(moedas_unicas) > 1:
            return "Original (mista)", descricao_api

    return "Auto (nativa)", descricao_api


def resumo_kpis_screener(analista: AnalistaQuantitativo | None) -> dict[str, Any]:
    """Extrai KPIs principais do screener com guardas para objeto `None` ou tabela vazia."""
    vazio: dict[str, Any] = {
        "n_ativos": 0,
        "moeda_efetiva": "N/D",
        "moeda_efetiva_help": None,
        "melhor_sharpe_ticker": "N/D",
        "melhor_sharpe": np.nan,
        "maior_cagr_ticker": "N/D",
        "maior_cagr": np.nan,
        "data_inicio": "N/D",
        "data_fim": "N/D",
    }
    if analista is None or analista.screener.empty:
        return vazio

    sc = analista.screener
    sharpe_valid = sc["Sharpe"].dropna() if "Sharpe" in sc.columns else pd.Series(dtype=float)
    cagr_valid = sc["CAGR_%"].dropna() if "CAGR_%" in sc.columns else pd.Series(dtype=float)

    data_inicio = "N/D"
    data_fim = "N/D"
    if not analista.dados_precos.empty:
        idx = analista.dados_precos.index
        data_inicio = pd.Timestamp(idx.min()).strftime("%Y-%m-%d")
        data_fim = pd.Timestamp(idx.max()).strftime("%Y-%m-%d")

    moeda_curta, moeda_help = formatar_moeda_efetiva(analista.rotulo_moeda(), sc)
    if moeda_curta == "Auto (nativa)" and analista.moeda_de:
        moedas_ativos = list(
            dict.fromkeys(
                str(analista.moeda_de[t]).strip().upper()
                for t in sc.index
                if t in analista.moeda_de and str(analista.moeda_de[t]).strip()
            )
        )
        if len(moedas_ativos) == 1:
            moeda_curta = f"Original ({moedas_ativos[0]})"
        elif len(moedas_ativos) > 1:
            moeda_curta = "Original (mista)"

    return {
        "n_ativos": int(len(sc)),
        "moeda_efetiva": moeda_curta,
        "moeda_efetiva_help": moeda_help,
        "melhor_sharpe_ticker": str(sharpe_valid.idxmax()) if not sharpe_valid.empty else "N/D",
        "melhor_sharpe": float(sharpe_valid.max()) if not sharpe_valid.empty else np.nan,
        "maior_cagr_ticker": str(cagr_valid.idxmax()) if not cagr_valid.empty else "N/D",
        "maior_cagr": float(cagr_valid.max()) if not cagr_valid.empty else np.nan,
        "data_inicio": data_inicio,
        "data_fim": data_fim,
    }


def resumo_kpis_backtest(bt: Backtester | None) -> dict[str, Any]:
    """Extrai KPIs consolidados do backtest (carteira 1/N se existir, senão primeiro ativo)."""
    vazio: dict[str, Any] = {
        "rotulo": "N/D",
        "cagr_est": np.nan,
        "cagr_bh": np.nan,
        "sharpe_est": np.nan,
        "sharpe_bh": np.nan,
        "max_dd_est": np.nan,
        "ir_pago": np.nan,
        "turnover": np.nan,
    }
    if bt is None or bt.resumo.empty:
        return vazio

    chave = "CARTEIRA (peso igual)" if "CARTEIRA (peso igual)" in bt.resumo.index else str(bt.resumo.index[0])
    linha = bt.resumo.loc[chave]
    return {
        "rotulo": chave,
        "cagr_est": float(linha.get("CAGR_Estrat_%", np.nan)),
        "cagr_bh": float(linha.get("CAGR_BH_%", np.nan)),
        "sharpe_est": float(linha.get("Sharpe_Estrat", np.nan)),
        "sharpe_bh": float(linha.get("Sharpe_BH", np.nan)),
        "max_dd_est": float(linha.get("MaxDD_Estrat_%", np.nan)),
        "ir_pago": float(linha.get("IR_Pago", np.nan)),
        "turnover": float(linha.get("Turnover_Anual", np.nan)),
    }


def resumo_kpis_walkforward(wf: ValidadorWalkForward | None) -> dict[str, Any]:
    """Extrai KPIs consolidados OOS do walk-forward (carteira 1/N se existir, senão primeiro ativo)."""
    vazio: dict[str, Any] = {
        "rotulo": "N/D",
        "cagr_oos": np.nan,
        "cagr_bh_oos": np.nan,
        "sharpe_oos": np.nan,
        "max_dd_oos": np.nan,
        "wfe_retorno": np.nan,
        "wfe_sharpe": np.nan,
        "p_valor": np.nan,
    }
    if wf is None or wf.resumo.empty:
        return vazio

    chave = "CARTEIRA (peso igual)" if "CARTEIRA (peso igual)" in wf.resumo.index else str(wf.resumo.index[0])
    linha = wf.resumo.loc[chave]
    return {
        "rotulo": chave,
        "cagr_oos": float(linha.get("CAGR_OOS_%", np.nan)),
        "cagr_bh_oos": float(linha.get("CAGR_BH_OOS_%", np.nan)),
        "sharpe_oos": float(linha.get("Sharpe_OOS", np.nan)),
        "max_dd_oos": float(linha.get("MaxDD_OOS_%", np.nan)),
        "wfe_retorno": float(linha.get("WFE_Retorno", np.nan)),
        "wfe_sharpe": float(linha.get("WFE_Sharpe", np.nan)),
        "p_valor": float(linha.get("Bootstrap_P_Valor", np.nan)),
    }


def obter_figuras_screener(
    analista: AnalistaQuantitativo | None,
    *,
    ticker_detalhe: str | None = None,
    par_correlacao: tuple[str, str] | None = None,
) -> dict[str, go.Figure | None]:
    """Constrói figuras da aba Screener/Correlação com guardas contra séries vazias e `None`."""
    figs: dict[str, go.Figure | None] = {
        "risco_retorno": None,
        "drawdown": None,
        "correlacao": None,
        "correlacao_movel": None,
        "ativo": None,
    }
    if analista is None or analista.dados_precos.empty:
        return figs

    if not analista.screener.empty and {"Volatilidade_%", "CAGR_%"}.issubset(analista.screener.columns):
        if not analista.screener.dropna(subset=["Volatilidade_%", "CAGR_%"]).empty:
            figs["risco_retorno"] = preparar_figura_plotly(graficos.grafico_risco_retorno(analista), altura=460)

    figs["drawdown"] = preparar_figura_plotly(graficos.grafico_drawdown(analista), altura=400)

    ativos_corr = (
        list(analista.screener.index)
        if not analista.screener.empty
        else list(analista.retornos.columns)
    )
    ativos_corr = [t for t in ativos_corr if t in analista.retornos.columns]
    if len(ativos_corr) >= 2 and not analista.retornos[ativos_corr].dropna(how="all").empty:
        figs["correlacao"] = preparar_figura_plotly(graficos.grafico_correlacao(analista), altura=460)

        a1, a2 = par_correlacao if par_correlacao is not None else (ativos_corr[0], ativos_corr[1])
        if a1 != a2 and a1 in analista.retornos.columns and a2 in analista.retornos.columns:
            fig_movel = graficos.grafico_correlacao_movel(analista, a1, a2)
            figs["correlacao_movel"] = preparar_figura_plotly(fig_movel, altura=400)

    alvo_ativo = ticker_detalhe or (ativos_corr[0] if ativos_corr else None)
    if (
        alvo_ativo is not None
        and not analista.precos_nativos.empty
        and alvo_ativo in analista.precos_nativos.columns
        and not analista.precos_nativos[alvo_ativo].dropna().empty
    ):
        figs["ativo"] = preparar_figura_plotly(graficos.grafico_ativo(analista, alvo_ativo), altura=520)

    return figs


def obter_figuras_backtest(
    analista: AnalistaQuantitativo | None,
    bt: Backtester | None,
    *,
    ticker_alvo: str | None = None,
    bts_comparativo: Mapping[str, Backtester] | None = None,
    alvo_unificado: str = "CARTEIRA",
) -> dict[str, go.Figure | None]:
    """Constrói figuras da aba Backtest com guardas para `bt.carteira=None` e ativos ausentes."""
    figs: dict[str, go.Figure | None] = {
        "ativo": None,
        "carteira": None,
        "unificado": None,
    }
    if analista is None or bt is None or not bt.resultados:
        return figs

    if bt.carteira is not None and not bt.carteira["estrategia"].empty:
        figs["carteira"] = preparar_figura_plotly(graficos.grafico_carteira(bt), altura=430)

    ticker_eff = ticker_alvo if (ticker_alvo and ticker_alvo in bt.resultados) else next(iter(bt.resultados))
    res_t = bt.resultados.get(ticker_eff)
    if res_t is not None and not res_t["estrategia"].empty and not res_t["precos"].empty:
        figs["ativo"] = preparar_figura_plotly(graficos.grafico_backtest(bt, ticker_eff), altura=600)

    if bts_comparativo:
        alvo_norm = str(alvo_unificado).strip().upper()
        eh_carteira = alvo_norm in ("CARTEIRA", "CARTEIRA (PESO IGUAL)")
        bts_dict = dict(bts_comparativo)
        pode_plotar = (
            all(b.carteira is not None for b in bts_dict.values())
            if eh_carteira
            else all(alvo_norm in b.resultados for b in bts_dict.values())
        )
        if pode_plotar:
            figs["unificado"] = preparar_figura_plotly(
                graficos.grafico_unificado(analista, alvo=alvo_unificado, bts=bts_dict),
                altura=470,
            )

    return figs


def grafico_walkforward_curva(
    *,
    resultado: ResultadoWalkForward | None = None,
    carteira_oos: Mapping[str, Any] | None = None,
    rotulo_moeda: str = "moeda base",
) -> go.Figure | None:
    """Plota curva de patrimônio OOS (base 100) vs Buy & Hold OOS com guarda para séries vazias."""
    if carteira_oos is not None:
        curva_est = carteira_oos.get("curva_patrimonio")
        curva_bh = carteira_oos.get("curva_bh")
        titulo_alvo = "CARTEIRA (peso igual)"
    elif resultado is not None:
        curva_est = resultado.curva_patrimonio_oos
        curva_bh = resultado.curva_bh_oos
        titulo_alvo = resultado.ticker
    else:
        return None

    if not isinstance(curva_est, pd.Series) or curva_est.dropna().empty:
        return None

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curva_est.index,
            y=curva_est * 100.0,
            name="Estratégia OOS",
            line=dict(color="#1B4F72", width=2.4),
        )
    )
    if isinstance(curva_bh, pd.Series) and not curva_bh.dropna().empty:
        fig.add_trace(
            go.Scatter(
                x=curva_bh.index,
                y=curva_bh * 100.0,
                name="Buy & Hold OOS",
                line=dict(color="#D35400", dash="dot", width=2.0),
            )
        )
    fig.add_hline(y=100.0, line_dash="dash", line_color="gray", opacity=0.45)
    fig.update_layout(
        title=f"Curva Patrimonial Out-of-Sample — {titulo_alvo} (base 100, {rotulo_moeda})",
        xaxis_title="Data",
        yaxis_title=f"Patrimônio (base 100, {rotulo_moeda})",
        hovermode="x unified",
    )
    return preparar_figura_plotly(fig, altura=440)


def grafico_walkforward_folds(resultado: ResultadoWalkForward | None) -> go.Figure | None:
    """Plota comparação Sharpe IS vs Sharpe OOS por fold para um `ResultadoWalkForward`."""
    if resultado is None or resultado.folds.empty:
        return None
    df_f = resultado.folds
    if not {"fold", "sharpe_is", "sharpe_oos"}.issubset(df_f.columns):
        return None

    rotulos = [f"Fold {int(f)}" for f in df_f["fold"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=rotulos,
            y=df_f["sharpe_is"],
            name="Sharpe IS (Treino)",
            marker_color="#7FB3D5",
        )
    )
    fig.add_trace(
        go.Bar(
            x=rotulos,
            y=df_f["sharpe_oos"],
            name="Sharpe OOS (Teste)",
            marker_color="#1B4F72",
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        barmode="group",
        title=f"Sharpe In-Sample vs Out-of-Sample por Fold — {resultado.ticker}",
        xaxis_title="Fold",
        yaxis_title="Índice de Sharpe",
        hovermode="x unified",
    )
    return preparar_figura_plotly(fig, altura=380)


def grafico_bootstrap_ic(
    df_sig: pd.DataFrame | None,
    *,
    titulo: str = "Intervalo de Confiança 95% do Sharpe (Moving Block Bootstrap)",
) -> go.Figure | None:
    """Plota Sharpe observado com barra de erro [IC_Inf, IC_Sup] a partir de `avaliar_significancia()`."""
    if df_sig is None or df_sig.empty:
        return None
    colunas_req = {"Sharpe_Obs", "IC_Inf", "IC_Sup"}
    if not colunas_req.issubset(df_sig.columns):
        return None

    valido = df_sig.loc[
        np.isfinite(df_sig["Sharpe_Obs"].to_numpy(dtype=float))
        & np.isfinite(df_sig["IC_Inf"].to_numpy(dtype=float))
        & np.isfinite(df_sig["IC_Sup"].to_numpy(dtype=float))
    ]
    if valido.empty:
        return None

    sharpe_obs = valido["Sharpe_Obs"].to_numpy(dtype=float)
    ic_inf = valido["IC_Inf"].to_numpy(dtype=float)
    ic_sup = valido["IC_Sup"].to_numpy(dtype=float)
    err_plus = np.maximum(0.0, ic_sup - sharpe_obs)
    err_minus = np.maximum(0.0, sharpe_obs - ic_inf)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sharpe_obs,
            y=[str(idx) for idx in valido.index],
            mode="markers",
            name="Sharpe Observado",
            marker=dict(size=10, color="#1B4F72"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=err_plus,
                arrayminus=err_minus,
                color="#2E86C1",
                thickness=2,
            ),
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="#C0392B", opacity=0.65)
    fig.update_layout(
        title=titulo,
        xaxis_title="Sharpe (IC 95%)",
        yaxis_title="Ativo / Carteira",
        hovermode="y unified",
    )
    altura = max(320, 48 * len(valido) + 140)
    return preparar_figura_plotly(fig, altura=altura)


def compor_rf_para_indice(rf: pd.Series | float, indice: pd.Index) -> pd.Series | float:
    """Compõe juros de uma série RF diária/unificada sobre `indice` (preserva feriados não comuns)."""
    if not isinstance(rf, pd.Series) or len(indice) == 0:
        return rf
    if rf.empty:
        return pd.Series(0.0, index=indice, dtype=float)
    rf_limpa = rf.sort_index()
    if rf_limpa.index.has_duplicates:
        rf_limpa = rf_limpa.loc[~rf_limpa.index.duplicated(keep="last")]
    uniao = rf_limpa.index.union(indice).sort_values()
    rf_cheia = rf_limpa.reindex(uniao).fillna(0.0)
    fator_acum = (1.0 + rf_cheia).cumprod()
    fator_idx = fator_acum.reindex(indice)
    rf_comp = fator_idx.pct_change()
    rf_comp.iloc[0] = float(rf_cheia.loc[indice[0]])
    return rf_comp.fillna(0.0)


def _sanitizar_selectbox_state(chave: str, opcoes: list[Any]) -> None:
    """Remove valor órfão de `st.session_state[chave]` se não pertencer mais às opções válidas."""
    if st is None:
        return
    if chave in st.session_state and st.session_state[chave] not in opcoes:
        st.session_state.pop(chave, None)


def _defaults_walkforward(intervalo: str, estrategia: str) -> dict[str, Any]:
    """Retorna defaults coerentes de janelas e grade de Walk-Forward para `(intervalo, estrategia)`."""
    int_norm = str(intervalo).strip().lower()
    est_norm = str(estrategia).strip().lower()
    if int_norm == "1d":
        treino, teste = 120, 21
        sma_c, sma_l = "5, 10, 15", "20, 30, 40"
    elif int_norm == "1mo":
        treino, teste = 36, 6
        sma_c, sma_l = "2, 3, 5", "6, 10, 12"
    else:
        treino, teste = 60, 13
        sma_c, sma_l = "5, 10, 15", "20, 30, 40"

    rsi_e = "40, 45" if est_norm == "sma_rsi" else "25, 30, 35"
    rsi_s = "65, 70" if est_norm == "sma_rsi" else "55, 65, 75"
    return {
        "janela_treino": treino,
        "janela_teste": teste,
        "sma_curta": sma_c,
        "sma_longa": sma_l,
        "rsi_entrada": rsi_e,
        "rsi_saida": rsi_s,
    }


def _limpar_estado_dependente_analise() -> None:
    """Limpa caches de seleção e resultados das abas quando os dados carregados mudam."""
    if st is None:
        return
    chaves_limpar = (
        "bt_ativo_chave",
        "wf_ativo_chave",
        "corr_a1",
        "corr_a2",
        "sc_ticker_detalhe",
        "bt_ticker_plot",
        "bt_alvo_unif",
        "wf_alvo_curva",
        "wf_ativo_fold",
        "bs_avulso_ativo",
    )
    for chave in chaves_limpar:
        st.session_state.pop(chave, None)


def calcular_bootstrap_manual(
    retornos: pd.Series | None,
    *,
    rf: pd.Series | float = 0.0,
    fator: int = 52,
    n_amostras: int = 1000,
    tamanho_bloco: int | None = None,
    seed: int | None = 42,
) -> dict[str, float | int]:
    """Executa `bootstrap_sharpe` com guarda segura para séries `None` ou vazias."""
    if retornos is None or retornos.dropna().empty:
        return {
            "sharpe_obs": np.nan,
            "ic_inf": np.nan,
            "ic_sup": np.nan,
            "p_valor": np.nan,
            "tamanho_bloco": 1,
        }
    return bootstrap_sharpe(
        retornos,
        rf=rf,
        fator=fator,
        n_amostras=n_amostras,
        tamanho_bloco=tamanho_bloco,
        seed=seed,
    )


# ----------------------------------------------------------------------
# Execução com cache Streamlit (chaves determinísticas)
# ----------------------------------------------------------------------
@_cache_data(ttl=CACHE_TTL_SEGUNDOS, max_entries=CACHE_MAX_ENTRADAS, show_spinner=False)
def executar_analise_cached(
    tickers: tuple[str, ...],
    periodo: str,
    intervalo: str,
    rsi_janela: int,
    moeda_base: str,
    taxas_manuais_itens: tuple[tuple[str, float], ...],
    usar_cache: bool,
    forcar_atualizacao: bool,
    cache_ttl_horas: float,
    refresh_nonce: int,
) -> tuple[AnalistaQuantitativo, pd.DataFrame]:
    """Extrai dados e processa o screener via API pública com cache por parâmetros."""
    _ = refresh_nonce
    cfg = montar_config_analise(
        tickers=list(tickers),
        periodo=periodo,
        intervalo=intervalo,
        rsi_janela=rsi_janela,
        moeda_base=moeda_base,
        taxas_livres_manuais=dict(taxas_manuais_itens),
        usar_cache=usar_cache,
        forcar_atualizacao=forcar_atualizacao,
        cache_ttl_horas=cache_ttl_horas,
    )
    analista = AnalistaQuantitativo.de_config(cfg)
    analista.extrair_dados()
    screener = analista.processar_screener()
    return analista, screener


@_cache_data(ttl=CACHE_TTL_SEGUNDOS, max_entries=CACHE_MAX_ENTRADAS, show_spinner=False)
def executar_backtest_cached(
    chave_analise: str,
    cfg_bt_itens: tuple[tuple[str, Any], ...],
    rodar_comparativo: bool,
    n_amostras_bs: int,
    tamanho_bloco_bs: int | None,
    seed_bs: int | None,
    _analista: AnalistaQuantitativo,
) -> dict[str, Any]:
    """Executa backtest, comparativo opcional e bootstrap de significância com cache."""
    _ = chave_analise
    cfg_bt = ConfigBacktest(**dict(cfg_bt_itens))
    bt = Backtester.de_config(_analista, cfg_bt)
    resumo = bt.executar()
    significancia = bt.avaliar_significancia(
        n_amostras=n_amostras_bs,
        tamanho_bloco=tamanho_bloco_bs,
        seed=seed_bs,
    )

    df_comp: pd.DataFrame | None = None
    bts_comp: dict[str, Backtester] | None = None
    if rodar_comparativo:
        df_comp, bts_comp = Backtester.comparar_estrategias(
            _analista,
            custo=cfg_bt.custo,
            sma_curta=cfg_bt.sma_curta,
            sma_longa=cfg_bt.sma_longa,
            caixa_rende_rf=cfg_bt.caixa_rende_rf,
            execucao=cfg_bt.execucao,
            stop_loss=cfg_bt.stop_loss,
            trailing_stop=cfg_bt.trailing_stop,
            atr_mult=cfg_bt.atr_mult,
            atr_janela=cfg_bt.atr_janela,
            slippage_base=cfg_bt.slippage_base,
            impacto_volume=cfg_bt.impacto_volume,
            capital_inicial=cfg_bt.capital_inicial,
            aliquota_ir=cfg_bt.aliquota_ir,
            isencao_mensal_ir=cfg_bt.isencao_mensal_ir,
            penalidade_sem_volume=cfg_bt.penalidade_sem_volume,
        )

    return {
        "bt": bt,
        "resumo": resumo,
        "significancia": significancia,
        "comparativo": df_comp,
        "bts_comparativo": bts_comp,
    }


@_cache_data(ttl=CACHE_TTL_SEGUNDOS, max_entries=CACHE_MAX_ENTRADAS, show_spinner=False)
def executar_walkforward_cached(
    chave_analise: str,
    cfg_bt_itens: tuple[tuple[str, Any], ...],
    cfg_wf_itens: tuple[tuple[str, Any], ...],
    grade_itens: tuple[tuple[str, tuple[Any, ...]], ...],
    _analista: AnalistaQuantitativo,
) -> dict[str, Any]:
    """Executa validação walk-forward e significância OOS via API pública com cache."""
    _ = chave_analise
    cfg_bt = ConfigBacktest(**dict(cfg_bt_itens))
    wf_kwargs = dict(cfg_wf_itens)
    wf_kwargs["grade_parametros"] = {k: list(v) for k, v in grade_itens} if grade_itens else None
    cfg_wf = ConfigWalkForward(**wf_kwargs)

    wf = ValidadorWalkForward.de_config(_analista, cfg_bt, cfg_wf)
    resumo = wf.executar()
    significancia = wf.avaliar_significancia(
        n_amostras=cfg_wf.n_amostras_bootstrap,
        tamanho_bloco=cfg_wf.tamanho_bloco_bootstrap,
        seed=cfg_wf.seed_bootstrap,
    )
    return {
        "wf": wf,
        "resumo": resumo,
        "significancia": significancia,
    }


def _serializar_cfg_bt(cfg_bt: ConfigBacktest) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(asdict(cfg_bt).items()))


def _serializar_cfg_wf(
    cfg_wf: ConfigWalkForward,
) -> tuple[tuple[tuple[str, Any], ...], tuple[tuple[str, tuple[Any, ...]], ...]]:
    bruto = asdict(cfg_wf)
    grade = bruto.pop("grade_parametros", None)
    cfg_itens = tuple(sorted(bruto.items()))
    if isinstance(grade, dict):
        grade_itens = tuple((k, tuple(grade[k])) for k in sorted(grade))
    else:
        grade_itens = ()
    return cfg_itens, grade_itens


# ----------------------------------------------------------------------
# Renderização das abas Streamlit
# ----------------------------------------------------------------------
def _render_aba_screener(analista: AnalistaQuantitativo) -> None:
    """Renderiza a aba 1: Screener Quantitativo e Correlação."""
    st.subheader("Screener Multi-Mercado & Análise de Correlação")

    kpis = resumo_kpis_screener(analista)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ativos válidos", str(kpis["n_ativos"]))
    c2.metric("Moeda efetiva", str(kpis["moeda_efetiva"]), help=kpis["moeda_efetiva_help"])
    c3.metric(
        f"Melhor Sharpe ({kpis['melhor_sharpe_ticker']})",
        formatar_numero(kpis["melhor_sharpe"]),
    )
    c4.metric(
        f"Maior CAGR ({kpis['maior_cagr_ticker']})",
        formatar_numero(kpis["maior_cagr"], sufixo="%"),
    )
    st.caption(f"Janela efetiva dos preços: {kpis['data_inicio']} até {kpis['data_fim']}.")

    if analista.rf_sem_taxa:
        st.warning(
            f"Moedas sem fonte automática de taxa livre de risco (RF = 0%): {', '.join(analista.rf_sem_taxa)}. "
            "Configure `Taxas livres manuais` na barra lateral se desejar sobrescrever."
        )
    if analista.rf_fallback:
        st.info(
            f"Moedas usando fallback estático de taxa livre de risco: {', '.join(analista.rf_fallback)}."
        )

    if analista.screener.empty:
        st.info("Nenhum dado processado no screener.")
        return

    st.dataframe(analista.screener, use_container_width=True)
    st.download_button(
        label="Baixar Screener (CSV)",
        data=analista.screener.to_csv().encode("utf-8"),
        file_name="screener_quantitativo.csv",
        mime="text/csv",
    )

    ativos_disp = list(analista.screener.index)
    par_selecionado: tuple[str, str] | None = None
    if len(ativos_disp) >= 2:
        st.markdown("#### Correlação entre Ativos")
        col_p1, col_p2 = st.columns(2)
        _sanitizar_selectbox_state("corr_a1", ativos_disp)
        ativo_1 = col_p1.selectbox("Ativo 1 (correlação móvel)", ativos_disp, index=0, key="corr_a1")
        opcoes_a2 = [t for t in ativos_disp if t != ativo_1]
        _sanitizar_selectbox_state("corr_a2", opcoes_a2)
        ativo_2 = col_p2.selectbox("Ativo 2 (correlação móvel)", opcoes_a2, index=0, key="corr_a2")
        par_selecionado = (ativo_1, ativo_2)

    _sanitizar_selectbox_state("sc_ticker_detalhe", ativos_disp)
    ticker_detalhe = st.selectbox(
        "Ativo para análise técnica (Preço, SMAs e RSI)",
        ativos_disp,
        index=0,
        key="sc_ticker_detalhe",
    )
    figs = obter_figuras_screener(
        analista,
        ticker_detalhe=ticker_detalhe,
        par_correlacao=par_selecionado,
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        if figs["risco_retorno"] is not None:
            st.plotly_chart(figs["risco_retorno"], use_container_width=True)
        else:
            st.info("Gráfico de Risco x Retorno indisponível para a amostra atual.")
    with col_g2:
        if figs["drawdown"] is not None:
            st.plotly_chart(figs["drawdown"], use_container_width=True)
        else:
            st.info("Gráfico de Drawdown indisponível para a amostra atual.")

    if len(ativos_disp) >= 2:
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            if figs["correlacao"] is not None:
                st.plotly_chart(figs["correlacao"], use_container_width=True)
            else:
                st.info("Heatmap de correlação indisponível.")
        with col_c2:
            if figs["correlacao_movel"] is not None:
                st.plotly_chart(figs["correlacao_movel"], use_container_width=True)
            else:
                st.info("Correlação móvel indisponível: sobreposição insuficiente para a janela padrão.")
    else:
        st.info("Informe pelo menos 2 ativos válidos para visualizar matriz e correlação móvel.")

    if figs["ativo"] is not None:
        st.plotly_chart(figs["ativo"], use_container_width=True)
    else:
        st.info("Série de preços indisponível para o ativo selecionado.")


def _render_controles_backtest(analista: AnalistaQuantitativo) -> tuple[ConfigBacktest | None, bool, int, int, int]:
    """Renderiza controles da aba Backtest e retorna `(ConfigBacktest, rodar_comparativo, bs_n, bs_bloco, bs_seed)`."""
    col1, col2, col3 = st.columns(3)
    with col1:
        estrategia = st.selectbox(
            "Estratégia",
            options=list(Backtester.ESTRATEGIAS_VALIDAS),
            index=2,
            format_func=lambda e: ESTRATEGIAS_LABELS.get(e, e),
            key="bt_estrategia",
        )
        execucao = st.selectbox("Execução das ordens", options=list(EXECUCOES_VALIDAS), index=0, key="bt_execucao")
        caixa_rende_rf = st.checkbox("Caixa rende taxa livre de risco (RF)", value=True, key="bt_caixa_rf")

    with col2:
        capital_inicial = st.number_input(
            "Capital inicial",
            min_value=1_000.0,
            value=100_000.0,
            step=10_000.0,
            key="bt_capital",
        )
        custo_pct = st.number_input(
            "Corretagem / custo por lado (%)",
            min_value=0.0,
            max_value=5.0,
            value=0.10,
            step=0.05,
            format="%.3f",
            key="bt_custo_pct",
        )
        slippage_pct = st.number_input(
            "Slippage base (%)",
            min_value=0.0,
            max_value=5.0,
            value=0.05,
            step=0.05,
            format="%.3f",
            key="bt_slip_pct",
        )

    with col3:
        impacto_volume = st.number_input(
            "Impacto de liquidez (fator volume)",
            min_value=0.0,
            max_value=2.0,
            value=0.0,
            step=0.01,
            format="%.3f",
            key="bt_impacto_vol",
        )
        aliquota_ir_pct = st.number_input(
            "Alíquota de IR mensal (%)",
            min_value=0.0,
            max_value=50.0,
            value=0.0,
            step=1.0,
            format="%.1f",
            key="bt_ir_pct",
        )
        isencao_mensal_ir = st.number_input(
            "Isenção mensal IR em BRL (ativos .SA)",
            min_value=0.0,
            value=0.0,
            step=5_000.0,
            help="Aplicada apenas a ativos brasileiros (.SA) quando IR > 0% (ex.: R$ 20.000).",
            key="bt_isencao_ir",
        )

    with st.expander("Parâmetros da estratégia, stops de risco e liquidez", expanded=False):
        p1, p2, p3 = st.columns(3)
        with p1:
            if st.session_state.get("_bt_ultimo_intervalo") != analista.intervalo:
                st.session_state.pop("bt_sma_c", None)
                st.session_state.pop("bt_sma_l", None)
                st.session_state["_bt_ultimo_intervalo"] = analista.intervalo
            if st.session_state.get("_bt_ultima_estrategia") != estrategia:
                st.session_state.pop("bt_rsi_e", None)
                st.session_state.pop("bt_rsi_s", None)
                st.session_state["_bt_ultima_estrategia"] = estrategia

            personalizar_ind = st.checkbox("Personalizar SMAs / limiares RSI", value=False, key="bt_custom_ind")
            if personalizar_ind:
                sma_curta: int | None = int(
                    st.number_input("SMA curta", min_value=1, value=int(analista.sma_curta), step=1, key="bt_sma_c")
                )
                sma_longa: int | None = int(
                    st.number_input("SMA longa", min_value=2, value=int(analista.sma_longa), step=1, key="bt_sma_l")
                )
                rsi_ent_padrao = 45.0 if estrategia == "sma_rsi" else 30.0
                rsi_sai_padrao = 65.0 if estrategia == "sma_rsi" else 55.0
                rsi_entrada: float | None = float(
                    st.number_input(
                        "RSI entrada", min_value=1.0, max_value=98.0, value=rsi_ent_padrao, step=1.0, key="bt_rsi_e"
                    )
                )
                rsi_saida: float | None = float(
                    st.number_input(
                        "RSI saída", min_value=2.0, max_value=99.0, value=rsi_sai_padrao, step=1.0, key="bt_rsi_s"
                    )
                )
            else:
                sma_curta = sma_longa = None
                rsi_entrada = rsi_saida = None

        with p2:
            stop_loss_pct = st.number_input(
                "Stop Loss fixo (%) [0 = desativado]",
                min_value=0.0,
                max_value=95.0,
                value=0.0,
                step=1.0,
                key="bt_sl_pct",
            )
            trailing_stop_pct = st.number_input(
                "Trailing Stop (%) [0 = desativado]",
                min_value=0.0,
                max_value=95.0,
                value=0.0,
                step=1.0,
                key="bt_ts_pct",
            )
            atr_mult = st.number_input(
                "Stop ATR (múltiplo) [0 = desativado]",
                min_value=0.0,
                max_value=15.0,
                value=0.0,
                step=0.5,
                key="bt_atr_mult",
            )

        with p3:
            atr_janela = int(
                st.number_input("Janela ATR", min_value=2, max_value=100, value=14, step=1, key="bt_atr_jan")
            )
            penalidade_sem_vol_pct = st.number_input(
                "Penalidade sem volume (%)",
                min_value=0.0,
                max_value=20.0,
                value=1.0,
                step=0.25,
                key="bt_penal_vol",
            )
            bs_n = int(
                st.number_input("Amostras Bootstrap", min_value=100, max_value=5000, value=500, step=100, key="bt_bs_n")
            )
            bs_bloco = int(
                st.number_input(
                    "Bloco Bootstrap (0 = auto)",
                    min_value=0,
                    max_value=252,
                    value=0,
                    step=1,
                    key="bt_bs_b",
                )
            )
            bs_seed = int(st.number_input("Seed Bootstrap", min_value=0, value=42, step=1, key="bt_bs_seed"))

    rodar_comparativo = st.checkbox(
        "Comparar todas as estratégias (SMA vs RSI vs SMA+RSI) no gráfico unificado",
        value=True,
        key="bt_comparar_todas",
    )

    try:
        cfg_bt = montar_config_backtest(
            estrategia=estrategia,
            custo_pct=custo_pct,
            sma_curta=sma_curta,
            sma_longa=sma_longa,
            rsi_entrada=rsi_entrada,
            rsi_saida=rsi_saida,
            caixa_rende_rf=caixa_rende_rf,
            execucao=execucao,
            stop_loss_pct=stop_loss_pct if stop_loss_pct > 0 else None,
            trailing_stop_pct=trailing_stop_pct if trailing_stop_pct > 0 else None,
            atr_mult=atr_mult if atr_mult > 0 else None,
            atr_janela=atr_janela,
            slippage_base_pct=slippage_pct,
            impacto_volume=impacto_volume,
            capital_inicial=capital_inicial,
            aliquota_ir_pct=aliquota_ir_pct,
            isencao_mensal_ir=isencao_mensal_ir,
            penalidade_sem_volume_pct=penalidade_sem_vol_pct,
        )
    except ValueError as exc:
        st.error(f"Parâmetros de backtest inválidos: {exc}")
        return None, rodar_comparativo, bs_n, bs_bloco, bs_seed

    return cfg_bt, rodar_comparativo, bs_n, bs_bloco, bs_seed


def _render_aba_backtest(analista: AnalistaQuantitativo, chave_analise: str) -> ConfigBacktest | None:
    """Renderiza a aba 2: Backtest (Custos, IR e Gestão de Risco)."""
    st.subheader("Backtest com Custos, Slippage, IR e Gestão de Risco")
    cfg_bt, rodar_comparativo, bs_n, bs_bloco, bs_seed = _render_controles_backtest(analista)
    if cfg_bt is None:
        return None

    chave_bt_atual = (
        chave_analise,
        _serializar_cfg_bt(cfg_bt),
        rodar_comparativo,
        bs_n,
        None if bs_bloco == 0 else bs_bloco,
        bs_seed,
    )
    executar_clique = st.button("Executar Backtest", type="primary", key="btn_executar_bt")
    if executar_clique:
        st.session_state["bt_ativo_chave"] = chave_bt_atual

    estado_bt = st.session_state.get("bt_ativo_chave")
    if estado_bt is None or estado_bt[0] != chave_analise:
        st.info("Configure estratégia, custos, stops e IR acima e clique em **Executar Backtest**.")
        return cfg_bt

    if estado_bt != chave_bt_atual:
        st.info(
            "Os parâmetros de backtest acima foram alterados desde a última execução. "
            "Clique em **Executar Backtest** para recalcular."
        )

    try:
        with st.spinner("Executando simulação de backtest..."):
            pacote = executar_backtest_cached(
                estado_bt[0],
                estado_bt[1],
                estado_bt[2],
                estado_bt[3],
                estado_bt[4],
                estado_bt[5],
                _analista=analista,
            )
    except ValueError as exc:
        st.error(f"Não foi possível executar o backtest: {exc}")
        return cfg_bt

    bt: Backtester = pacote["bt"]
    resumo: pd.DataFrame = pacote["resumo"]
    df_sig: pd.DataFrame = pacote["significancia"]
    df_comp: pd.DataFrame | None = pacote["comparativo"]
    bts_comp: dict[str, Backtester] | None = pacote["bts_comparativo"]

    st.caption(f"Estratégia ativa: {bt.descricao()}")
    kpis = resumo_kpis_backtest(bt)
    delta_cagr: str | None = None
    if np.isfinite(kpis["cagr_est"]) and np.isfinite(kpis["cagr_bh"]):
        diff_cagr = float(kpis["cagr_est"] - kpis["cagr_bh"])
        if abs(diff_cagr) < 0.005:
            diff_cagr = 0.0
        delta_cagr = f"{diff_cagr:+.2f} p.p. vs B&H"

    ir_help = f"Imposto pago expresso na moeda efetiva ({bt.a.rotulo_moeda()})."
    if bt.carteira is not None and "ir_pago_brl" in bt.carteira:
        ir_help += f" Total consolidado apurado em BRL: R$ {formatar_numero(bt.carteira['ir_pago_brl'])}."

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        f"CAGR ({kpis['rotulo']})",
        formatar_numero(kpis["cagr_est"], sufixo="%"),
        delta=delta_cagr,
    )
    m2.metric("Sharpe Estratégia", formatar_numero(kpis["sharpe_est"]))
    m3.metric("Sharpe Buy & Hold", formatar_numero(kpis["sharpe_bh"]))
    m4.metric("Max Drawdown", formatar_numero(kpis["max_dd_est"], sufixo="%"))
    m5.metric("IR Pago", formatar_numero(kpis["ir_pago"]), help=ir_help)

    pendentes = {t: r["pendente"] for t, r in bt.resultados.items() if r.get("pendente")}
    if pendentes:
        texto_pend = ", ".join(f"{t}: {acao}" for t, acao in pendentes.items())
        st.info(f"Sinais pendentes para a próxima abertura: {texto_pend}")

    avisos = bt.avisos()
    if avisos:
        with st.expander(f"Avisos metodológicos e limitações ({len(avisos)})", expanded=False):
            for aviso in avisos:
                st.warning(aviso)

    st.dataframe(resumo, use_container_width=True)
    st.download_button(
        label="Baixar Resumo do Backtest (CSV)",
        data=resumo.to_csv().encode("utf-8"),
        file_name="resumo_backtest.csv",
        mime="text/csv",
    )

    tickers_bt = list(bt.resultados.keys())
    col_sel1, col_sel2 = st.columns(2)
    _sanitizar_selectbox_state("bt_ticker_plot", tickers_bt)
    ticker_sel = col_sel1.selectbox("Ativo para gráfico de sinais e patrimônio", tickers_bt, key="bt_ticker_plot")
    opcoes_unif = (["CARTEIRA"] if bt.carteira is not None else []) + tickers_bt
    _sanitizar_selectbox_state("bt_alvo_unif", opcoes_unif)
    alvo_unif = col_sel2.selectbox("Alvo do comparativo unificado", opcoes_unif, key="bt_alvo_unif")

    figs = obter_figuras_backtest(
        analista,
        bt,
        ticker_alvo=ticker_sel,
        bts_comparativo=bts_comp,
        alvo_unificado=alvo_unif,
    )

    if figs["carteira"] is not None:
        st.plotly_chart(figs["carteira"], use_container_width=True)
    else:
        st.info("Curva da carteira 1/N requer pelo menos 2 ativos válidos no backtest.")

    if figs["ativo"] is not None:
        st.plotly_chart(figs["ativo"], use_container_width=True)

    if df_comp is not None and not df_comp.empty:
        st.markdown("#### Comparativo de Estratégias (SMA vs RSI vs SMA+RSI)")
        if figs["unificado"] is not None:
            st.plotly_chart(figs["unificado"], use_container_width=True)
        with st.expander("Tabela comparativa completa", expanded=False):
            st.dataframe(df_comp, use_container_width=True)

    with st.expander("Significância Estatística do Backtest (Moving Block Bootstrap)", expanded=False):
        st.dataframe(df_sig.round(4), use_container_width=True)
        fig_bs = grafico_bootstrap_ic(df_sig, titulo="Sharpe do Backtest — IC 95% (Block Bootstrap)")
        if fig_bs is not None:
            st.plotly_chart(fig_bs, use_container_width=True)
        else:
            st.info("Intervalos de confiança indisponíveis para os retornos atuais (amostra curta ou variância nula).")

    return cfg_bt


def _render_aba_walkforward(
    analista: AnalistaQuantitativo,
    chave_analise: str,
    cfg_bt_base: ConfigBacktest | None,
) -> None:
    """Renderiza a aba 3: Validação Walk-Forward Out-of-Sample & Moving Block Bootstrap."""
    st.subheader("Validação Walk-Forward Out-of-Sample & Block Bootstrap")

    cfg_bt = cfg_bt_base if cfg_bt_base is not None else ConfigBacktest()
    st.caption(
        f"Base do backtest herdada da aba Backtest: estratégia `{cfg_bt.estrategia}`, "
        f"custo `{cfg_bt.custo * 100:.2f}%`, slippage `{cfg_bt.slippage_base * 100:.2f}%`, "
        f"IR `{cfg_bt.aliquota_ir * 100:.1f}%`, execução `{cfg_bt.execucao}`."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        modo = st.selectbox("Modo Walk-Forward", options=list(MODOS_WF_VALIDOS), index=0, key="wf_modo")
        criterio = st.selectbox(
            "Critério de seleção IS",
            options=list(CRITERIOS_WF_VALIDOS),
            index=0,
            format_func=lambda c: CRITERIOS_WF_LABELS.get(c, c),
            key="wf_criterio",
        )
        min_trades = int(
            st.number_input("Mínimo de trades no treino", min_value=0, max_value=50, value=1, step=1, key="wf_min_tr")
        )

    wf_defs = _defaults_walkforward(analista.intervalo, cfg_bt.estrategia)
    if st.session_state.get("_wf_ultimo_intervalo") != analista.intervalo:
        for k_int in ("wf_janela_treino", "wf_janela_teste", "wf_passo", "wf_grid_smac", "wf_grid_smal"):
            st.session_state.pop(k_int, None)
        st.session_state["_wf_ultimo_intervalo"] = analista.intervalo
    if st.session_state.get("_wf_ultima_estrategia") != cfg_bt.estrategia:
        for k_est in ("wf_grid_rsie", "wf_grid_rsis"):
            st.session_state.pop(k_est, None)
        st.session_state["_wf_ultima_estrategia"] = cfg_bt.estrategia

    with col2:
        janela_treino = int(
            st.number_input(
                "Janela de treino (barras)",
                min_value=25,
                max_value=2000,
                value=int(wf_defs["janela_treino"]),
                step=5,
                key="wf_janela_treino",
            )
        )
        janela_teste = int(
            st.number_input(
                "Janela de teste OOS (barras)",
                min_value=2,
                max_value=500,
                value=int(wf_defs["janela_teste"]),
                step=1,
                key="wf_janela_teste",
            )
        )
        passo = int(
            st.number_input(
                "Passo entre folds (0 = igual à janela de teste)",
                min_value=0,
                max_value=500,
                value=0,
                step=1,
                key="wf_passo",
            )
        )

    with col3:
        n_amostras_bs = int(
            st.number_input(
                "Amostras Block Bootstrap",
                min_value=100,
                max_value=5000,
                value=1000,
                step=100,
                key="wf_bs",
            )
        )
        bloco_bs = int(
            st.number_input("Tamanho do bloco (0 = auto)", min_value=0, max_value=252, value=0, step=1, key="wf_bloco")
        )
        seed_bs = int(st.number_input("Seed Bootstrap", min_value=0, value=42, step=1, key="wf_seed"))

    st.markdown("##### Grade de Parâmetros (otimização estritamente in-sample)")
    g1, g2 = st.columns(2)
    sma_c_txt = str(wf_defs["sma_curta"])
    sma_l_txt = str(wf_defs["sma_longa"])
    rsi_e_txt = str(wf_defs["rsi_entrada"])
    rsi_s_txt = str(wf_defs["rsi_saida"])

    if cfg_bt.estrategia in ("sma", "sma_rsi"):
        sma_c_txt = g1.text_input("Grade `sma_curta`", value=sma_c_txt, key="wf_grid_smac")
        sma_l_txt = g2.text_input("Grade `sma_longa`", value=sma_l_txt, key="wf_grid_smal")
    if cfg_bt.estrategia in ("rsi", "sma_rsi"):
        rsi_e_txt = g1.text_input("Grade `rsi_entrada`", value=rsi_e_txt, key="wf_grid_rsie")
        rsi_s_txt = g2.text_input("Grade `rsi_saida`", value=rsi_s_txt, key="wf_grid_rsis")

    cfg_wf: ConfigWalkForward | None = None
    try:
        grade = montar_grade_walkforward(
            cfg_bt.estrategia,
            sma_curta_texto=sma_c_txt,
            sma_longa_texto=sma_l_txt,
            rsi_entrada_texto=rsi_e_txt,
            rsi_saida_texto=rsi_s_txt,
        )
        cfg_wf = montar_config_walkforward(
            modo=modo,
            janela_treino=janela_treino,
            janela_teste=janela_teste,
            passo=None if passo == 0 else passo,
            grade_parametros=grade,
            criterio_selecao=criterio,
            min_trades_treino=min_trades,
            n_amostras_bootstrap=n_amostras_bs,
            tamanho_bloco_bootstrap=None if bloco_bs == 0 else bloco_bs,
            seed_bootstrap=seed_bs,
        )
    except ValueError as exc:
        st.error(f"Parâmetros de Walk-Forward inválidos: {exc}")

    chave_wf_atual: tuple[Any, ...] | None = None
    if cfg_wf is not None:
        cfg_wf_itens, grade_itens = _serializar_cfg_wf(cfg_wf)
        chave_wf_atual = (
            chave_analise,
            _serializar_cfg_bt(cfg_bt),
            cfg_wf_itens,
            grade_itens,
        )

    if chave_wf_atual is not None and st.button(
        "Executar Validação Walk-Forward", type="primary", key="btn_executar_wf"
    ):
        st.session_state["wf_ativo_chave"] = chave_wf_atual

    estado_wf = st.session_state.get("wf_ativo_chave")
    if estado_wf is not None and estado_wf[0] == chave_analise:
        if chave_wf_atual is not None and estado_wf != chave_wf_atual:
            st.info(
                "Os parâmetros do Walk-Forward ou do Backtest foram alterados desde a última execução. "
                "Clique em **Executar Validação Walk-Forward** para recalcular."
            )
        try:
            with st.spinner("Executando validação Walk-Forward out-of-sample..."):
                pacote_wf = executar_walkforward_cached(
                    estado_wf[0],
                    estado_wf[1],
                    estado_wf[2],
                    estado_wf[3],
                    _analista=analista,
                )
        except ValueError as exc:
            st.error(f"Erro na validação Walk-Forward: {exc}")
        else:
            wf: ValidadorWalkForward = pacote_wf["wf"]
            resumo_wf: pd.DataFrame = pacote_wf["resumo"]
            sig_wf: pd.DataFrame = pacote_wf["significancia"]

            kpis = resumo_kpis_walkforward(wf)
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric(f"CAGR OOS ({kpis['rotulo']})", formatar_numero(kpis["cagr_oos"], sufixo="%"))
            k2.metric("CAGR B&H OOS", formatar_numero(kpis["cagr_bh_oos"], sufixo="%"))
            k3.metric("Sharpe OOS", formatar_numero(kpis["sharpe_oos"]))
            k4.metric("Max DD OOS", formatar_numero(kpis["max_dd_oos"], sufixo="%"))
            k5.metric("WFE Sharpe", formatar_numero(kpis["wfe_sharpe"]))
            k6.metric("p-valor Bootstrap", formatar_numero(kpis["p_valor"], casas=3))

            st.dataframe(resumo_wf.round(3), use_container_width=True)
            st.download_button(
                label="Baixar Resumo Walk-Forward OOS (CSV)",
                data=resumo_wf.to_csv().encode("utf-8"),
                file_name="resumo_walkforward_oos.csv",
                mime="text/csv",
            )

            opcoes_curva = (["CARTEIRA (peso igual)"] if wf.carteira_oos is not None else []) + list(
                wf.resultados.keys()
            )
            _sanitizar_selectbox_state("wf_alvo_curva", opcoes_curva)
            alvo_curva = st.selectbox("Curva patrimonial OOS", options=opcoes_curva, key="wf_alvo_curva")
            if alvo_curva == "CARTEIRA (peso igual)" and wf.carteira_oos is not None:
                fig_curva = grafico_walkforward_curva(
                    carteira_oos=wf.carteira_oos,
                    rotulo_moeda=analista.rotulo_moeda(),
                )
            else:
                fig_curva = grafico_walkforward_curva(
                    resultado=wf.resultados.get(alvo_curva),
                    rotulo_moeda=analista.rotulo_moeda(),
                )
            if fig_curva is not None:
                st.plotly_chart(fig_curva, use_container_width=True)

            ativos_wf = list(wf.resultados.keys())
            if ativos_wf:
                _sanitizar_selectbox_state("wf_ativo_fold", ativos_wf)
                ativo_folds = st.selectbox("Inspecionar folds e estabilidade do ativo", ativos_wf, key="wf_ativo_fold")
                res_ativo = wf.resultados[ativo_folds]
                fig_folds = grafico_walkforward_folds(res_ativo)
                if fig_folds is not None:
                    st.plotly_chart(fig_folds, use_container_width=True)

                estab = res_ativo.estabilidade_parametros
                freq_moda = float(estab["frequencia_combinacao_moda"])
                taxa_troca = float(estab["taxa_troca_parametros"])
                freq_moda_str = formatar_numero(freq_moda * 100.0 if np.isfinite(freq_moda) else np.nan, sufixo="%")
                taxa_troca_str = formatar_numero(taxa_troca * 100.0 if np.isfinite(taxa_troca) else np.nan, sufixo="%")
                st.caption(
                    f"Folds válidos: {estab['n_folds_validos']} | "
                    f"Combinações distintas: {estab['n_combinacoes_distintas']} | "
                    f"Moda: {estab['combinacao_mais_frequente']} ({freq_moda_str}) | "
                    f"Rotatividade: {taxa_troca_str}"
                )
                with st.expander(f"Tabela detalhada de folds — {ativo_folds}", expanded=False):
                    st.dataframe(res_ativo.folds, use_container_width=True)

            st.markdown("#### Significância OOS (Moving Block Bootstrap)")
            st.dataframe(sig_wf.round(4), use_container_width=True)
            fig_bs_wf = grafico_bootstrap_ic(sig_wf, titulo="Sharpe Out-of-Sample — IC 95% (Block Bootstrap)")
            if fig_bs_wf is not None:
                st.plotly_chart(fig_bs_wf, use_container_width=True)
    else:
        st.info(
            "Ajuste a janela temporal e a grade de parâmetros acima e clique em "
            "**Executar Validação Walk-Forward**."
        )

    st.divider()
    with st.expander("Bootstrap avulso sobre retornos Buy & Hold de um ativo", expanded=False):
        ativos_ret = list(analista.retornos.columns)
        if not ativos_ret:
            st.info("Sem retornos disponíveis para bootstrap avulso.")
            return
        _sanitizar_selectbox_state("bs_avulso_ativo", ativos_ret)
        ativo_bs = st.selectbox("Ativo para Moving Block Bootstrap", ativos_ret, key="bs_avulso_ativo")
        serie_r = analista.retornos[ativo_bs].dropna()
        serie_rf_bruta = analista.taxas_livres[ativo_bs] if ativo_bs in analista.taxas_livres.columns else 0.0
        serie_rf = compor_rf_para_indice(serie_rf_bruta, serie_r.index)
        res_bs = calcular_bootstrap_manual(
            serie_r,
            rf=serie_rf,
            fator=analista.fator,
            n_amostras=n_amostras_bs,
            tamanho_bloco=None if bloco_bs == 0 else bloco_bs,
            seed=seed_bs,
        )
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Sharpe Observado", formatar_numero(res_bs["sharpe_obs"]))
        b2.metric("IC 95% Inferior", formatar_numero(res_bs["ic_inf"]))
        b3.metric("IC 95% Superior", formatar_numero(res_bs["ic_sup"]))
        b4.metric("p-valor (Sharpe <= 0)", formatar_numero(res_bs["p_valor"], casas=3))


def main() -> None:
    """Ponto de entrada da aplicação Streamlit."""
    if st is None:
        raise RuntimeError("Streamlit não está instalado. Instale com `pip install -r requirements.txt`.")

    configurar_logging(logging.WARNING)
    st.set_page_config(
        page_title="Quant Screener & Backtester",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Quant Screener & Backtester")
    st.caption(
        f"financas v{__version__} · Screener multi-mercado, backtest sem look-ahead, custos/IR e "
        "validação walk-forward out-of-sample. Material educacional; não constitui recomendação."
    )

    with st.expander("Mercados, sufixos e fontes de taxa livre de risco suportados", expanded=False):
        st.dataframe(listar_mercados(), use_container_width=True, hide_index=True)

    with st.sidebar:
        st.header("Dados & Parâmetros")
        preset_escolhido = st.selectbox(
            "Carteira de exemplo",
            options=list(PRESETS_CARTEIRAS.keys()),
            index=0,
            key="preset_carteira",
        )
        if (
            st.session_state.get("_ultimo_preset") != preset_escolhido
            or "tickers_texto" not in st.session_state
        ):
            st.session_state["tickers_texto"] = ", ".join(PRESETS_CARTEIRAS[preset_escolhido])
            st.session_state["_ultimo_preset"] = preset_escolhido

        tickers_texto = st.text_area(
            "Tickers (separados por vírgula ou linha)",
            height=90,
            key="tickers_texto",
        )
        periodo = st.selectbox("Período histórico", options=list(PERIODOS_VALIDOS), index=4, key="ana_periodo")
        intervalo = st.selectbox("Intervalo das barras", options=list(INTERVALOS_VALIDOS), index=1, key="ana_intervalo")
        moeda_base = st.selectbox("Moeda base", options=list(MOEDAS_BASE_OPCOES), index=0, key="ana_moeda")
        rsi_janela = int(st.number_input("Janela do RSI", min_value=2, max_value=100, value=14, step=1, key="ana_rsi"))

        with st.expander("Cache local e taxas manuais", expanded=False):
            taxas_texto = st.text_input(
                "Taxas livres manuais (% a.a.)",
                value="",
                placeholder="Ex.: BRL=11.5, INR=6.5",
                help="Informe em % ao ano (ex.: 11.5 para 11,5% a.a., não 0.115). Separe moedas por vírgula.",
                key="ana_taxas_manuais",
            )
            usar_cache = st.checkbox("Usar cache Parquet local", value=True, key="ana_usar_cache")
            cache_ttl_horas = float(
                st.number_input(
                    "TTL do cache (horas)",
                    min_value=0.0,
                    max_value=720.0,
                    value=24.0,
                    step=1.0,
                    key="ana_cache_ttl",
                )
            )
            forcar_atualizacao = st.checkbox("Forçar atualização das fontes", value=False, key="ana_forcar_att")

        carregar_clicado = st.button("Carregar / Atualizar Dados", type="primary", use_container_width=True)

    if carregar_clicado:
        try:
            tickers_lista = parsear_tickers(tickers_texto)
            taxas_dict = parsear_taxas_manuais(taxas_texto)
            cfg_teste = montar_config_analise(
                tickers=tickers_lista,
                periodo=periodo,
                intervalo=intervalo,
                rsi_janela=rsi_janela,
                moeda_base=moeda_base,
                taxas_livres_manuais=taxas_dict,
                usar_cache=usar_cache,
                forcar_atualizacao=forcar_atualizacao,
                cache_ttl_horas=cache_ttl_horas,
            )
        except ValueError as exc:
            st.error(f"Parâmetros de análise inválidos: {exc}")
        else:
            nonce = int(st.session_state.get("refresh_nonce", 0))
            if forcar_atualizacao:
                nonce += 1
                st.session_state["refresh_nonce"] = nonce
            novos_params = (
                tuple(cfg_teste.tickers),
                cfg_teste.periodo,
                cfg_teste.intervalo,
                cfg_teste.rsi_janela,
                cfg_teste.moeda_base,
                tuple(sorted(cfg_teste.taxas_livres_manuais.items())),
                cfg_teste.usar_cache,
                cfg_teste.forcar_atualizacao,
                cfg_teste.cache_ttl_horas,
                nonce,
            )
            if st.session_state.get("analise_params") != novos_params:
                _limpar_estado_dependente_analise()
            st.session_state["analise_params"] = novos_params

    params_ativos = st.session_state.get("analise_params")
    if params_ativos is None:
        st.info(
            "Selecione os tickers e parâmetros na barra lateral e clique em **Carregar / Atualizar Dados** "
            "para iniciar o Screener, Backtest e Walk-Forward."
        )
        return

    try:
        assinatura_sidebar: tuple[Any, ...] | None = (
            tuple(parsear_tickers(tickers_texto)),
            periodo,
            intervalo,
            int(rsi_janela),
            moeda_base,
            tuple(sorted(parsear_taxas_manuais(taxas_texto).items())),
            bool(usar_cache),
            float(cache_ttl_horas),
        )
    except ValueError:
        assinatura_sidebar = None

    assinatura_ativa = (
        params_ativos[0],
        params_ativos[1],
        params_ativos[2],
        params_ativos[3],
        params_ativos[4],
        params_ativos[5],
        params_ativos[6],
        params_ativos[8],
    )
    if not carregar_clicado and assinatura_sidebar is not None and assinatura_sidebar != assinatura_ativa:
        st.warning(
            "Os parâmetros da barra lateral foram alterados. "
            "Clique em **Carregar / Atualizar Dados** para atualizar a análise."
        )

    try:
        with st.spinner("Baixando preços, câmbio, fundamentos e taxas livres de risco..."):
            analista, _ = executar_analise_cached(*params_ativos)
    except Exception as exc:
        st.error(f"Falha ao carregar dados de mercado: {exc}")
        return

    chave_analise = repr(params_ativos)
    aba_screener, aba_backtest, aba_wf = st.tabs(
        [
            "1. Screener & Correlação",
            "2. Backtest (Custos, IR & Risco)",
            "3. Walk-Forward & Bootstrap",
        ]
    )

    with aba_screener:
        _render_aba_screener(analista)

    with aba_backtest:
        cfg_bt_atual = _render_aba_backtest(analista, chave_analise)

    with aba_wf:
        _render_aba_walkforward(analista, chave_analise, cfg_bt_atual)


if __name__ == "__main__":
    main()
