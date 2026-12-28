"""Motor de validação walk-forward out-of-sample (rolling e anchored) sem look-ahead bias."""

from __future__ import annotations

import itertools
import logging
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester
from financas.config import (
    MODOS_WALKFORWARD_VALIDOS,
    ConfigBacktest,
    ConfigWalkForward,
)
from financas.estatistica import bootstrap_sharpe

logger = logging.getLogger(__name__)

_MAPA_CRITERIO_METRICA: dict[str, str] = {
    "sharpe": "sharpe",
    "retorno_total": "total",
    "calmar": "calmar",
    "sortino": "sortino",
}

_TOL_EMPATE = 1e-12
_MIN_BARRAS_UTEIS_IS = 20
_PISO_WFE_SHARPE = 0.1
_PISO_WFE_RETORNO = 0.01
_NAO_INFORMADO: Any = object()


@dataclass(frozen=True)
class JanelaWalkForward:
    """Definição posicional e temporal de um fold walk-forward (`fim_treino < inicio_teste`)."""

    fold: int
    pos_inicio_treino: int
    pos_fim_treino: int
    pos_inicio_teste: int
    pos_fim_teste: int
    inicio_treino: pd.Timestamp
    fim_treino: pd.Timestamp
    inicio_teste: pd.Timestamp
    fim_teste: pd.Timestamp


@dataclass
class ResultadoWalkForward:
    """Resultado consolidado da validação walk-forward para um ativo."""

    ticker: str
    modo: str
    criterio_selecao: str
    folds: pd.DataFrame
    retornos_oos: pd.Series
    curva_patrimonio_oos: pd.Series
    retornos_bh_oos: pd.Series
    curva_bh_oos: pd.Series
    rf_oos: pd.Series
    metricas_oos: dict[str, float | int]
    metricas_bh_oos: dict[str, float | int]
    wfe: dict[str, float | bool]
    estabilidade_parametros: dict[str, Any]
    significancia_oos: dict[str, float | int]


def gerar_janelas_walkforward(
    indice: pd.DatetimeIndex,
    *,
    modo: str = "rolling",
    janela_treino: int = 60,
    janela_teste: int = 13,
    passo: int | None = None,
) -> list[JanelaWalkForward]:
    """Gera janelas sequenciais rolling ou anchored garantindo `fim_treino < inicio_teste`.

    Parâmetros
    ----------
    indice:
        `DatetimeIndex` estritamente crescente e sem duplicatas do ativo.
    modo:
        `"rolling"` (janela de treino fixa deslizante) ou `"anchored"` (expansiva a partir do início).
    janela_treino:
        Número de barras in-sample da janela inicial de treino (`>= 2`).
    janela_teste:
        Número de barras out-of-sample em cada fold (`>= 1`).
    passo:
        Avanço em barras entre folds consecutivos (default igual a `janela_teste`).
    """
    if not isinstance(indice, pd.DatetimeIndex):
        raise TypeError("`indice` deve ser um pd.DatetimeIndex.")
    if indice.isna().any():
        raise ValueError("`indice` não pode conter valores NaT.")
    if not indice.is_monotonic_increasing or indice.has_duplicates:
        raise ValueError("`indice` deve ser estritamente crescente e sem datas duplicadas.")

    modo_norm = str(modo).strip().lower()
    if modo_norm not in MODOS_WALKFORWARD_VALIDOS:
        raise ValueError(f"`modo` deve ser um de: {MODOS_WALKFORWARD_VALIDOS}")
    if isinstance(janela_treino, bool) or not isinstance(janela_treino, int) or janela_treino < 2:
        raise ValueError("`janela_treino` deve ser um inteiro >= 2.")
    if isinstance(janela_teste, bool) or not isinstance(janela_teste, int) or janela_teste < 1:
        raise ValueError("`janela_teste` deve ser um inteiro >= 1.")
    passo_eff = janela_teste if passo is None else passo
    if isinstance(passo_eff, bool) or not isinstance(passo_eff, int) or passo_eff < 1:
        raise ValueError("`passo` deve ser um inteiro >= 1.")
    if passo_eff > janela_teste:
        raise ValueError(
            f"`passo` ({passo_eff}) não pode ser maior que `janela_teste` ({janela_teste}), "
            "pois criaria lacunas temporais sem cobertura na curva OOS."
        )

    n = len(indice)
    janelas: list[JanelaWalkForward] = []
    fold = 0
    while True:
        desloc = fold * passo_eff
        pos_fim_treino = janela_treino + desloc
        pos_inicio_treino = desloc if modo_norm == "rolling" else 0
        pos_inicio_teste = pos_fim_treino
        pos_fim_teste = pos_inicio_teste + janela_teste
        if pos_fim_teste > n:
            break

        inicio_treino = pd.Timestamp(indice[pos_inicio_treino])
        fim_treino = pd.Timestamp(indice[pos_fim_treino - 1])
        inicio_teste = pd.Timestamp(indice[pos_inicio_teste])
        fim_teste = pd.Timestamp(indice[pos_fim_teste - 1])

        if not (inicio_treino <= fim_treino < inicio_teste <= fim_teste):
            raise ValueError(
                f"Violação de ordem temporal no fold {fold + 1}: "
                f"fim_treino ({fim_treino}) deve ser estritamente menor que inicio_teste ({inicio_teste})."
            )

        janelas.append(
            JanelaWalkForward(
                fold=fold + 1,
                pos_inicio_treino=pos_inicio_treino,
                pos_fim_treino=pos_fim_treino,
                pos_inicio_teste=pos_inicio_teste,
                pos_fim_teste=pos_fim_teste,
                inicio_treino=inicio_treino,
                fim_treino=fim_treino,
                inicio_teste=inicio_teste,
                fim_teste=fim_teste,
            )
        )
        fold += 1

    return janelas


def _grade_padrao_estrategia(estrategia: str) -> dict[str, list[Any]]:
    if estrategia == "sma":
        return {"sma_curta": [5, 10, 15], "sma_longa": [20, 30, 40]}
    if estrategia == "rsi":
        return {"rsi_entrada": [25.0, 30.0, 35.0], "rsi_saida": [55.0, 65.0, 75.0]}
    return {
        "sma_curta": [5, 10],
        "sma_longa": [20, 40],
        "rsi_entrada": [40.0, 45.0],
        "rsi_saida": [65.0, 70.0],
    }


def _chave_canonica_parametros(params: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple((k, params[k]) for k in sorted(params))


def _chave_ordenacao_valor(valor: Any) -> tuple[int, Any]:
    """Chave de ordenação total segura para `None` e tipos heterogêneos na grade."""
    if valor is None:
        return (0, "")
    if isinstance(valor, (int, float, np.number)) and not isinstance(valor, bool):
        return (1, float(valor))
    if isinstance(valor, str):
        return (2, valor)
    return (3, repr(valor))


def _chave_ordenacao_canonica(
    chave: tuple[tuple[str, Any], ...],
) -> tuple[tuple[str, tuple[int, Any]], ...]:
    return tuple((k, _chave_ordenacao_valor(v)) for k, v in chave)


def _warmup_candidato(cfg_cand: ConfigBacktest, analista: AnalistaQuantitativo) -> int:
    """Calcula o aquecimento mínimo (em barras) exigido por um candidato da grade."""
    componentes: list[int] = []
    if cfg_cand.estrategia in ("sma", "sma_rsi"):
        sma_l = cfg_cand.sma_longa if cfg_cand.sma_longa is not None else analista.sma_longa
        componentes.append(int(sma_l))
    if cfg_cand.estrategia in ("rsi", "sma_rsi"):
        componentes.append(int(analista.rsi_janela) + 1)
    if cfg_cand.atr_mult is not None:
        componentes.append(int(cfg_cand.atr_janela))
    return max(componentes) if componentes else 1


def _score_ranking_is(criterio: str, res_is: dict[str, Any]) -> float:
    """Obtém o score de ranqueamento IS, atribuindo `+inf` a calmar/sortino com ganho sem risco negativo."""
    m_is = res_is["m_est"]
    chave_metrica = _MAPA_CRITERIO_METRICA[criterio]
    score = float(m_is[chave_metrica])
    if not math.isnan(score):
        return score

    if criterio == "calmar":
        cagr = float(m_is["cagr"])
        max_dd = float(m_is["max_dd"])
        if math.isfinite(cagr) and cagr > 1e-12 and math.isfinite(max_dd) and max_dd >= -1e-12:
            return math.inf
    elif criterio == "sortino":
        ret_is: pd.Series = res_is["estrategia"]
        rf_is: pd.Series = res_is["rf"]
        if not ret_is.empty:
            excesso = ret_is - rf_is.reindex(ret_is.index).fillna(0.0)
            media_excesso = float(excesso.mean())
            desvio_neg = float(np.sqrt((excesso.clip(upper=0.0) ** 2).mean()))
            if (
                math.isfinite(media_excesso)
                and media_excesso > 1e-12
                and math.isfinite(desvio_neg)
                and desvio_neg <= 1e-12
            ):
                return math.inf
    return score


def _expandir_e_validar_grade(
    cfg_bt: ConfigBacktest,
    cfg_wf: ConfigWalkForward,
    analista: AnalistaQuantitativo,
) -> list[tuple[dict[str, Any], ConfigBacktest]]:
    """Expande a grade de parâmetros de forma determinística e filtra combinações inválidas."""
    grade = cfg_wf.grade_parametros
    if grade is None:
        grade = _grade_padrao_estrategia(cfg_bt.estrategia)

    candidatos_brutos: list[dict[str, Any]] = []
    if isinstance(grade, dict):
        chaves = sorted(grade.keys())
        for tupla in itertools.product(*(grade[k] for k in chaves)):
            candidatos_brutos.append(dict(zip(chaves, tupla)))
    else:
        for item in grade:
            candidatos_brutos.append({k: item[k] for k in sorted(item)})

    base_dict = asdict(cfg_bt)
    validos: list[tuple[dict[str, Any], ConfigBacktest]] = []
    vistos: set[tuple[tuple[str, Any], ...]] = set()

    for params in candidatos_brutos:
        chave_can = _chave_canonica_parametros(params)
        if chave_can in vistos:
            continue
        vistos.add(chave_can)

        mesclado = {**base_dict, **params}
        try:
            cfg_cand = ConfigBacktest(**mesclado)
        except ValueError:
            continue

        sma_c = cfg_cand.sma_curta if cfg_cand.sma_curta is not None else analista.sma_curta
        sma_l = cfg_cand.sma_longa if cfg_cand.sma_longa is not None else analista.sma_longa
        if sma_c >= sma_l:
            continue

        rsi_e = (
            (45.0 if cfg_cand.estrategia == "sma_rsi" else 30.0)
            if cfg_cand.rsi_entrada is None
            else float(cfg_cand.rsi_entrada)
        )
        rsi_s = (
            (65.0 if cfg_cand.estrategia == "sma_rsi" else 55.0)
            if cfg_cand.rsi_saida is None
            else float(cfg_cand.rsi_saida)
        )
        if rsi_e >= rsi_s:
            continue

        validos.append((params, cfg_cand))

    if not validos:
        raise ValueError(
            "Nenhuma combinação válida restou em `grade_parametros` para a configuração de backtest informada."
        )
    return validos


def _fatiar_analista_ativo(
    analista: AnalistaQuantitativo,
    ticker: str,
    indice_recorte: pd.DatetimeIndex,
) -> AnalistaQuantitativo:
    """Cria cópia isolada de `AnalistaQuantitativo` restrita estritamente a `indice_recorte`."""
    sub = AnalistaQuantitativo(
        tickers=[ticker],
        periodo=analista.periodo,
        intervalo=analista.intervalo,
        rsi_janela=analista.rsi_janela,
        moeda_base=analista.moeda_base,
        moedas={ticker: analista.moedas_manuais[ticker]} if ticker in analista.moedas_manuais else None,
        taxas_livres_manuais=dict(analista.taxas_manuais),
        usar_cache=False,
    )
    sub.fator = analista.fator
    sub.sma_curta = analista.sma_curta
    sub.sma_longa = analista.sma_longa
    sub.moeda_efetiva = analista.moeda_efetiva
    sub.rf_sem_taxa = list(getattr(analista, "rf_sem_taxa", []))
    sub.rf_fallback = list(getattr(analista, "rf_fallback", []))
    sub.cambios_usd = dict(getattr(analista, "cambios_usd", {}))
    sub.cambios_usd_abertura = dict(getattr(analista, "cambios_usd_abertura", {}))
    if ticker in analista.mercado_de:
        sub.mercado_de = {ticker: analista.mercado_de[ticker]}
    if ticker in analista.moeda_de:
        sub.moeda_de = {ticker: analista.moeda_de[ticker]}
    if ticker in analista.escala_de:
        sub.escala_de = {ticker: analista.escala_de[ticker]}

    sub.dados_precos = analista.dados_precos.loc[indice_recorte, [ticker]].copy()
    sub.precos_nativos = analista.precos_nativos.loc[indice_recorte, [ticker]].copy()

    def _recortar_opcional(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or ticker not in df.columns:
            return pd.DataFrame()
        return df.reindex(indice_recorte)[[ticker]].copy()

    sub.dados_abertura = _recortar_opcional(analista.dados_abertura)
    sub.abertura_nativa = _recortar_opcional(analista.abertura_nativa)
    sub.dados_maxima = _recortar_opcional(analista.dados_maxima)
    sub.maxima_nativa = _recortar_opcional(analista.maxima_nativa)
    sub.dados_minima = _recortar_opcional(analista.dados_minima)
    sub.minima_nativa = _recortar_opcional(analista.minima_nativa)
    sub.dados_volume = _recortar_opcional(analista.dados_volume)
    sub.taxas_livres = _recortar_opcional(analista.taxas_livres)

    if not analista.precos_benchmarks.empty:
        sub.precos_benchmarks = analista.precos_benchmarks.reindex(indice_recorte).copy()

    return sub


def _calcular_metricas_serie(
    ret: pd.Series,
    rf: pd.Series | float,
    fator: int,
) -> dict[str, float | int]:
    """Calcula métricas de risco/retorno sobre uma série de retornos por barra."""
    if ret.empty:
        return {
            "retorno_total": np.nan,
            "cagr": np.nan,
            "vol": np.nan,
            "sharpe": np.nan,
            "sortino": np.nan,
            "max_dd": np.nan,
            "max_dd_duracao": 0,
            "calmar": np.nan,
        }

    equity = (1.0 + ret).cumprod()
    anos = len(ret) / float(fator)
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / anos) - 1.0 if anos > 0.0 and total > -1.0 else np.nan

    if isinstance(rf, pd.Series):
        rf_alinhado: pd.Series | float = rf.reindex(ret.index).fillna(0.0)
    else:
        rf_alinhado = float(rf)

    excesso = ret - rf_alinhado
    desvio = float(excesso.std()) if len(excesso) >= 2 else np.nan
    sharpe = (
        float(excesso.mean() / desvio * np.sqrt(fator))
        if math.isfinite(desvio) and desvio > 1e-12
        else np.nan
    )
    desvio_neg = float(np.sqrt((excesso.clip(upper=0.0) ** 2).mean()))
    sortino = (
        float(excesso.mean() / desvio_neg * np.sqrt(fator))
        if math.isfinite(desvio_neg) and desvio_neg > 1e-12
        else np.nan
    )
    pico = np.maximum(equity.cummax(), 1.0)
    dd = equity / pico - 1.0
    max_dd = float(dd.min())
    max_dd_duracao = Backtester._max_dd_duracao(dd)
    calmar = float(cagr / abs(max_dd)) if math.isfinite(cagr) and max_dd < -1e-12 else np.nan
    vol = float(ret.std() * np.sqrt(fator)) if len(ret) >= 2 else np.nan

    return {
        "retorno_total": total,
        "cagr": float(cagr),
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "max_dd_duracao": int(max_dd_duracao),
        "calmar": calmar,
    }


def _calcular_estabilidade_parametros(
    parametros_validos: list[dict[str, Any]],
) -> dict[str, Any]:
    """Resume estabilidade e rotatividade dos parâmetros selecionados nos folds válidos."""
    n = len(parametros_validos)
    if n == 0:
        return {
            "n_folds_validos": 0,
            "n_combinacoes_distintas": 0,
            "combinacao_mais_frequente": None,
            "frequencia_combinacao_moda": np.nan,
            "taxa_troca_parametros": np.nan,
            "por_parametro": {},
        }

    canonicos = [_chave_canonica_parametros(p) for p in parametros_validos]
    contagem = Counter(canonicos)
    moda_tupla, freq_moda = min(
        contagem.items(),
        key=lambda kv: (-kv[1], _chave_ordenacao_canonica(kv[0])),
    )
    trocas = sum(1 for a, b in zip(canonicos[:-1], canonicos[1:]) if a != b)
    taxa_troca = float(trocas / (n - 1)) if n >= 2 else 0.0

    chaves = sorted({k for p in parametros_validos for k in p})
    por_parametro: dict[str, dict[str, Any]] = {}
    for chave in chaves:
        vals = [p[chave] for p in parametros_validos if chave in p]
        cont_val = Counter(vals)
        moda_v, freq_v = min(
            cont_val.items(),
            key=lambda kv: (-kv[1], _chave_ordenacao_valor(kv[0])),
        )
        eh_num = all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in vals)
        if eh_num:
            arr = np.asarray(vals, dtype=float)
            media = float(np.mean(arr))
            desvio = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
        else:
            media = np.nan
            desvio = np.nan
        por_parametro[chave] = {
            "valores": vals,
            "moda": moda_v,
            "frequencia_moda": float(freq_v / len(vals)),
            "n_distintos": len(cont_val),
            "media": media,
            "desvio": desvio,
        }

    return {
        "n_folds_validos": n,
        "n_combinacoes_distintas": len(contagem),
        "combinacao_mais_frequente": dict(moda_tupla),
        "frequencia_combinacao_moda": float(freq_moda / n),
        "taxa_troca_parametros": taxa_troca,
        "por_parametro": por_parametro,
    }


def _calcular_wfe(
    df_folds: pd.DataFrame,
    *,
    retornos_oos: pd.Series,
    rf_oos: pd.Series,
    datas_elegiveis: pd.DatetimeIndex,
    fator: int,
) -> dict[str, float | bool]:
    """Calcula Walk-Forward Efficiency (WFE) apenas sobre folds elegíveis, com piso no denominador."""
    validos = df_folds[df_folds["elegivel"]] if not df_folds.empty else pd.DataFrame()
    ret_elig = retornos_oos.reindex(datas_elegiveis).dropna() if len(datas_elegiveis) > 0 else pd.Series(dtype=float)

    if validos.empty or ret_elig.empty:
        return {
            "retorno_medio_barra_is": np.nan,
            "retorno_medio_barra_oos": np.nan,
            "retorno_anualizado_is": np.nan,
            "retorno_anualizado_oos": np.nan,
            "wfe_retorno": np.nan,
            "sharpe_is_medio": np.nan,
            "sharpe_oos": np.nan,
            "wfe_sharpe": np.nan,
            "wfe_indefinido": True,
        }

    pesos_is = (
        validos["n_barras_is"].to_numpy(dtype=float)
        if "n_barras_is" in validos.columns
        else validos["n_barras_treino"].to_numpy(dtype=float)
    )

    ret_barra_is_vals = validos["retorno_medio_barra_is"].to_numpy(dtype=float)
    mask_ret_is = np.isfinite(ret_barra_is_vals) & (pesos_is > 0.0)
    if np.any(mask_ret_is):
        ret_barra_is_medio = float(np.average(ret_barra_is_vals[mask_ret_is], weights=pesos_is[mask_ret_is]))
        retorno_anualizado_is = float(ret_barra_is_medio * fator)
    else:
        ret_barra_is_medio = np.nan
        retorno_anualizado_is = np.nan

    ret_barra_oos_medio = float(ret_elig.mean())
    retorno_anualizado_oos = float(ret_barra_oos_medio * fator)

    sharpe_is_vals = validos["sharpe_is"].to_numpy(dtype=float)
    mask_sharpe_is = np.isfinite(sharpe_is_vals) & (pesos_is > 0.0)
    if np.any(mask_sharpe_is):
        sharpe_is_medio = float(np.average(sharpe_is_vals[mask_sharpe_is], weights=pesos_is[mask_sharpe_is]))
    else:
        sharpe_is_medio = np.nan

    rf_elig = rf_oos.reindex(ret_elig.index).fillna(0.0)
    excesso_oos = ret_elig - rf_elig
    desvio_oos = float(excesso_oos.std()) if len(excesso_oos) >= 2 else np.nan
    sharpe_oos_elig = (
        float(excesso_oos.mean() / desvio_oos * np.sqrt(fator))
        if math.isfinite(desvio_oos) and desvio_oos > 1e-12
        else np.nan
    )

    wfe_retorno = (
        float(ret_barra_oos_medio / ret_barra_is_medio)
        if (
            math.isfinite(ret_barra_oos_medio)
            and math.isfinite(retorno_anualizado_is)
            and retorno_anualizado_is >= _PISO_WFE_RETORNO
            and ret_barra_is_medio > 1e-12
        )
        else np.nan
    )
    wfe_sharpe = (
        float(sharpe_oos_elig / sharpe_is_medio)
        if (
            math.isfinite(sharpe_oos_elig)
            and math.isfinite(sharpe_is_medio)
            and sharpe_is_medio >= _PISO_WFE_SHARPE
        )
        else np.nan
    )
    wfe_indefinido = bool(not math.isfinite(wfe_retorno) or not math.isfinite(wfe_sharpe))

    return {
        "retorno_medio_barra_is": ret_barra_is_medio,
        "retorno_medio_barra_oos": ret_barra_oos_medio,
        "retorno_anualizado_is": retorno_anualizado_is,
        "retorno_anualizado_oos": retorno_anualizado_oos,
        "wfe_retorno": wfe_retorno,
        "sharpe_is_medio": sharpe_is_medio,
        "sharpe_oos": sharpe_oos_elig,
        "wfe_sharpe": wfe_sharpe,
        "wfe_indefinido": wfe_indefinido,
    }


def _eh_melhor_candidato(
    score_novo: float,
    sharpe_novo: float,
    total_novo: float,
    chave_nova: tuple[tuple[str, Any], ...],
    melhor_atual: tuple[float, float, float, tuple[tuple[str, Any], ...]] | None,
) -> bool:
    """Comparador determinístico (maximiza critério; desempata por Sharpe, retorno e chave canónica)."""
    if melhor_atual is None:
        return True
    score_melhor, sharpe_melhor, total_melhor, chave_melhor = melhor_atual

    if score_novo != score_melhor:
        if math.isinf(score_novo) or math.isinf(score_melhor):
            return score_novo > score_melhor
        if abs(score_novo - score_melhor) > _TOL_EMPATE:
            return score_novo > score_melhor

    sh_n = sharpe_novo if math.isfinite(sharpe_novo) else -math.inf
    sh_m = sharpe_melhor if math.isfinite(sharpe_melhor) else -math.inf
    if sh_n != sh_m:
        if math.isinf(sh_n) or math.isinf(sh_m):
            return sh_n > sh_m
        if abs(sh_n - sh_m) > _TOL_EMPATE:
            return sh_n > sh_m

    tot_n = total_novo if math.isfinite(total_novo) else -math.inf
    tot_m = total_melhor if math.isfinite(total_melhor) else -math.inf
    if tot_n != tot_m:
        if math.isinf(tot_n) or math.isinf(tot_m):
            return tot_n > tot_m
        if abs(tot_n - tot_m) > _TOL_EMPATE:
            return tot_n > tot_m

    return _chave_ordenacao_canonica(chave_nova) < _chave_ordenacao_canonica(chave_melhor)


class ValidadorWalkForward:
    """Motor de validação walk-forward out-of-sample (rolling e anchored) sem look-ahead bias."""

    def __init__(
        self,
        analista: AnalistaQuantitativo,
        config_backtest: ConfigBacktest | None = None,
        config_walkforward: ConfigWalkForward | None = None,
        *,
        modo: str | None = None,
        janela_treino: int | None = None,
        janela_teste: int | None = None,
        passo: int | None = None,
        grade_parametros: dict[str, Sequence[Any]] | Sequence[dict[str, Any]] | None = None,
        criterio_selecao: str | None = None,
        min_trades_treino: int | None = None,
        n_amostras_bootstrap: int | None = None,
        tamanho_bloco_bootstrap: int | None = None,
        seed_bootstrap: Any = _NAO_INFORMADO,
    ) -> None:
        if analista.dados_precos.empty:
            raise ValueError("Rode extrair_dados() antes da validação walk-forward.")

        kwargs_wf: dict[str, Any] = {
            "modo": modo,
            "janela_treino": janela_treino,
            "janela_teste": janela_teste,
            "passo": passo,
            "grade_parametros": grade_parametros,
            "criterio_selecao": criterio_selecao,
            "min_trades_treino": min_trades_treino,
            "n_amostras_bootstrap": n_amostras_bootstrap,
            "tamanho_bloco_bootstrap": tamanho_bloco_bootstrap,
        }
        explicitos = {k: v for k, v in kwargs_wf.items() if v is not None}
        if seed_bootstrap is not _NAO_INFORMADO:
            explicitos["seed_bootstrap"] = seed_bootstrap
        if config_walkforward is not None and explicitos:
            raise ValueError(
                "Informe `config_walkforward` OU parâmetros individuais do walk-forward, não ambos."
            )

        self.a = analista
        self.config_backtest = config_backtest if config_backtest is not None else ConfigBacktest()
        if config_walkforward is not None:
            self.config_walkforward = config_walkforward
        else:
            self.config_walkforward = ConfigWalkForward(**explicitos)

        self._combinacoes = _expandir_e_validar_grade(
            self.config_backtest,
            self.config_walkforward,
            self.a,
        )
        self._max_warmup = max(_warmup_candidato(cfg_cand, self.a) for _, cfg_cand in self._combinacoes)
        if self.config_walkforward.janela_treino - self._max_warmup < _MIN_BARRAS_UTEIS_IS:
            raise ValueError(
                f"`janela_treino` ({self.config_walkforward.janela_treino}) insuficiente para o maior "
                f"aquecimento da grade (`max_warmup`={self._max_warmup}): exige-se "
                f"`janela_treino - max_warmup >= {_MIN_BARRAS_UTEIS_IS}` "
                f"(mínimo {self._max_warmup + _MIN_BARRAS_UTEIS_IS} barras)."
            )
        self.resultados: dict[str, ResultadoWalkForward] = {}
        self.carteira_oos: dict[str, Any] | None = None
        self.resumo = pd.DataFrame()

    @classmethod
    def de_config(
        cls,
        analista: AnalistaQuantitativo,
        cfg_backtest: ConfigBacktest,
        cfg_walkforward: ConfigWalkForward,
    ) -> ValidadorWalkForward:
        """Instancia `ValidadorWalkForward` a partir de `ConfigBacktest` e `ConfigWalkForward`."""
        return cls(
            analista=analista,
            config_backtest=cfg_backtest,
            config_walkforward=cfg_walkforward,
        )

    def _indice_valido_ativo(self, ticker: str) -> pd.DatetimeIndex:
        if ticker not in self.a.dados_precos.columns or ticker not in self.a.precos_nativos.columns:
            raise ValueError(f"Ticker '{ticker}' não encontrado nos dados do AnalistaQuantitativo.")
        base = self.a.dados_precos[ticker].dropna()
        nativo = self.a.precos_nativos[ticker].reindex(base.index)
        idx = pd.DatetimeIndex(base.index[nativo.notna().values])
        if not idx.is_monotonic_increasing:
            idx = idx.sort_values()
        if idx.has_duplicates:
            idx = pd.DatetimeIndex(idx[~idx.duplicated(keep="last")])
        return idx

    def gerar_janelas(self, indice: pd.DatetimeIndex) -> list[JanelaWalkForward]:
        """Gera os folds walk-forward configurados sobre `indice`."""
        cfg = self.config_walkforward
        return gerar_janelas_walkforward(
            indice,
            modo=cfg.modo,
            janela_treino=cfg.janela_treino,
            janela_teste=cfg.janela_teste,
            passo=cfg.passo,
        )

    def _otimizar_fold(
        self,
        ticker: str,
        sub_treino: AnalistaQuantitativo,
    ) -> tuple[dict[str, Any] | None, ConfigBacktest | None, dict[str, Any] | None, float, str | None]:
        """Otimiza a grade estritamente sobre a subjanela IS comum de `sub_treino`."""
        cfg_wf = self.config_walkforward
        idx_tr = sub_treino.dados_precos.index
        if len(idx_tr) <= self._max_warmup:
            return None, None, None, np.nan, "warmup_insuficiente"
        inicio_is_comum = pd.Timestamp(idx_tr[self._max_warmup - 1])

        melhor_params: dict[str, Any] | None = None
        melhor_cfg: ConfigBacktest | None = None
        melhor_res: dict[str, Any] | None = None
        melhor_score: float = np.nan
        melhor_chave_comp: tuple[float, float, float, tuple[tuple[str, Any], ...]] | None = None

        alguma_rodou = False
        alguma_atingiu_min_trades = False

        for params, cfg_cand in self._combinacoes:
            bt_is = Backtester.de_config(sub_treino, cfg_cand)
            res_is = bt_is._rodar_ativo(ticker, min_barras=2, inicio_corte=inicio_is_comum)
            if res_is is None:
                continue
            alguma_rodou = True

            trades_is = int(res_is["trades"])
            if trades_is < cfg_wf.min_trades_treino:
                continue
            alguma_atingiu_min_trades = True

            m_is = res_is["m_est"]
            score_is = _score_ranking_is(cfg_wf.criterio_selecao, res_is)
            if math.isnan(score_is) or score_is == -math.inf:
                continue

            sharpe_is = float(m_is["sharpe"])
            total_is = float(m_is["total"])
            chave_can = _chave_canonica_parametros(params)

            if _eh_melhor_candidato(score_is, sharpe_is, total_is, chave_can, melhor_chave_comp):
                melhor_params = dict(params)
                melhor_cfg = cfg_cand
                melhor_res = res_is
                melhor_score = score_is
                melhor_chave_comp = (score_is, sharpe_is, total_is, chave_can)

        if melhor_params is None:
            if not alguma_rodou:
                motivo = "warmup_insuficiente"
            elif not alguma_atingiu_min_trades:
                motivo = "min_trades_treino"
            else:
                motivo = "score_nao_finito"
            return None, None, None, np.nan, motivo

        return melhor_params, melhor_cfg, melhor_res, melhor_score, None

    @staticmethod
    def _atr_prev_causal(
        sub_ctx: AnalistaQuantitativo,
        ticker: str,
        atr_janela: int,
    ) -> pd.Series:
        """Calcula ATR deslocado de 1 barra (causal) na moeda nativa sobre `sub_ctx`."""
        idx_ctx = sub_ctx.precos_nativos.index
        nativo = sub_ctx.precos_nativos[ticker]
        if not sub_ctx.abertura_nativa.empty and ticker in sub_ctx.abertura_nativa.columns:
            ab_nat = sub_ctx.abertura_nativa[ticker].reindex(idx_ctx)
            ab_nat = ab_nat.where(ab_nat > 0).fillna(nativo.shift(1)).fillna(nativo)
        else:
            ab_nat = nativo.copy()
        if not sub_ctx.maxima_nativa.empty and ticker in sub_ctx.maxima_nativa.columns:
            max_nat = sub_ctx.maxima_nativa[ticker].reindex(idx_ctx)
            max_nat = max_nat.where(max_nat > 0).fillna(np.maximum(nativo, ab_nat))
        else:
            max_nat = np.maximum(nativo, ab_nat)
        if not sub_ctx.minima_nativa.empty and ticker in sub_ctx.minima_nativa.columns:
            min_nat = sub_ctx.minima_nativa[ticker].reindex(idx_ctx)
            min_nat = min_nat.where(min_nat > 0).fillna(np.minimum(nativo, ab_nat))
        else:
            min_nat = np.minimum(nativo, ab_nat)
        return sub_ctx.calcular_atr(max_nat, min_nat, nativo, janela=atr_janela).shift(1)

    def executar_ativo(self, ticker: str) -> ResultadoWalkForward:
        """Executa validação walk-forward completa para um único ativo em passagem OOS contínua."""
        cfg_wf = self.config_walkforward
        cfg_bt = self.config_backtest
        idx = self._indice_valido_ativo(ticker)
        janelas = self.gerar_janelas(idx)

        if not janelas:
            raise ValueError(
                f"{ticker}: série com {len(idx)} barras é insuficiente para formar ao menos 1 fold "
                f"(mínimo necessário: janela_treino + janela_teste = "
                f"{cfg_wf.janela_treino + cfg_wf.janela_teste})."
            )

        assert cfg_wf.passo is not None
        if cfg_wf.passo < cfg_wf.janela_teste and len(janelas) > 1:
            logger.warning(
                "%s: `passo` (%d) < `janela_teste` (%d): janelas de teste se sobrepõem; "
                "a curva OOS encadeada mantém o fold causal mais recente em cada data.",
                ticker,
                cfg_wf.passo,
                cfg_wf.janela_teste,
            )

        idx_oos_total = idx[janelas[0].pos_inicio_teste : janelas[-1].pos_fim_teste]
        pos_ef_oos = pd.Series(0.0, index=idx_oos_total, dtype=float)
        elegivel_por_barra = pd.Series(False, index=idx_oos_total, dtype=bool)
        stop_loss_oos = pd.Series(np.nan, index=idx_oos_total, dtype=float)
        trailing_stop_oos = pd.Series(np.nan, index=idx_oos_total, dtype=float)
        atr_mult_oos = pd.Series(np.nan, index=idx_oos_total, dtype=float)
        atr_prev_oos = pd.Series(np.nan, index=idx_oos_total, dtype=float)

        meta_folds: list[dict[str, Any]] = []
        params_validos: list[dict[str, Any]] = []

        for j in janelas:
            idx_treino = idx[j.pos_inicio_treino : j.pos_fim_treino]
            idx_teste = idx[j.pos_inicio_teste : j.pos_fim_teste]
            # Contexto causal completo desde a barra 0 até fim_teste (preserva EWM/estado no rolling)
            idx_ctx = idx[: j.pos_fim_teste]

            # Isolamento estrito: o treino nunca recebe nenhuma barra >= inicio_teste
            sub_treino = _fatiar_analista_ativo(self.a, ticker, idx_treino)
            melhor_params, melhor_cfg, res_is, score_is, motivo = self._otimizar_fold(ticker, sub_treino)

            if melhor_params is None or melhor_cfg is None or res_is is None:
                logger.warning(
                    "%s | Fold %d (%s a %s): nenhuma combinação elegível (%s); "
                    "mantendo 100%% em caixa na janela OOS (%s a %s).",
                    ticker,
                    j.fold,
                    j.inicio_treino.date(),
                    j.fim_treino.date(),
                    motivo,
                    j.inicio_teste.date(),
                    j.fim_teste.date(),
                )
                pos_ef_oos.loc[idx_teste] = 0.0
                elegivel_por_barra.loc[idx_teste] = False
                stop_loss_oos.loc[idx_teste] = np.nan
                trailing_stop_oos.loc[idx_teste] = np.nan
                atr_mult_oos.loc[idx_teste] = np.nan
                atr_prev_oos.loc[idx_teste] = np.nan

                elegivel = False
                m_is_dict = {
                    "total": np.nan,
                    "cagr": np.nan,
                    "sharpe": np.nan,
                    "sortino": np.nan,
                    "calmar": np.nan,
                    "max_dd": np.nan,
                }
                ret_barra_is = np.nan
                n_barras_is = 0
                trades_is = 0
            else:
                sub_ctx = _fatiar_analista_ativo(self.a, ticker, idx_ctx)
                bt_fold = Backtester.de_config(sub_ctx, melhor_cfg)
                nativo_ctx = sub_ctx.precos_nativos[ticker]
                pos_fold = bt_fold._posicao(nativo_ctx)
                pos_ef_fold = pos_fold.shift(1).fillna(0.0)
                pos_ef_oos.loc[idx_teste] = pos_ef_fold.reindex(idx_teste).fillna(0.0)
                elegivel_por_barra.loc[idx_teste] = True

                stop_loss_oos.loc[idx_teste] = (
                    np.nan if melhor_cfg.stop_loss is None else float(melhor_cfg.stop_loss)
                )
                trailing_stop_oos.loc[idx_teste] = (
                    np.nan if melhor_cfg.trailing_stop is None else float(melhor_cfg.trailing_stop)
                )
                atr_mult_oos.loc[idx_teste] = (
                    np.nan if melhor_cfg.atr_mult is None else float(melhor_cfg.atr_mult)
                )
                if melhor_cfg.atr_mult is not None:
                    atr_prev_fold = self._atr_prev_causal(sub_ctx, ticker, melhor_cfg.atr_janela)
                    atr_prev_oos.loc[idx_teste] = atr_prev_fold.reindex(idx_teste)
                else:
                    atr_prev_oos.loc[idx_teste] = np.nan

                elegivel = True
                m_is_dict = res_is["m_est"]
                ret_is_s: pd.Series = res_is["estrategia"]
                ret_barra_is = float(ret_is_s.mean()) if not ret_is_s.empty else np.nan
                n_barras_is = len(ret_is_s)
                trades_is = int(res_is["trades"])
                params_validos.append(dict(melhor_params))

            meta_folds.append(
                {
                    "janela": j,
                    "idx_treino": idx_treino,
                    "idx_teste": idx_teste,
                    "elegivel": elegivel,
                    "motivo": motivo,
                    "parametros": melhor_params,
                    "score_is": score_is,
                    "m_is": m_is_dict,
                    "ret_barra_is": ret_barra_is,
                    "n_barras_is": n_barras_is,
                    "trades_is": trades_is,
                }
            )

        # Passagem única contínua no motor sobre a série OOS encadeada (preserva posição, gaps, equity e IR)
        idx_full_oos = idx[: janelas[-1].pos_fim_teste]
        sub_full = _fatiar_analista_ativo(self.a, ticker, idx_full_oos)
        bt_continuo = Backtester.de_config(sub_full, cfg_bt)
        usa_stops_por_barra = bool(
            stop_loss_oos.notna().any()
            or trailing_stop_oos.notna().any()
            or atr_mult_oos.notna().any()
        )
        res_oos_continuo = bt_continuo._rodar_ativo(
            ticker,
            min_barras=1,
            inicio_corte=janelas[0].fim_treino,
            pos_ef_override=pos_ef_oos,
            stop_loss_serie=stop_loss_oos if usa_stops_por_barra else None,
            trailing_stop_serie=trailing_stop_oos if usa_stops_por_barra else None,
            atr_mult_serie=atr_mult_oos if usa_stops_por_barra else None,
            atr_prev_serie=atr_prev_oos if atr_mult_oos.notna().any() else None,
        )
        if res_oos_continuo is None:
            raise ValueError(f"{ticker}: falha ao simular série OOS contínua.")

        retornos_oos = res_oos_continuo["estrategia"]
        rf_oos = res_oos_continuo["rf"]
        trocas_oos = res_oos_continuo["trocas"]
        entradas_barra_oos = res_oos_continuo["entradas_barra"]
        r_bruto_oos = res_oos_continuo["r_bruto"]
        intra_oos = res_oos_continuo["intra"]

        curva_patrimonio_oos = (1.0 + retornos_oos).cumprod()

        retornos_bh_oos = r_bruto_oos.copy()
        if not retornos_bh_oos.empty:
            tem_abertura_ticker = (
                cfg_bt.execucao == "abertura"
                and not self.a.dados_abertura.empty
                and ticker in self.a.dados_abertura.columns
            )
            if tem_abertura_ticker:
                retornos_bh_oos.iloc[0] = (1.0 - cfg_bt.custo) * (1.0 + float(intra_oos.iloc[0])) - 1.0
            else:
                retornos_bh_oos.iloc[0] = (1.0 - cfg_bt.custo) * (1.0 + float(retornos_bh_oos.iloc[0])) - 1.0
        curva_bh_oos = (1.0 + retornos_bh_oos).cumprod()

        linhas_folds: list[dict[str, Any]] = []
        for meta in meta_folds:
            j = meta["janela"]
            idx_treino = meta["idx_treino"]
            idx_teste = meta["idx_teste"]
            m_is_dict = meta["m_is"]

            ret_fold = retornos_oos.reindex(idx_teste)
            rf_fold = rf_oos.reindex(idx_teste)
            trocas_fold = trocas_oos.reindex(idx_teste).fillna(0.0)
            entradas_fold = int(entradas_barra_oos.reindex(idx_teste).fillna(0).sum())
            m_oos_fold = _calcular_metricas_serie(ret_fold, rf_fold, self.a.fator)

            sharpe_is = float(m_is_dict["sharpe"])
            sharpe_oos_fold = float(m_oos_fold["sharpe"])
            razao_sharpe = (
                float(sharpe_oos_fold / sharpe_is)
                if math.isfinite(sharpe_oos_fold) and math.isfinite(sharpe_is) and sharpe_is >= _PISO_WFE_SHARPE
                else np.nan
            )

            linhas_folds.append(
                {
                    "fold": j.fold,
                    "inicio_treino": j.inicio_treino,
                    "fim_treino": j.fim_treino,
                    "inicio_teste": j.inicio_teste,
                    "fim_teste": j.fim_teste,
                    "n_barras_treino": len(idx_treino),
                    "n_barras_is": int(meta["n_barras_is"]),
                    "n_barras_teste": len(idx_teste),
                    "elegivel": bool(meta["elegivel"]),
                    "motivo_fallback": meta["motivo"],
                    "parametros": meta["parametros"],
                    "score_is": float(meta["score_is"]),
                    "retorno_is": float(m_is_dict["total"]),
                    "retorno_medio_barra_is": float(meta["ret_barra_is"]),
                    "cagr_is": float(m_is_dict["cagr"]),
                    "sharpe_is": sharpe_is,
                    "sortino_is": float(m_is_dict["sortino"]),
                    "calmar_is": float(m_is_dict["calmar"]),
                    "max_dd_is": float(m_is_dict["max_dd"]),
                    "trades_is": int(meta["trades_is"]),
                    "retorno_oos": float(m_oos_fold["retorno_total"]),
                    "retorno_medio_barra_oos": float(ret_fold.mean()) if not ret_fold.empty else np.nan,
                    "cagr_oos": float(m_oos_fold["cagr"]),
                    "sharpe_oos": sharpe_oos_fold,
                    "sortino_oos": float(m_oos_fold["sortino"]),
                    "calmar_oos": float(m_oos_fold["calmar"]),
                    "max_dd_oos": float(m_oos_fold["max_dd"]),
                    "turnover_anual_oos": float(trocas_fold.mean() * self.a.fator) if not trocas_fold.empty else 0.0,
                    "trades_oos": entradas_fold,
                    "razao_sharpe_oos_is": razao_sharpe,
                }
            )

        # B2: trades_oos_total contado pós-deduplicação a partir de trocas_oos contínua
        trades_oos_total = int(math.ceil(float(trocas_oos.sum()) / 2.0)) if not trocas_oos.empty else 0

        df_folds = pd.DataFrame(linhas_folds)
        metricas_oos = _calcular_metricas_serie(retornos_oos, rf_oos, self.a.fator)
        n_total = len(df_folds)
        n_validos = int(df_folds["elegivel"].sum())
        metricas_oos.update(
            {
                "trades_total": trades_oos_total,
                "stops_total": int(res_oos_continuo["stops"]),
                "ir_pago": float(res_oos_continuo["ir_pago"]),
                "turnover_anual": float(trocas_oos.mean() * self.a.fator) if not trocas_oos.empty else 0.0,
                "folds_total": n_total,
                "folds_validos": n_validos,
                "folds_fallback": n_total - n_validos,
                "taxa_folds_validos": float(n_validos / n_total) if n_total > 0 else 0.0,
            }
        )
        metricas_bh_oos = _calcular_metricas_serie(retornos_bh_oos, rf_oos, self.a.fator)
        datas_elegiveis = idx_oos_total[elegivel_por_barra.to_numpy(dtype=bool)]
        wfe = _calcular_wfe(
            df_folds,
            retornos_oos=retornos_oos,
            rf_oos=rf_oos,
            datas_elegiveis=datas_elegiveis,
            fator=self.a.fator,
        )
        estabilidade = _calcular_estabilidade_parametros(params_validos)
        significancia = bootstrap_sharpe(
            retornos_oos,
            rf=rf_oos,
            fator=self.a.fator,
            n_amostras=cfg_wf.n_amostras_bootstrap,
            tamanho_bloco=cfg_wf.tamanho_bloco_bootstrap,
            seed=cfg_wf.seed_bootstrap,
        )

        return ResultadoWalkForward(
            ticker=ticker,
            modo=cfg_wf.modo,
            criterio_selecao=cfg_wf.criterio_selecao,
            folds=df_folds,
            retornos_oos=retornos_oos,
            curva_patrimonio_oos=curva_patrimonio_oos,
            retornos_bh_oos=retornos_bh_oos,
            curva_bh_oos=curva_bh_oos,
            rf_oos=rf_oos,
            metricas_oos=metricas_oos,
            metricas_bh_oos=metricas_bh_oos,
            wfe=wfe,
            estabilidade_parametros=estabilidade,
            significancia_oos=significancia,
        )

    def executar(self) -> pd.DataFrame:
        """Executa validação walk-forward para todos os ativos (e carteira 1/N quando >= 2 ativos).

        Observações
        -----------
        A carteira OOS (`CARTEIRA (peso igual)`) combina as curvas individuais com alocação inicial
        igual (`1/N`) **sem rebalanceamento periódico** (pesos evoluem com o desempenho de cada ativo),
        truncada à interseção temporal `[inicio_comum, fim_comum]` coberta por todos os ativos.
        Quando `moeda_efetiva == "local"` e os ativos possuem mais de uma moeda nativa sem conversão
        cambial, a agregação da carteira é bloqueada com `ValueError`.
        """
        self.resultados = {}
        self.carteira_oos = None
        erros: list[str] = []

        for ticker in self.a.tickers:
            try:
                self.resultados[ticker] = self.executar_ativo(ticker)
            except ValueError as exc:
                erros.append(str(exc))
                logger.warning("%s: validação walk-forward ignorada (%s).", ticker, exc)

        if not self.resultados:
            detalhe = "; ".join(erros) if erros else "nenhum ativo com dados suficientes."
            raise ValueError(f"Nenhum ativo produziu folds walk-forward válidos: {detalhe}")

        linhas: dict[str, dict[str, Any]] = {}
        for ticker, res in self.resultados.items():
            m = res.metricas_oos
            mbh = res.metricas_bh_oos
            wfe = res.wfe
            estab = res.estabilidade_parametros
            sig = res.significancia_oos
            linhas[ticker] = {
                "Modo": res.modo,
                "Folds_Total": m["folds_total"],
                "Folds_Validos": m["folds_validos"],
                "Retorno_OOS_%": float(m["retorno_total"]) * 100.0,
                "CAGR_OOS_%": float(m["cagr"]) * 100.0,
                "CAGR_BH_OOS_%": float(mbh["cagr"]) * 100.0,
                "Sharpe_OOS": m["sharpe"],
                "Sortino_OOS": m["sortino"],
                "Calmar_OOS": m["calmar"],
                "MaxDD_OOS_%": float(m["max_dd"]) * 100.0,
                "Turnover_Anual_OOS": m["turnover_anual"],
                "WFE_Retorno": wfe["wfe_retorno"],
                "WFE_Sharpe": wfe["wfe_sharpe"],
                "Estabilidade_Moda_%": (
                    float(estab["frequencia_combinacao_moda"]) * 100.0
                    if math.isfinite(float(estab["frequencia_combinacao_moda"]))
                    else np.nan
                ),
                "Taxa_Troca_Params_%": (
                    float(estab["taxa_troca_parametros"]) * 100.0
                    if math.isfinite(float(estab["taxa_troca_parametros"]))
                    else np.nan
                ),
                "Bootstrap_IC_Inf": sig["ic_inf"],
                "Bootstrap_IC_Sup": sig["ic_sup"],
                "Bootstrap_P_Valor": sig["p_valor"],
            }

        if len(self.resultados) >= 2:
            moedas_resultados = {self.a.moeda_nativa(t) for t in self.resultados}
            if self.a.moeda_efetiva == "local" and len(moedas_resultados) > 1:
                raise ValueError(
                    "Não é possível agregar carteira OOS com moedas mistas sem conversão cambial "
                    f"(`moeda_efetiva='local'`, moedas encontradas: {sorted(moedas_resultados)}). "
                    "Use `moeda_base='USD'`, `'BRL'` ou `'auto'` para converter os ativos à mesma moeda."
                )

            inicio_comum = max(r.retornos_oos.index[0] for r in self.resultados.values())
            fim_comum = min(r.retornos_oos.index[-1] for r in self.resultados.values())
            eq_est_cols: dict[str, pd.Series] = {}
            eq_bh_cols: dict[str, pd.Series] = {}
            if inicio_comum <= fim_comum:
                for ticker, r in self.resultados.items():
                    s_est = r.retornos_oos.loc[
                        (r.retornos_oos.index >= inicio_comum) & (r.retornos_oos.index <= fim_comum)
                    ]
                    s_bh = r.retornos_bh_oos.loc[
                        (r.retornos_bh_oos.index >= inicio_comum) & (r.retornos_bh_oos.index <= fim_comum)
                    ]
                    if not s_est.empty:
                        eq_est_cols[ticker] = (1.0 + s_est).cumprod()
                    if not s_bh.empty:
                        eq_bh_cols[ticker] = (1.0 + s_bh).cumprod()
            else:
                logger.warning(
                    "Carteira OOS não agregada: não há interseção temporal comum entre os ativos "
                    "(inicio_comum=%s > fim_comum=%s).",
                    inicio_comum.date(),
                    fim_comum.date(),
                )

            if len(eq_est_cols) == len(self.resultados):
                # Peso inicial igual 1/N sem rebalanceamento periódico (drift weights),
                # truncado à interseção [inicio_comum, fim_comum]
                eq_est_df = pd.concat(eq_est_cols, axis=1, sort=True).ffill().fillna(1.0)
                idx_comum = eq_est_df.index
                curva_cart = eq_est_df.mean(axis=1)
                ret_cart = curva_cart.pct_change().fillna(0.0)
                ret_cart.iloc[0] = float(curva_cart.iloc[0] - 1.0)

                eq_bh_df = pd.concat(eq_bh_cols, axis=1, sort=True).reindex(idx_comum).ffill().fillna(1.0)
                curva_bh_cart = eq_bh_df.mean(axis=1)
                ret_bh_cart = curva_bh_cart.pct_change().fillna(0.0)
                ret_bh_cart.iloc[0] = float(curva_bh_cart.iloc[0] - 1.0)

                rf_df = pd.concat(
                    {
                        t: r.rf_oos.loc[(r.rf_oos.index >= inicio_comum) & (r.rf_oos.index <= fim_comum)]
                        for t, r in self.resultados.items()
                    },
                    axis=1,
                    sort=True,
                )
                rf_cart = rf_df.reindex(idx_comum).fillna(0.0).mean(axis=1)

                m_cart = _calcular_metricas_serie(ret_cart, rf_cart, self.a.fator)
                mbh_cart = _calcular_metricas_serie(ret_bh_cart, rf_cart, self.a.fator)
                cfg_wf = self.config_walkforward
                sig_cart = bootstrap_sharpe(
                    ret_cart,
                    rf=rf_cart,
                    fator=self.a.fator,
                    n_amostras=cfg_wf.n_amostras_bootstrap,
                    tamanho_bloco=cfg_wf.tamanho_bloco_bootstrap,
                    seed=cfg_wf.seed_bootstrap,
                )

                self.carteira_oos = {
                    "retornos": ret_cart,
                    "curva_patrimonio": curva_cart,
                    "retornos_bh": ret_bh_cart,
                    "curva_bh": curva_bh_cart,
                    "rf": rf_cart,
                    "metricas": m_cart,
                    "metricas_bh": mbh_cart,
                    "significancia": sig_cart,
                }

                wfe_rets = [
                    r.wfe["wfe_retorno"]
                    for r in self.resultados.values()
                    if math.isfinite(r.wfe["wfe_retorno"])
                ]
                wfe_shs = [
                    r.wfe["wfe_sharpe"]
                    for r in self.resultados.values()
                    if math.isfinite(r.wfe["wfe_sharpe"])
                ]
                linhas["CARTEIRA (peso igual)"] = {
                    "Modo": cfg_wf.modo,
                    "Folds_Total": np.nan,
                    "Folds_Validos": np.nan,
                    "Retorno_OOS_%": float(m_cart["retorno_total"]) * 100.0,
                    "CAGR_OOS_%": float(m_cart["cagr"]) * 100.0,
                    "CAGR_BH_OOS_%": float(mbh_cart["cagr"]) * 100.0,
                    "Sharpe_OOS": m_cart["sharpe"],
                    "Sortino_OOS": m_cart["sortino"],
                    "Calmar_OOS": m_cart["calmar"],
                    "MaxDD_OOS_%": float(m_cart["max_dd"]) * 100.0,
                    "Turnover_Anual_OOS": float(
                        np.mean([r.metricas_oos["turnover_anual"] for r in self.resultados.values()])
                    ),
                    "WFE_Retorno": float(np.mean(wfe_rets)) if wfe_rets else np.nan,
                    "WFE_Sharpe": float(np.mean(wfe_shs)) if wfe_shs else np.nan,
                    "Estabilidade_Moda_%": np.nan,
                    "Taxa_Troca_Params_%": np.nan,
                    "Bootstrap_IC_Inf": sig_cart["ic_inf"],
                    "Bootstrap_IC_Sup": sig_cart["ic_sup"],
                    "Bootstrap_P_Valor": sig_cart["p_valor"],
                }

        self.resumo = pd.DataFrame.from_dict(linhas, orient="index")
        return self.resumo

    def avaliar_significancia(
        self,
        n_amostras: int = 1000,
        tamanho_bloco: int | None = None,
        seed: int | None = 42,
    ) -> pd.DataFrame:
        """Avalia significância estatística do Sharpe OOS encadeado via Moving Block Bootstrap."""
        if not self.resultados:
            raise ValueError("Rode executar() antes de avaliar_significancia().")

        linhas: dict[str, dict[str, float | int]] = {}
        for ticker, res in self.resultados.items():
            bs = bootstrap_sharpe(
                res.retornos_oos,
                rf=res.rf_oos,
                fator=self.a.fator,
                n_amostras=n_amostras,
                tamanho_bloco=tamanho_bloco,
                seed=seed,
            )
            linhas[ticker] = {
                "Sharpe_Obs": bs["sharpe_obs"],
                "IC_Inf": bs["ic_inf"],
                "IC_Sup": bs["ic_sup"],
                "P_Valor": bs["p_valor"],
                "Tamanho_Bloco": bs["tamanho_bloco"],
            }

        if self.carteira_oos is not None:
            bs_cart = bootstrap_sharpe(
                self.carteira_oos["retornos"],
                rf=self.carteira_oos.get("rf", 0.0),
                fator=self.a.fator,
                n_amostras=n_amostras,
                tamanho_bloco=tamanho_bloco,
                seed=seed,
            )
            linhas["CARTEIRA (peso igual)"] = {
                "Sharpe_Obs": bs_cart["sharpe_obs"],
                "IC_Inf": bs_cart["ic_inf"],
                "IC_Sup": bs_cart["ic_sup"],
                "P_Valor": bs_cart["p_valor"],
                "Tamanho_Bloco": bs_cart["tamanho_bloco"],
            }

        return pd.DataFrame.from_dict(linhas, orient="index")
