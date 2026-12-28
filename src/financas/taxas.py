"""Obtenção e capitalização de taxas livres de risco (BCB, Yahoo ^IRX, FRED e fallbacks)."""

from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd
import requests

from financas.dados import baixar_precos_yahoo, extrair_campo, sessao_http, tornar_naive
from financas.mercados import RF_FONTES

logger = logging.getLogger(__name__)

_FRED_ONLINE: bool = True


def resetar_disjuntor_fred(ativo: bool = True) -> None:
    """Permite reativar/desativar o disjuntor do FRED (útil em testes e diagnósticos)."""
    global _FRED_ONLINE
    _FRED_ONLINE = ativo


def converter_taxa(taxa_anual: float, periodos_por_ano: int) -> float:
    """Converte taxa anual em taxa por período (juros compostos)."""
    return (1.0 + taxa_anual) ** (1.0 / periodos_por_ano) - 1.0


def taxa_cdi_anual() -> float:
    """CDI anualizado atual (série 4389 do Banco Central), em fração. Usado como plano B."""
    url = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.4389/dados/ultimos/1?formato=json"
    resp = sessao_http().get(url, timeout=10)
    resp.raise_for_status()
    return float(resp.json()[0]["valor"]) / 100.0


def taxa_treasury_anual() -> float:
    """T-Bill de 13 semanas (^IRX) atual, em fração. Usado como plano B."""
    brutos = baixar_precos_yahoo("^IRX", period="5d", interval="1d", auto_adjust=False)
    serie = extrair_campo(brutos, "Close", ["^IRX"]).iloc[:, 0].dropna()
    return float(np.atleast_1d(serie)[-1]) / 100.0


def cdi_diario(inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.Series:
    """CDI diário (série 12 do Banco Central), em fração por dia útil. Consulta em blocos de 9 anos."""
    inicio_ts = pd.Timestamp(inicio).normalize()
    fim_ts = pd.Timestamp(fim).normalize()
    partes = []
    ini = inicio_ts
    sessao = sessao_http()
    while ini <= fim_ts:
        fim_bloco = min(ini + pd.DateOffset(years=9) - pd.Timedelta(days=1), fim_ts)
        url = (
            "https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados?formato=json"
            f"&dataInicial={ini:%d/%m/%Y}&dataFinal={fim_bloco:%d/%m/%Y}"
        )
        resp = sessao.get(url, timeout=20)
        resp.raise_for_status()
        dados = resp.json()
        if dados:
            partes.append(pd.DataFrame(dados))
        ini = fim_bloco + pd.Timedelta(days=1)
    if not partes:
        raise ValueError("o Banco Central não devolveu dados do CDI para o período")
    df = pd.concat(partes, ignore_index=True)
    serie = pd.Series(
        df["valor"].astype(float).values / 100.0,
        index=pd.to_datetime(df["data"], format="%d/%m/%Y"),
    )
    return serie[~serie.index.duplicated()].sort_index()


def treasury_diario(inicio: pd.Timestamp, fim: pd.Timestamp) -> pd.Series:
    """T-Bill 13 semanas (^IRX) convertido em taxa diária (252 pregões por ano)."""
    brutos = baixar_precos_yahoo(
        "^IRX",
        start=(pd.Timestamp(inicio) - pd.Timedelta(days=15)).strftime("%Y-%m-%d"),
        end=(pd.Timestamp(fim) + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
    )
    serie = tornar_naive(extrair_campo(brutos, "Close", ["^IRX"]))
    if serie.empty or serie.iloc[:, 0].dropna().empty:
        raise ValueError("sem dados do ^IRX")
    valores = serie.iloc[:, 0].dropna()
    return (1.0 + valores / 100.0) ** (1.0 / 252.0) - 1.0


def fred_diario(
    series_ids: list[str], inicio: pd.Timestamp, fim: pd.Timestamp
) -> tuple[pd.Series, str]:
    """Juros de curto prazo do FRED (CSV público, sem chave) -> taxa diária por dia útil.

    Inclui disjuntor (circuit breaker) e timeout curto (4s) para não travar caso o IP sofra bloqueio.
    """
    global _FRED_ONLINE
    if not _FRED_ONLINE:
        raise ConnectionError("servidor do FRED inacessível nesta sessão (disjuntor ativo)")
    ini = (pd.Timestamp(inicio) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    fim_txt = pd.Timestamp(fim).strftime("%Y-%m-%d")
    combinada = None
    erros: list[str] = []
    sessao = sessao_http()

    for sid in series_ids:
        try:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={ini}&coed={fim_txt}"
            resp = sessao.get(url, timeout=(3, 4))
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            serie = pd.Series(
                pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                index=pd.to_datetime(df.iloc[:, 0]),
            ).dropna()
            if serie.empty:
                raise ValueError("série vazia")
            combinada = serie if combinada is None else combinada.combine_first(serie)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            _FRED_ONLINE = False
            erros.append(f"{sid}: timeout/conexão ({type(exc).__name__})")
            break
        except Exception as exc:
            erros.append(f"{sid}: {exc}")

    if combinada is None:
        raise ValueError("; ".join(erros))

    dias = pd.bdate_range(pd.Timestamp(inicio).normalize(), pd.Timestamp(fim).normalize())
    combinada = combinada.sort_index()
    anual = combinada.reindex(combinada.index.union(dias)).ffill().reindex(dias).bfill()
    nota = ""
    if (pd.Timestamp(fim) - combinada.index.max()).days > 200:
        nota = f" [última observação em {combinada.index.max():%Y-%m}; mantida desde então]"
    return (1.0 + anual / 100.0) ** (1.0 / 252.0) - 1.0, nota


def _normalizar_datas_diarias(idx: pd.Index) -> pd.DatetimeIndex:
    """Converte índice temporal para datas naive à meia-noite (evita deslocamento de 1 dia no searchsorted)."""
    dt_idx = pd.DatetimeIndex(idx)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
    return dt_idx.normalize()


def compoe_rf_no_indice(rf_uniao: pd.Series, indice: pd.DatetimeIndex) -> pd.Series:
    """Reindexa RF por barra preservando juros compostos através de feriados não comuns."""
    if len(indice) == 0:
        return pd.Series(dtype=float, index=indice)
    if rf_uniao is None or rf_uniao.empty:
        return pd.Series(0.0, index=indice, dtype=float)
    rf_limpa = rf_uniao.sort_index()
    if rf_limpa.index.has_duplicates:
        rf_limpa = rf_limpa.loc[~rf_limpa.index.duplicated(keep="last")]
    uniao = rf_limpa.index.union(indice).sort_values()
    rf_cheia = rf_limpa.reindex(uniao).fillna(0.0)
    fator_acum = (1.0 + rf_cheia).cumprod()
    fator_idx = fator_acum.reindex(indice)
    rf_comp = fator_idx.pct_change()
    rf_comp.iloc[0] = float(rf_cheia.loc[indice[0]])
    return rf_comp.fillna(0.0)


def _inferir_intervalo_indice(idx_datas: pd.DatetimeIndex) -> str:
    if len(idx_datas) < 2:
        return "1d"
    med_dias = float(np.median(np.diff(idx_datas) / np.timedelta64(1, "D")))
    if med_dias >= 25.0:
        return "1mo"
    if med_dias >= 5.0:
        return "1wk"
    return "1d"


def acumular_taxa(
    taxa_diaria: pd.Series,
    indice: pd.DatetimeIndex,
    intervalo: str | None = None,
) -> pd.Series:
    """Capitaliza a taxa diária dentro da janela exata de cada barra (`1d`, `1wk`, `1mo`).

    - `1d`: acumula `(indice[i-1], indice[i]]`.
    - `1wk` / `1mo`: Yahoo marca barras no início do período (segunda-feira / dia 1º), portanto
      cada barra `i` acumula `[indice[i], indice[i+1])` (e a última barra estende `+7d` / `+1mo`).
    - Propaga a última taxa diária conhecida por até 5 dias úteis no final da série para evitar
      zerar a RF diante do atraso típico de 1–2 dias úteis na publicação do BCB.
    """
    taxa = taxa_diaria.dropna().sort_index()
    if taxa.empty or len(indice) == 0:
        return pd.Series(0.0, index=indice)
    taxa_datas = _normalizar_datas_diarias(taxa.index)
    taxa_norm = pd.Series(taxa.values, index=taxa_datas, dtype=float)
    if taxa_norm.index.has_duplicates:
        taxa_norm = taxa_norm.loc[~taxa_norm.index.duplicated(keep="last")]
    idx_datas = _normalizar_datas_diarias(indice)

    intervalo_eff = (
        str(intervalo).strip().lower()
        if intervalo is not None
        else _inferir_intervalo_indice(idx_datas)
    )

    if intervalo_eff in ("1wk", "1mo"):
        passo_fim = pd.Timedelta(days=7) if intervalo_eff == "1wk" else pd.DateOffset(months=1)
        limites = idx_datas.append(pd.DatetimeIndex([idx_datas[-1] + passo_fim]))
        fim_cobertura = limites[-1] - pd.Timedelta(days=1)
        side = "left"
    else:
        passo_ini = (idx_datas[1] - idx_datas[0]) if len(idx_datas) > 1 else pd.Timedelta(days=1)
        limites = idx_datas.insert(0, idx_datas[0] - passo_ini)
        fim_cobertura = idx_datas[-1]
        side = "right"

    ultima_data = taxa_norm.index[-1]
    if ultima_data < fim_cobertura:
        dias_atraso = pd.bdate_range(ultima_data + pd.Timedelta(days=1), fim_cobertura)
        if 0 < len(dias_atraso) <= 5:
            ext = pd.Series(float(taxa_norm.iloc[-1]), index=dias_atraso, dtype=float)
            taxa_norm = pd.concat([taxa_norm, ext])

    log_acum = np.concatenate([[0.0], np.log1p(taxa_norm.values).cumsum()])
    pos_limites = taxa_norm.index.searchsorted(limites, side=side)
    inicios, fins = pos_limites[:-1], pos_limites[1:]
    return pd.Series(np.expm1(log_acum[fins] - log_acum[inicios]), index=indice)


def taxa_da_moeda(
    moeda: str,
    indice: pd.DatetimeIndex,
    fim: pd.Timestamp,
    fator: int,
    taxas_manuais: dict[str, float] | None = None,
) -> tuple[pd.Series, str, bool]:
    """Taxa livre de risco POR BARRA de uma moeda.

    Devolve `(serie, descricao_da_fonte, sem_taxa)`.
    """
    manuais = taxas_manuais or {}
    if moeda in manuais:
        anual = manuais[moeda] / 100.0
        return (
            pd.Series(converter_taxa(anual, fator), index=indice),
            f"manual ({anual * 100:.2f}% a.a., constante)",
            False,
        )

    fonte = RF_FONTES.get(moeda)
    if fonte and fonte["tipo"] == "proxy":
        serie, desc, sem_taxa = taxa_da_moeda(fonte["moeda"], indice, fim, fator, manuais)
        return serie, f"{fonte['nome']} -> {desc}", sem_taxa

    try:
        if fonte is None:
            raise ValueError("sem fonte automática configurada")
        nota = ""
        passo_ini = (indice[1] - indice[0]) if len(indice) > 1 else pd.Timedelta(days=7)
        ini_busca = indice[0] - passo_ini
        if fonte["tipo"] == "bcb":
            diaria = cdi_diario(ini_busca, fim)
        elif fonte["tipo"] == "yahoo":
            diaria = treasury_diario(ini_busca, fim)
        else:
            diaria, nota = fred_diario(fonte["series"], ini_busca, fim)
        intervalo_rf = {252: "1d", 52: "1wk", 12: "1mo"}.get(int(fator))
        return acumular_taxa(diaria, indice, intervalo=intervalo_rf), f"{fonte['nome']} | histórico{nota}", False
    except Exception as exc:
        logger.warning("Taxa histórica de %s indisponível (%s). Ativando plano B...", moeda, exc)

    try:
        if moeda == "BRL":
            anual = taxa_cdi_anual()
            origem_b = "CDI atual BCB"
        elif moeda == "USD":
            anual = taxa_treasury_anual()
            origem_b = "^IRX atual Yahoo"
        elif fonte and "fallback" in fonte:
            anual = float(fonte["fallback"]) / 100.0
            origem_b = "fallback de referência do Banco Central local"
        else:
            raise ValueError("não há taxa de fallback configurada para esta moeda")
        return (
            pd.Series(converter_taxa(anual, fator), index=indice),
            f"plano B ({origem_b}: {anual * 100:.2f}% a.a. constante)",
            False,
        )
    except Exception as exc:
        logger.warning(
            "%s: usando taxa 0 (%s). Defina taxas_livres_manuais={'%s': 2.0} (%% a.a.).",
            moeda,
            exc,
            moeda,
        )
        return pd.Series(0.0, index=indice), "SEM TAXA (0%)", True
