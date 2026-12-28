"""Download e conversão cambial cruzada via USD."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Iterable

import pandas as pd

from financas.dados import baixar_precos_yahoo, descartar_barra_em_aberto, extrair_campo, tornar_naive
from financas.mercados import PARES_USD

logger = logging.getLogger(__name__)


def baixar_cambios(
    moedas: Iterable[str],
    periodo: str = "3y",
    intervalo: str = "1wk",
    *,
    agora_utc: datetime | None = None,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series], list[str]]:
    """Baixa USD por 1 unidade de cada moeda pedida (fechamento e abertura).

    Devolve `(usd_fechamento, usd_abertura, falhas)`.
    """
    pedidas = [m for m in sorted(set(moedas)) if m != "USD"]
    usd_c: dict[str, pd.Series] = {}
    usd_a: dict[str, pd.Series] = {}
    falhas: list[str] = []

    pares = {m: PARES_USD[m] for m in pedidas if m in PARES_USD}
    falhas += [m for m in pedidas if m not in PARES_USD]

    if pares:
        simbolos = [s for s, _ in pares.values()]
        try:
            brutos = baixar_precos_yahoo(simbolos, period=periodo, interval=intervalo)
            fecho = tornar_naive(extrair_campo(brutos, "Close", simbolos))
            abert = tornar_naive(extrair_campo(brutos, "Open", simbolos))
            fecho = descartar_barra_em_aberto(fecho, intervalo=intervalo, agora_utc=agora_utc)
            abert = descartar_barra_em_aberto(abert, intervalo=intervalo, agora_utc=agora_utc)
        except Exception as exc:
            logger.warning("Erro ao baixar pares de câmbio %s: %s", simbolos, exc)
            fecho, abert = pd.DataFrame(), pd.DataFrame()

        for m, (simbolo, invertido) in pares.items():
            if simbolo not in fecho.columns:
                falhas.append(m)
                continue
            c = fecho[simbolo].where(lambda x: x > 0).dropna()
            if c.empty:
                falhas.append(m)
                continue
            a = abert[simbolo].reindex(c.index) if simbolo in abert.columns else c.copy()
            a = a.where(a > 0).fillna(c.shift(1)).fillna(c)
            usd_c[m] = 1.0 / c if invertido else c
            usd_a[m] = 1.0 / a if invertido else a

    return usd_c, usd_a, falhas


def fator_cambio(
    origem: str,
    base: str,
    usd_por: dict[str, pd.Series],
    indice: pd.DatetimeIndex,
) -> pd.Series:
    """Quantas unidades de `base` valem 1 unidade de `origem` (cruzando via USD), alinhado ao índice."""

    def usd(m: str) -> pd.Series:
        if m == "USD":
            return pd.Series(1.0, index=indice)
        s = usd_por[m].where(lambda x: x > 0).dropna()
        if not s.empty and len(indice) > 0 and s.index.min() > indice.min():
            logger.warning(
                "Série cambial de %s inicia em %s, após o início do índice (%s); "
                "aplicando bfill limitado a 5 barras para evitar look-ahead cambial.",
                m,
                s.index.min(),
                indice.min(),
            )
        uniao = s.index.union(indice).sort_values()
        return s.reindex(uniao).ffill().bfill(limit=5).reindex(indice)

    return usd(origem) / usd(base)


def converter_moeda(
    df: pd.DataFrame,
    moeda_de: dict[str, str],
    usd_por: dict[str, pd.Series],
    base: str,
) -> pd.DataFrame:
    """Converte cada coluna da moeda original para `base` preservando NaNs de feriados locais."""
    if df.empty:
        return df.copy()
    saida = df.copy()
    for col in df.columns:
        moeda = moeda_de[col]
        if moeda != base:
            fator = fator_cambio(moeda, base, usd_por, df.index)
            saida[col] = df[col] * fator
    return saida
