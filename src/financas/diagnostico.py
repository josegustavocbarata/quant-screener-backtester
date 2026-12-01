"""Diagnóstico das fontes externas (Yahoo Finance, Banco Central e FRED)."""

from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from financas.analista import AnalistaQuantitativo
from financas.dados import baixar_precos_yahoo, buscar_info_ticker, extrair_campo, sessao_http, tornar_naive
from financas.mercados import MERCADOS, PARES_USD, RF_FONTES, mercado_por_simbolo, normalizar_moeda
from financas.taxas import cdi_diario, resetar_disjuntor_fred, taxa_cdi_anual, treasury_diario

logger = logging.getLogger(__name__)


def diagnosticar_fontes(dias: int = 400, testar_moedas_dos_tickers: bool = True) -> pd.DataFrame:
    """Testa com dados reais todas as fontes externas usadas pelo pacote e devolve um DataFrame."""
    hoje = pd.Timestamp.today().normalize()
    inicio = hoje - pd.Timedelta(days=dias)
    linhas: list[dict] = []

    def reg(grupo: str, item: str, ok: bool, detalhe: str, aviso: bool = False) -> bool:
        status = "⚠️" if (ok and aviso) else ("✅" if ok else "❌")
        linhas.append({"Grupo": grupo, "Item": item, "Status": status, "Detalhe": detalhe})
        return ok

    def baixar_serie(simbolo: str, intervalo: str = "1wk") -> pd.Series:
        df = baixar_precos_yahoo(
            simbolo,
            start=inicio.strftime("%Y-%m-%d"),
            end=(hoje + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            interval=intervalo,
        )
        c = tornar_naive(extrair_campo(df, "Close", [simbolo]))
        return c.iloc[:, 0].dropna() if not c.empty else pd.Series(dtype=float)

    def checar_yahoo(grupo: str, item: str, simbolo: str, min_barras: int = 20) -> bool:
        try:
            s = baixar_serie(simbolo)
            if len(s) < min_barras:
                return reg(grupo, item, False, f"{simbolo}: só {len(s)} barras")
            atraso = (hoje - s.index[-1]).days
            return reg(
                grupo,
                item,
                True,
                f"{simbolo}: {len(s)} barras, última {s.index[-1]:%Y-%m-%d}"
                f"{' (defasada ' + str(atraso) + ' dias)' if atraso > 21 else ''}",
                aviso=atraso > 21,
            )
        except Exception as exc:
            return reg(grupo, item, False, f"{simbolo}: {type(exc).__name__}: {exc}")

    logger.info("1/5 Benchmarks de cada mercado (Yahoo)...")
    for _, (moeda, bench, nome) in MERCADOS.items():
        checar_yahoo("Benchmark", f"{nome} ({moeda})", bench)

    logger.info("2/5 Pares de câmbio contra o USD (Yahoo)...")
    for moeda, (simbolo, _) in PARES_USD.items():
        checar_yahoo("Câmbio", f"{moeda}/USD", simbolo)

    logger.info("3/5 Taxas livres de risco: BRL, USD e FRED...")
    try:
        d = cdi_diario(hoje - pd.Timedelta(days=30), hoje)
        reg(
            "Taxa livre",
            "BRL: CDI diário (BCB SGS 12)",
            len(d) > 5,
            f"{len(d)} dias, último {d.index[-1]:%Y-%m-%d} = {((1 + d.iloc[-1]) ** 252 - 1) * 100:.2f}% a.a.",
        )
    except Exception as exc:
        reg("Taxa livre", "BRL: CDI diário (BCB SGS 12)", False, f"{type(exc).__name__}: {exc}")

    try:
        reg("Taxa livre", "BRL: CDI atual (plano B, SGS 4389)", True, f"{taxa_cdi_anual() * 100:.2f}% a.a.")
    except Exception as exc:
        reg("Taxa livre", "BRL: CDI atual (plano B, SGS 4389)", False, f"{type(exc).__name__}: {exc}")

    try:
        d = treasury_diario(hoje - pd.Timedelta(days=30), hoje)
        reg(
            "Taxa livre",
            "USD: T-Bill 13 semanas (^IRX)",
            len(d) > 5,
            f"{len(d)} dias, último {d.index[-1]:%Y-%m-%d} = {((1 + d.iloc[-1]) ** 252 - 1) * 100:.2f}% a.a.",
        )
    except Exception as exc:
        reg("Taxa livre", "USD: T-Bill 13 semanas (^IRX)", False, f"{type(exc).__name__}: {exc}")

    fred_bloqueado = False
    resetar_disjuntor_fred(True)
    for moeda, fonte in RF_FONTES.items():
        if fonte["tipo"] != "fred":
            continue
        frescas = []
        fb_val = fonte.get("fallback", 0.0)
        for sid in fonte["series"]:
            item = f"{moeda}: FRED {sid}"
            if fred_bloqueado:
                reg(
                    "Taxa livre",
                    item,
                    True,
                    f"pulado (FRED indisponível) -> plano B automático ({fb_val:.2f}% a.a.)",
                    aviso=True,
                )
                continue
            try:
                url = (
                    f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
                    f"&cosd={inicio:%Y-%m-%d}&coed={hoje:%Y-%m-%d}"
                )
                resp = sessao_http().get(url, timeout=(3, 4))
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                valores = pd.to_numeric(df.iloc[:, 1], errors="coerce")
                datas = pd.to_datetime(df.iloc[:, 0])[valores.notna()]
                if valores.notna().sum() == 0:
                    reg("Taxa livre", item, False, "série existe, mas sem observações")
                    continue
                atraso = (hoje - datas.max()).days
                recentes = int((datas >= inicio).sum())
                fresca = atraso <= 200
                reg(
                    "Taxa livre",
                    item,
                    True,
                    f"{recentes} obs no período; última {datas.max():%Y-%m-%d} = "
                    f"{valores[valores.notna()].iloc[-1]:.2f}% (atraso de {atraso} dias)",
                    aviso=not fresca,
                )
                if fresca:
                    frescas.append(sid)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                fred_bloqueado = True
                resetar_disjuntor_fred(False)
                reg(
                    "Taxa livre",
                    item,
                    True,
                    f"Timeout no FRED ({type(exc).__name__}); disjuntor ativado -> plano B ({fb_val:.2f}% a.a.)",
                    aviso=True,
                )
            except Exception as exc:
                reg("Taxa livre", item, False, f"{type(exc).__name__}: {exc}")

        reg(
            "Taxa livre (resumo)",
            f"{moeda}: taxa utilizável",
            True,
            f"série atualizada: {', '.join(frescas)}"
            if frescas
            else f"plano B automático ativo ({fb_val:.2f}% a.a. constante)",
            aviso=not bool(frescas),
        )

    sem_fonte = sorted({m for (m, _, _) in MERCADOS.values()} - set(RF_FONTES))
    for moeda in sem_fonte:
        reg(
            "Taxa livre (resumo)",
            f"{moeda}: sem fonte automática",
            True,
            "defina taxas_livres_manuais (senão a taxa livre de risco fica 0%)",
            aviso=True,
        )

    if testar_moedas_dos_tickers:
        logger.info("4/5 Moeda informada pelo Yahoo para um ticker de cada mercado...")
        amostra = [
            "AAPL", "PETR4.SA", "SAP.DE", "MC.PA", "ASML.AS", "ENI.MI", "SAN.MC",
            "SHEL.L", "NESN.SW", "7203.T", "0700.HK", "600519.SS", "RELIANCE.NS",
            "SHOP.TO", "BHP.AX", "005930.KS", "2330.TW", "D05.SI", "WALMEX.MX",
            "VOLV-B.ST", "NOVO-B.CO", "EQNR.OL", "2222.SR",
        ]
        for t in amostra:
            mk = mercado_por_simbolo(t)
            esperado = MERCADOS[mk][0] if mk else "USD"
            try:
                bruto = buscar_info_ticker(t).get("currency")
                if not bruto:
                    reg("Moeda do ticker", t, False, "Yahoo não informou currency")
                    continue
                moeda, escala = normalizar_moeda(bruto)
                reg(
                    "Moeda do ticker",
                    t,
                    moeda == esperado,
                    f"Yahoo: {bruto} -> {moeda} (escala {escala}); esperado {esperado}",
                )
            except Exception as exc:
                reg("Moeda do ticker", t, False, f"{type(exc).__name__}: {exc}")

    logger.info("5/5 Conversão ponta a ponta (BRL, EUR e USD)...")
    try:
        teste = AnalistaQuantitativo(["AAPL", "SAP.DE", "PETR4.SA"], periodo="1y", moeda_base="BRL")
        teste.extrair_dados()
        teste.processar_screener()
        reg(
            "Ponta a ponta",
            "AAPL + SAP.DE + PETR4.SA em BRL",
            not teste.screener.empty,
            f"{len(teste.tickers)} ativos, moeda {teste.moeda_efetiva}",
        )
    except Exception as exc:
        reg("Ponta a ponta", "AAPL + SAP.DE + PETR4.SA em BRL", False, f"{type(exc).__name__}: {exc}")

    return pd.DataFrame(linhas)
