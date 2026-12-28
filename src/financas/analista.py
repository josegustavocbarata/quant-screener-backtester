"""Motor de análise quantitativa, screener multi-mercado e indicadores técnicos."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from financas.cache import (
    CacheDados,
    gerar_chave_cache,
    normalizar_indice_temporal,
    normalizar_payload_chave,
)
from financas.cambio import baixar_cambios, converter_moeda, fator_cambio
from financas.config import ConfigAnalise
from financas.dados import (
    _agora_utc,
    baixar_precos_yahoo,
    buscar_infos_paralelo,
    descartar_barra_em_aberto,
    extrair_campo,
    tornar_naive,
)
from financas.mercados import (
    FATORES,
    INDICES_EUA,
    JANELAS_CORR,
    MERCADOS,
    MOEDA_BENCHMARK,
    MOEDAS_SUPORTADAS,
    PARES_USD,
    RF_FONTES,
    SMAS,
    SUFIXOS,
    listar_mercados,
    mercado_da_moeda,
    mercado_por_simbolo,
    normalizar_moeda,
)
from financas.taxas import compoe_rf_no_indice, converter_taxa, taxa_da_moeda

logger = logging.getLogger(__name__)

_TOL_SYNC_FX_SEGUNDOS = 300.0


def _parse_timestamp_utc(valor: Any) -> datetime | None:
    if not isinstance(valor, str) or not valor.strip():
        return None
    try:
        dt = datetime.fromisoformat(valor.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class AnalistaQuantitativo:
    """Screener quantitativo multi-mercado: risco/retorno, indicadores técnicos e fundamentos.

    Desacoplado da camada de apresentação (Plotly/display): todos os gráficos ficam em
    `financas.graficos`.
    """

    MERCADOS = MERCADOS
    SUFIXOS = SUFIXOS
    INDICES_EUA = INDICES_EUA
    MOEDA_BENCHMARK = MOEDA_BENCHMARK
    PARES_USD = PARES_USD
    MOEDAS_SUPORTADAS = MOEDAS_SUPORTADAS
    RF_FONTES = RF_FONTES
    _FATORES = FATORES
    _SMAS = SMAS
    _JANELAS_CORR = JANELAS_CORR

    def __init__(
        self,
        tickers: Iterable[str],
        periodo: str = "3y",
        intervalo: str = "1wk",
        rsi_janela: int = 14,
        moeda_base: str = "auto",
        moedas: dict[str, str] | None = None,
        taxas_livres_manuais: dict[str, float] | None = None,
        usar_cache: bool = True,
        forcar_atualizacao: bool = False,
        cache_ttl_horas: float = 24.0,
        cache_dir: str | Path | None = None,
    ) -> None:
        if isinstance(tickers, (str, bytes)):
            raise ValueError("`tickers` deve ser uma coleção de strings (ex.: ['AAPL']), não uma string única.")
        cfg = ConfigAnalise(
            tickers=list(tickers),
            periodo=periodo,
            intervalo=intervalo,
            rsi_janela=rsi_janela,
            moeda_base=moeda_base,
            moedas=moedas or {},
            taxas_livres_manuais=taxas_livres_manuais or {},
            usar_cache=usar_cache,
            forcar_atualizacao=forcar_atualizacao,
            cache_ttl_horas=cache_ttl_horas,
            cache_dir=cache_dir,
        )
        self.config = cfg
        self.tickers: list[str] = list(cfg.tickers)
        self.periodo: str = cfg.periodo
        self.intervalo: str = cfg.intervalo
        self.rsi_janela: int = cfg.rsi_janela
        self.fator: int = FATORES[self.intervalo]
        self.sma_curta, self.sma_longa = SMAS[self.intervalo]
        self.moeda_base: str = cfg.moeda_base
        self.moeda_efetiva: str = "local"
        self.moedas_manuais: dict[str, str] = dict(cfg.moedas)
        self.taxas_manuais: dict[str, float] = dict(cfg.taxas_livres_manuais)
        self.usar_cache: bool = cfg.usar_cache
        self.forcar_atualizacao: bool = cfg.forcar_atualizacao
        self.cache_ttl_horas: float = cfg.cache_ttl_horas
        self.cache_dir: str | Path | None = cfg.cache_dir

        self.mercado_de: dict[str, str] = {}
        self.moeda_de: dict[str, str] = {}
        self.escala_de: dict[str, float] = {}
        self._infos: dict[str, dict] = {}
        self.rf_sem_taxa: list[str] = []
        self.rf_fallback: list[str] = []
        self.cambios_usd: dict[str, pd.Series] = {}
        self.cambios_usd_abertura: dict[str, pd.Series] = {}
        self.captura_precos_utc: datetime | None = None
        self.captura_fx_utc: datetime | None = None

        self.dados_precos = pd.DataFrame()
        self.dados_abertura = pd.DataFrame()
        self.dados_maxima = pd.DataFrame()
        self.dados_minima = pd.DataFrame()
        self.precos_nativos = pd.DataFrame()
        self.abertura_nativa = pd.DataFrame()
        self.maxima_nativa = pd.DataFrame()
        self.minima_nativa = pd.DataFrame()
        self.dados_volume = pd.DataFrame()
        self.precos_benchmarks = pd.DataFrame()
        self.retornos = pd.DataFrame()
        self.dados_fundamentos = pd.DataFrame()
        self.taxas_livres = pd.DataFrame()
        self.screener = pd.DataFrame()

    @classmethod
    def de_config(cls, cfg: ConfigAnalise) -> AnalistaQuantitativo:
        """Instancia `AnalistaQuantitativo` a partir de um objeto `ConfigAnalise`."""
        return cls(
            tickers=cfg.tickers,
            periodo=cfg.periodo,
            intervalo=cfg.intervalo,
            rsi_janela=cfg.rsi_janela,
            moeda_base=cfg.moeda_base,
            moedas=cfg.moedas,
            taxas_livres_manuais=cfg.taxas_livres_manuais,
            usar_cache=cfg.usar_cache,
            forcar_atualizacao=cfg.forcar_atualizacao,
            cache_ttl_horas=cfg.cache_ttl_horas,
            cache_dir=cfg.cache_dir,
        )

    @staticmethod
    def listar_mercados() -> pd.DataFrame:
        return listar_mercados()

    @staticmethod
    def _mercado_por_simbolo(ticker: str) -> str | None:
        return mercado_por_simbolo(ticker)

    @staticmethod
    def _mercado_da_moeda(moeda: str) -> str:
        return mercado_da_moeda(moeda)

    @staticmethod
    def _normalizar_moeda(codigo: str) -> tuple[str, float]:
        return normalizar_moeda(codigo)

    @staticmethod
    def _converter_taxa(taxa_anual: float, periodos_por_ano: int) -> float:
        return converter_taxa(taxa_anual, periodos_por_ano)

    @staticmethod
    def _num(valor) -> float:
        try:
            return float(valor)
        except (TypeError, ValueError):
            return np.nan

    def moeda_nativa(self, ticker: str) -> str:
        return self.moeda_de.get(ticker, "USD")

    def benchmark_de(self, ticker: str) -> str:
        return self.MERCADOS[self.mercado_de[ticker]][1]

    def moeda_taxa(self, ticker: str) -> str:
        return self.moeda_de[ticker] if self.moeda_efetiva == "local" else self.moeda_efetiva

    def rotulo_moeda(self) -> str:
        return "moeda original de cada ativo" if self.moeda_efetiva == "local" else self.moeda_efetiva

    # ------------------------------------------------------------------
    # Classificação, câmbio, taxas e extração
    # ------------------------------------------------------------------
    def _classificar_ativos(self) -> None:
        """Descobre mercado, moeda e escala de cada ticker em paralelo."""
        self.mercado_de, self.moeda_de, self.escala_de, self._infos = {}, {}, {}, {}
        infos_paralelos = buscar_infos_paralelo(self.tickers)

        for t in self.tickers:
            info = infos_paralelos.get(t, {})
            self._infos[t] = info
            mk = mercado_por_simbolo(t)
            codigo = self.moedas_manuais.get(t) or info.get("currency")
            if codigo:
                moeda, escala = normalizar_moeda(codigo)
            elif mk is not None:
                moeda, escala = self.MERCADOS[mk][0], (0.01 if mk == "GB" else 1.0)
                if mk == "GB":
                    logger.warning(
                        "%s: Yahoo não informou a moeda; assumindo pence (GBp). "
                        "Se estiver em libras, use moedas={'%s': 'GBP'}.",
                        t,
                        t,
                    )
            else:
                moeda, escala = "USD", 1.0
                logger.warning(
                    "%s: mercado não reconhecido; assumindo USD. "
                    "Se for outra moeda, use moedas={'%s': 'EUR'}.",
                    t,
                    t,
                )
            if mk is None:
                mk = mercado_da_moeda(moeda)
            self.mercado_de[t], self.moeda_de[t], self.escala_de[t] = mk, moeda, escala
            extra = " (subunidade convertida)" if escala != 1.0 else ""
            logger.info(
                "   %s: %s | moeda %s%s | benchmark %s",
                t,
                self.MERCADOS[mk][2],
                moeda,
                extra,
                self.MERCADOS[mk][1],
            )

    def _criar_cache(self) -> CacheDados | None:
        if not self.usar_cache or self.cache_ttl_horas <= 0.0:
            return None
        return CacheDados(cache_dir=self.cache_dir, ttl_horas=self.cache_ttl_horas)

    def _obter_precos_brutos(
        self,
        simbolos: list[str],
        *,
        captura_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """Obtém dados brutos OHLCV usando cache local (quando habilitado)."""
        agora = captura_utc if captura_utc is not None else _agora_utc()
        if agora.tzinfo is None:
            agora = agora.replace(tzinfo=timezone.utc)
        else:
            agora = agora.astimezone(timezone.utc)

        params = normalizar_payload_chave(
            tickers=simbolos,
            periodo=self.periodo,
            intervalo=self.intervalo,
            moeda_base=self.moeda_base,
            tipo_serie="precos",
        )
        chave = gerar_chave_cache(
            tickers=simbolos,
            periodo=self.periodo,
            intervalo=self.intervalo,
            moeda_base=self.moeda_base,
            tipo_serie="precos",
        )
        cache = self._criar_cache()

        if cache is not None and not self.forcar_atualizacao:
            em_cache = cache.carregar_com_meta(chave, agora=agora)
            if em_cache is not None:
                df_cache, meta_cache = em_cache
                df_cache = descartar_barra_em_aberto(
                    df_cache, intervalo=self.intervalo, agora_utc=agora
                )
                extras = meta_cache.get("extras", {})
                ts_cache = _parse_timestamp_utc(
                    extras.get("capturado_em") or meta_cache.get("criado_em")
                )
                self.captura_precos_utc = ts_cache or agora
                logger.info("   Preços OHLCV carregados do cache local (%s).", chave)
                return df_cache

        brutos = baixar_precos_yahoo(simbolos, period=self.periodo, interval=self.intervalo)
        self.captura_precos_utc = agora
        if brutos is not None and not brutos.empty:
            brutos = normalizar_indice_temporal(brutos)
            brutos = descartar_barra_em_aberto(
                brutos, intervalo=self.intervalo, agora_utc=agora
            )
            if not brutos.empty:
                precos_check = extrair_campo(brutos, "Close", simbolos).dropna(axis="columns", how="all")
                todos_presentes = all(s in precos_check.columns for s in simbolos)
                if cache is not None and todos_presentes:
                    cache.salvar(
                        chave,
                        brutos,
                        parametros=params,
                        metadados_extra={"capturado_em": agora.isoformat()},
                        criado_em=agora,
                    )
        return brutos

    def _obter_cambios_brutos(
        self,
        moedas: set[str],
        *,
        captura_utc: datetime | None = None,
        data_max_precos: pd.Timestamp | None = None,
    ) -> tuple[dict[str, pd.Series], dict[str, pd.Series], list[str]]:
        """Obtém séries brutas de câmbio via USD sincronizadas ao instante de captura dos preços."""
        ref_utc = captura_utc if captura_utc is not None else (self.captura_precos_utc or _agora_utc())
        if ref_utc.tzinfo is None:
            ref_utc = ref_utc.replace(tzinfo=timezone.utc)
        else:
            ref_utc = ref_utc.astimezone(timezone.utc)

        moedas_ord = sorted(moedas)
        params = normalizar_payload_chave(
            tickers=moedas_ord,
            periodo=self.periodo,
            intervalo=self.intervalo,
            moeda_base=self.moeda_base,
            tipo_serie="fx",
        )
        chave = gerar_chave_cache(
            tickers=moedas_ord,
            periodo=self.periodo,
            intervalo=self.intervalo,
            moeda_base=self.moeda_base,
            tipo_serie="fx",
        )
        cache = self._criar_cache()

        if cache is not None and not self.forcar_atualizacao:
            em_cache = cache.carregar_com_meta(chave, agora=ref_utc)
            if em_cache is not None:
                df_fx, meta_fx = em_cache
                extras = meta_fx.get("extras", {})
                ts_fx = _parse_timestamp_utc(
                    extras.get("capturado_em") or meta_fx.get("criado_em")
                )
                dessincronizado = (
                    ts_fx is None
                    or abs((ts_fx - ref_utc).total_seconds()) > _TOL_SYNC_FX_SEGUNDOS
                )
                if not dessincronizado and data_max_precos is not None and not df_fx.empty:
                    max_fx = pd.Timestamp(df_fx.index.max()).normalize()
                    max_p = pd.Timestamp(data_max_precos).normalize()
                    if max_fx < max_p:
                        dessincronizado = True

                if dessincronizado:
                    logger.warning(
                        "Cache de câmbio dessincronizado com a captura dos preços "
                        "(FX=%s vs preços=%s); recoletando câmbio sincronizado.",
                        ts_fx,
                        ref_utc,
                    )
                else:
                    df_fx = descartar_barra_em_aberto(
                        df_fx, intervalo=self.intervalo, agora_utc=ref_utc
                    )
                    moedas_disp = extras.get("moedas_disponiveis", [])
                    usd_c = {
                        m: df_fx[f"close:{m}"].dropna()
                        for m in moedas_disp
                        if f"close:{m}" in df_fx.columns
                    }
                    usd_a = {
                        m: df_fx[f"open:{m}"].dropna()
                        for m in moedas_disp
                        if f"open:{m}" in df_fx.columns
                    }
                    falhas = list(extras.get("falhas", []))
                    if not falhas:
                        self.captura_fx_utc = ts_fx or ref_utc
                        logger.info("   Séries cambiais carregadas do cache local (%s).", chave)
                        return usd_c, usd_a, falhas

        usd_c_raw, usd_a_raw, falhas = baixar_cambios(
            moedas_ord,
            periodo=self.periodo,
            intervalo=self.intervalo,
            agora_utc=ref_utc,
        )
        usd_c: dict[str, pd.Series] = {}
        usd_a: dict[str, pd.Series] = {}
        for m, s in usd_c_raw.items():
            s_df = descartar_barra_em_aberto(
                s.to_frame("v"), intervalo=self.intervalo, agora_utc=ref_utc
            )
            if data_max_precos is not None and not s_df.empty:
                s_df = s_df.loc[s_df.index <= data_max_precos]
            usd_c[m] = s_df["v"]
        for m, s in usd_a_raw.items():
            s_df = descartar_barra_em_aberto(
                s.to_frame("v"), intervalo=self.intervalo, agora_utc=ref_utc
            )
            if data_max_precos is not None and not s_df.empty:
                s_df = s_df.loc[s_df.index <= data_max_precos]
            usd_a[m] = s_df["v"]

        self.captura_fx_utc = ref_utc
        if cache is not None and usd_c and not falhas:
            colunas: dict[str, pd.Series] = {}
            for m in sorted(usd_c):
                colunas[f"close:{m}"] = usd_c[m]
                colunas[f"open:{m}"] = usd_a.get(m, usd_c[m])
            df_fx = pd.DataFrame(colunas)
            if not df_fx.empty:
                cache.salvar(
                    chave,
                    df_fx,
                    parametros=params,
                    metadados_extra={
                        "moedas_disponiveis": sorted(usd_c),
                        "falhas": [],
                        "capturado_em": ref_utc.isoformat(),
                    },
                    criado_em=ref_utc,
                )
        return usd_c, usd_a, falhas

    def _obter_taxa_livre_moeda(
        self,
        moeda: str,
        indice: pd.DatetimeIndex,
        fim: pd.Timestamp,
    ) -> tuple[pd.Series, str, bool]:
        """Obtém série bruta de taxa livre de risco de uma moeda usando cache local (quando habilitado)."""
        if moeda in self.taxas_manuais or len(indice) == 0:
            return taxa_da_moeda(
                moeda=moeda,
                indice=indice,
                fim=fim,
                fator=self.fator,
                taxas_manuais=self.taxas_manuais,
            )

        cal_payload = ",".join(pd.DatetimeIndex(indice).strftime("%Y-%m-%d")).encode("utf-8")
        cal_hash = hashlib.sha256(cal_payload).hexdigest()[:12]
        rf_tokens = [moeda, f"CAL:{cal_hash}"]
        params = normalizar_payload_chave(
            tickers=rf_tokens,
            periodo=self.periodo,
            intervalo=self.intervalo,
            moeda_base=self.moeda_base,
            tipo_serie="rf",
        )
        chave = gerar_chave_cache(
            tickers=rf_tokens,
            periodo=self.periodo,
            intervalo=self.intervalo,
            moeda_base=self.moeda_base,
            tipo_serie="rf",
        )
        cache = self._criar_cache()

        if cache is not None and not self.forcar_atualizacao:
            em_cache = cache.carregar_com_meta(chave)
            if em_cache is not None:
                df_rf, meta_rf = em_cache
                if "taxa" in df_rf.columns:
                    extras = meta_rf.get("extras", {})
                    serie = df_rf["taxa"]
                    if serie.index.equals(indice):
                        desc = str(extras.get("desc", "cache local"))
                        sem_taxa = bool(extras.get("sem_taxa", False))
                        return serie, f"{desc} [cache]", sem_taxa

        serie, desc, sem_taxa = taxa_da_moeda(
            moeda=moeda,
            indice=indice,
            fim=fim,
            fator=self.fator,
            taxas_manuais=self.taxas_manuais,
        )
        eh_fallback = sem_taxa or ("plano b" in desc.lower())
        if cache is not None and not eh_fallback and not serie.empty:
            cache.salvar(
                chave,
                pd.DataFrame({"taxa": serie}, index=serie.index),
                parametros=params,
                metadados_extra={"desc": desc, "sem_taxa": sem_taxa},
            )
        return serie, desc, sem_taxa

    def obter_taxas_livres(self) -> None:
        """Monta a taxa livre de risco (por barra) de cada ticker, na moeda adequada."""
        indice = self.dados_precos.index
        fim = pd.Timestamp.today().normalize()
        self.rf_sem_taxa = []
        self.rf_fallback = []
        series: dict[str, pd.Series] = {}

        for moeda in sorted({self.moeda_taxa(t) for t in self.tickers}):
            serie, desc, sem_taxa = self._obter_taxa_livre_moeda(moeda, indice, fim)
            if sem_taxa:
                self.rf_sem_taxa.append(moeda)
            if "plano b" in desc.lower():
                self.rf_fallback.append(moeda)
                if len(indice) > 5:
                    logger.warning(
                        "%s: taxa livre de risco usando fallback estático (Plano B) sobre %d barras (> 5); "
                        "backtests com caixa_rende_rf=True exigem série histórica ou taxas_livres_manuais.",
                        moeda,
                        len(indice),
                    )
            series[moeda] = serie
            serie_ret = serie.iloc[1:] if len(serie) > 1 else serie
            media = (1.0 + serie_ret).prod() ** (self.fator / max(1, len(serie_ret))) - 1.0
            logger.info("   %s: %s | média %.2f%% a.a. no período", moeda, desc, media * 100.0)

        self.taxas_livres = pd.DataFrame({t: series[self.moeda_taxa(t)] for t in self.tickers})

    def extrair_dados(self) -> None:
        """Baixa preços OHLC (ativos + benchmarks + câmbio), volume, fundamentos e taxas livres."""
        logger.info("Identificando mercado e moeda de cada ativo...")
        self._classificar_ativos()

        benchmarks: list[str] = []
        for t in self.tickers:
            mk = self.mercado_de[t]
            bench = self.MERCADOS[mk][1]
            self.moeda_de.setdefault(bench, self.MOEDA_BENCHMARK.get(bench, self.MERCADOS[mk][0]))
            if bench not in benchmarks:
                benchmarks.append(bench)

        captura_utc = _agora_utc()
        self.cambios_usd = {}
        self.cambios_usd_abertura = {}
        self.captura_fx_utc = None

        simbolos = list(dict.fromkeys(self.tickers + benchmarks))
        brutos = self._obter_precos_brutos(simbolos, captura_utc=captura_utc)

        precos = tornar_naive(extrair_campo(brutos, "Close", simbolos)).dropna(axis="columns", how="all")
        abertura = tornar_naive(extrair_campo(brutos, "Open", simbolos))
        maxima = tornar_naive(extrair_campo(brutos, "High", simbolos))
        minima = tornar_naive(extrair_campo(brutos, "Low", simbolos))
        volume = tornar_naive(extrair_campo(brutos, "Volume", simbolos))

        faltando = [t for t in self.tickers if t not in precos.columns]
        if faltando:
            logger.warning("Sem dados para: %s (verifique o ticker e o sufixo)", ", ".join(faltando))
        self.tickers = [t for t in self.tickers if t in precos.columns]
        if not self.tickers:
            raise ValueError("Nenhum ticker válido foi encontrado.")

        prev_close = precos.apply(lambda s: s.dropna().shift(1).reindex(precos.index))
        abertura = abertura.reindex(index=precos.index, columns=precos.columns)
        abertura = abertura.where(abertura > 0).fillna(prev_close).fillna(precos)
        abertura = abertura.where(precos.notna())

        maxima = maxima.reindex(index=precos.index, columns=precos.columns)
        maxima = maxima.where(maxima > 0).fillna(np.maximum(precos, abertura)).where(precos.notna())

        minima = minima.reindex(index=precos.index, columns=precos.columns)
        minima = minima.where(minima > 0).fillna(np.minimum(precos, abertura)).where(precos.notna())

        volume = (
            volume.reindex(index=precos.index, columns=self.tickers)
            .fillna(0.0)
            .where(precos[self.tickers].notna())
        )

        # Escala de subunidades (ex.: GBp -> GBP) aplicada apenas aos preços, nunca ao volume
        escala = pd.Series({c: self.escala_de.get(c, 1.0) for c in precos.columns})
        precos = precos * escala
        abertura = abertura * escala
        maxima = maxima * escala
        minima = minima * escala

        bench_cols = [b for b in benchmarks if b in precos.columns]
        nat_p = precos[self.tickers]
        nat_a = abertura[self.tickers]
        nat_max = maxima[self.tickers]
        nat_min = minima[self.tickers]
        nat_b = precos[bench_cols]

        moedas = {self.moeda_de[t] for t in self.tickers}
        if self.moeda_base == "auto":
            base = ("BRL" if "BRL" in moedas else "USD") if len(moedas) > 1 else "local"
        else:
            base = self.moeda_base

        tickers_ok, bench_ok = list(self.tickers), list(bench_cols)
        precos_base = nat_p.copy()
        abertura_base = nat_a.copy()
        maxima_base = nat_max.copy()
        minima_base = nat_min.copy()
        bench_base = nat_b.copy()
        usd_c: dict[str, pd.Series] = {}

        if base != "local" and {self.moeda_de[c] for c in tickers_ok + bench_ok} - {base}:
            try:
                usadas = {self.moeda_de[c] for c in tickers_ok + bench_ok} | {base}
                data_max_p = precos.index.max() if not precos.empty else None
                usd_c, usd_a, falhas = self._obter_cambios_brutos(
                    usadas,
                    captura_utc=self.captura_precos_utc,
                    data_max_precos=data_max_p,
                )
                self.cambios_usd = dict(usd_c)
                self.cambios_usd_abertura = dict(usd_a)
                if base in falhas:
                    raise ValueError(f"sem câmbio para a moeda base {base}")
                sem_cambio = [t for t in tickers_ok if self.moeda_de[t] in falhas]
                if sem_cambio:
                    logger.warning(
                        "Sem câmbio para %s: excluídos %s.",
                        sorted({self.moeda_de[t] for t in sem_cambio}),
                        ", ".join(sem_cambio),
                    )
                novos_t = [t for t in tickers_ok if t not in sem_cambio]
                if not novos_t:
                    raise ValueError("nenhum ativo com câmbio disponível")
                novos_b = [b for b in bench_ok if self.moeda_de[b] not in falhas]
                precos_base = converter_moeda(nat_p[novos_t], self.moeda_de, usd_c, base)
                abertura_base = converter_moeda(nat_a[novos_t], self.moeda_de, usd_a, base)
                maxima_base = converter_moeda(nat_max[novos_t], self.moeda_de, usd_c, base)
                minima_base = converter_moeda(nat_min[novos_t], self.moeda_de, usd_c, base)
                bench_base = converter_moeda(nat_b[novos_b], self.moeda_de, usd_c, base)
                tickers_ok, bench_ok = novos_t, novos_b
                logger.info("   Câmbio aplicado (via USD): retornos, risco e Market Cap em %s.", base)
            except Exception as exc:
                logger.warning("Não foi possível converter para %s (%s). Seguindo sem conversão.", base, exc)
                base = "local"

        self.moeda_efetiva = base
        if base == "local" and len({self.moeda_de[t] for t in tickers_ok}) > 1:
            logger.warning(
                "Carteira com moedas diferentes e SEM conversão: retornos em moedas distintas não são comparáveis."
            )

        self.tickers = tickers_ok
        self.precos_nativos = nat_p[tickers_ok]
        self.abertura_nativa = nat_a[tickers_ok]
        self.maxima_nativa = nat_max[tickers_ok]
        self.minima_nativa = nat_min[tickers_ok]
        self.dados_precos = precos_base
        self.dados_abertura = abertura_base
        self.dados_maxima = maxima_base
        self.dados_minima = minima_base
        self.dados_volume = volume[tickers_ok]
        self.precos_benchmarks = bench_base
        ret_cols = {
            c: self.dados_precos[c].dropna().pct_change().reindex(self.dados_precos.index)
            for c in self.dados_precos.columns
        }
        self.retornos = pd.DataFrame(ret_cols, index=self.dados_precos.index).iloc[1:].dropna(how="all")

        logger.info("Montando dados fundamentalistas...")
        fundamentos = {}
        for ticker in self.tickers:
            info = self._infos.get(ticker, {})
            roe = self._num(info.get("returnOnEquity"))
            mcap_orig = self._num(info.get("marketCap"))
            moeda_mcap_raw = info.get("financialCurrency") or info.get("currency") or self.moeda_de[ticker]
            moeda_mcap, _ = normalizar_moeda(moeda_mcap_raw)
            fator_mcap = 1.0
            if self.moeda_efetiva != "local" and moeda_mcap != self.moeda_efetiva and not np.isnan(mcap_orig):
                if moeda_mcap in usd_c or moeda_mcap == "USD":
                    serie_fator = fator_cambio(moeda_mcap, self.moeda_efetiva, usd_c, self.dados_precos.index).dropna()
                    if not serie_fator.empty:
                        fator_mcap = float(serie_fator.iloc[-1])
                elif self.moeda_de[ticker] in usd_c or self.moeda_de[ticker] == "USD":
                    serie_fator = fator_cambio(
                        self.moeda_de[ticker], self.moeda_efetiva, usd_c, self.dados_precos.index
                    ).dropna()
                    if not serie_fator.empty:
                        fator_mcap = float(serie_fator.iloc[-1])

            vol_info = self._num(info.get("averageVolume", info.get("volume")))
            if np.isnan(vol_info) and ticker in self.dados_volume.columns:
                vol_serie = self.dados_volume[ticker].replace(0, np.nan).dropna()
                if not vol_serie.empty:
                    vol_info = float(vol_serie.tail(20).mean())

            fundamentos[ticker] = {
                "Moeda_Orig": self.moeda_de[ticker],
                "Volume_Medio": vol_info,
                "Market_Cap_Bi": (mcap_orig * fator_mcap) / 1e9 if not np.isnan(mcap_orig) else np.nan,
                "PE": self._num(info.get("trailingPE", info.get("forwardPE"))),
                "PB": self._num(info.get("priceToBook")),
                "ROE_%": roe * 100.0 if not np.isnan(roe) else np.nan,
            }
        self.dados_fundamentos = pd.DataFrame.from_dict(fundamentos, orient="index")

        logger.info("Obtendo taxas livres de risco...")
        self.obter_taxas_livres()

    # ------------------------------------------------------------------
    # Indicadores técnicos e estatísticos
    # ------------------------------------------------------------------
    @staticmethod
    def calcular_rsi(precos: pd.Series, janela: int = 14) -> pd.Series:
        """RSI de Wilder (0 a 100). Série só de alta -> 100; série constante -> NaN sem erro."""
        delta = precos.diff()
        ganho = delta.clip(lower=0)
        perda = -delta.clip(upper=0)
        media_ganho = ganho.ewm(alpha=1.0 / janela, min_periods=janela, adjust=False).mean()
        media_perda = perda.ewm(alpha=1.0 / janela, min_periods=janela, adjust=False).mean()
        rs = media_ganho / media_perda.replace(0, np.nan)
        rsi = 100.0 - 100.0 / (1.0 + rs)
        return rsi.where(~((media_perda == 0) & (media_ganho > 0)), 100.0)

    @staticmethod
    def calcular_atr(
        maxima: pd.Series,
        minima: pd.Series,
        fechamento: pd.Series,
        janela: int = 14,
    ) -> pd.Series:
        """Average True Range (ATR de Wilder) na unidade de preço fornecida."""
        fech_ant = fechamento.shift(1)
        tr = pd.concat(
            [
                maxima - minima,
                (maxima - fech_ant).abs(),
                (minima - fech_ant).abs(),
            ],
            axis=1,
            sort=True,
        ).max(axis=1)
        return tr.ewm(alpha=1.0 / janela, min_periods=janela, adjust=False).mean()

    @staticmethod
    def calcular_drawdown(precos: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        """Série de drawdown (fração negativa) a partir dos preços."""
        return precos / precos.cummax() - 1.0

    def _retorno_e_cagr(self, precos: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        total, cagr = {}, {}
        for t in precos.columns:
            s = precos[t].dropna()
            if len(s) < 2:
                total[t] = cagr[t] = np.nan
                continue
            total[t] = s.iloc[-1] / s.iloc[0] - 1.0
            anos = (s.index[-1] - s.index[0]).days / 365.25
            cagr[t] = (1.0 + total[t]) ** (1.0 / anos) - 1.0 if anos > 0 and total[t] > -1.0 else np.nan
        return pd.Series(total), pd.Series(cagr)

    def _betas(self, retornos_ativos: pd.DataFrame) -> pd.Series:
        betas = {}
        ret_bench_cols = {
            b: self.precos_benchmarks[b].dropna().pct_change().reindex(self.precos_benchmarks.index)
            for b in self.precos_benchmarks.columns
        }
        retornos_bench = pd.DataFrame(ret_bench_cols, index=self.precos_benchmarks.index)
        for t in retornos_ativos.columns:
            b = self.benchmark_de(t)
            if b not in retornos_bench.columns or b == t:
                betas[t] = np.nan
                continue
            serie_a = retornos_ativos[t]
            serie_b = retornos_bench[b].reindex(serie_a.index)
            par = pd.DataFrame({"a": serie_a, "b": serie_b}).dropna()
            var_b = par["b"].var() if len(par) >= 10 else np.nan
            betas[t] = par["a"].cov(par["b"]) / var_b if (len(par) >= 10 and var_b and var_b > 0) else np.nan
        return pd.Series(betas)

    def _tendencia(self, precos: pd.DataFrame) -> pd.Series:
        resultado = {}
        for t in precos.columns:
            s = precos[t].dropna()
            curta = s.rolling(self.sma_curta).mean().iloc[-1] if len(s) else np.nan
            longa = s.rolling(self.sma_longa).mean().iloc[-1] if len(s) else np.nan
            if np.isnan(longa) or np.isnan(curta):
                resultado[t] = "N/D (poucos dados)"
            elif s.iloc[-1] > longa and curta > longa:
                resultado[t] = "Alta"
            elif s.iloc[-1] < longa and curta < longa:
                resultado[t] = "Baixa"
            else:
                resultado[t] = "Indefinida"
        return pd.Series(resultado)

    @staticmethod
    def _sinal_rsi(valor: float) -> str:
        if np.isnan(valor):
            return "N/D"
        if valor >= 70:
            return "Sobrecomprado"
        if valor <= 30:
            return "Sobrevendido"
        return "Neutro"

    def processar_screener(self) -> pd.DataFrame:
        """Calcula todas as métricas e monta a tabela do screener ordenada por Sharpe."""
        precos = self.dados_precos
        nativos = self.precos_nativos
        r = self.retornos

        rf_cols: dict[str, pd.Series] = {}
        for col in r.columns:
            if col in self.taxas_livres.columns:
                idx_col = precos[col].dropna().index
                rf_cols[col] = compoe_rf_no_indice(self.taxas_livres[col], idx_col).reindex(r.index)
            else:
                rf_cols[col] = pd.Series(0.0, index=r.index, dtype=float)
        rf = pd.DataFrame(rf_cols, index=r.index)
        excesso = r - rf
        desvio = excesso.std().where(lambda x: x > 1e-12, np.nan)
        sharpe = excesso.mean() / desvio * np.sqrt(self.fator)

        desvio_negativo = np.sqrt((excesso.clip(upper=0) ** 2).mean()).where(lambda x: x > 1e-12, np.nan)
        sortino = excesso.mean() / desvio_negativo * np.sqrt(self.fator)

        volatilidade = r.std() * np.sqrt(self.fator)
        max_dd = self.calcular_drawdown(precos).min()
        retorno_total, cagr = self._retorno_e_cagr(precos)
        beta = self._betas(r)

        rsi_atual = pd.Series(
            {
                t: self.calcular_rsi(nativos[t].dropna(), self.rsi_janela).iloc[-1]
                if nativos[t].dropna().size > self.rsi_janela
                else np.nan
                for t in nativos.columns
            }
        )

        atr_pct = pd.Series(index=nativos.columns, dtype=float)
        if not self.maxima_nativa.empty and not self.minima_nativa.empty:
            for t in nativos.columns:
                c_s = nativos[t].dropna()
                if c_s.size >= self.rsi_janela and t in self.maxima_nativa.columns and t in self.minima_nativa.columns:
                    h_s = self.maxima_nativa[t].reindex(c_s.index)
                    l_s = self.minima_nativa[t].reindex(c_s.index)
                    atr_val = self.calcular_atr(h_s, l_s, c_s, self.rsi_janela).iloc[-1]
                    atr_pct[t] = (atr_val / c_s.iloc[-1]) * 100.0 if c_s.iloc[-1] > 0 else np.nan
                else:
                    atr_pct[t] = np.nan

        base = pd.DataFrame(
            {
                "Retorno_Periodo_%": retorno_total * 100.0,
                "CAGR_%": cagr * 100.0,
                "Volatilidade_%": volatilidade * 100.0,
                "Sharpe": sharpe,
                "Sortino": sortino,
                "Max_Drawdown_%": max_dd * 100.0,
                "Beta": beta,
                "RSI": rsi_atual,
                "Sinal_RSI": rsi_atual.map(self._sinal_rsi),
                "ATR_%": atr_pct,
                "Tendencia": self._tendencia(nativos),
            }
        )

        self.screener = (
            base.join(self.dados_fundamentos)
            .sort_values(by="Sharpe", ascending=False)
            .round(2)
        )

        if len(r) < 52 and self.intervalo == "1wk":
            logger.warning("Menos de 1 ano de dados semanais: Sharpe, Sortino e Beta ficam pouco confiáveis.")

        return self.screener
