"""Camada de acesso a dados externos (yfinance e sessão HTTP resiliente)."""

from __future__ import annotations

import logging
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from financas.cache import normalizar_indice_temporal

logger = logging.getLogger(__name__)

_SESSAO_HTTP: requests.Session | None = None


def sessao_http() -> requests.Session:
    """Retorna sessão HTTP rápida (sem retentativas em ReadTimeout para não travar em bloqueios de IP)."""
    global _SESSAO_HTTP
    if _SESSAO_HTTP is None:
        s = requests.Session()
        s.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                ),
                "Accept": "text/csv,text/plain,application/json,*/*;q=0.8",
            }
        )
        retry = Retry(
            total=2,
            connect=1,
            read=0,
            backoff_factor=0.3,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _SESSAO_HTTP = s
    return _SESSAO_HTTP


def extrair_campo(brutos: pd.DataFrame, campo: str, simbolos: list[str]) -> pd.DataFrame:
    """Extrai 'Close', 'Open'... do download do yfinance, sempre como DataFrame."""
    if brutos is None or brutos.empty or campo not in brutos:
        return pd.DataFrame()
    dados = brutos[campo]
    if isinstance(dados, pd.Series):
        dados = dados.to_frame(simbolos[0])
    return dados


def _agora_utc() -> datetime:
    """Retorna o instante atual em UTC (isolado para facilitar testes determinísticos)."""
    return datetime.now(timezone.utc)


def descartar_barra_em_aberto(
    df: pd.DataFrame,
    *,
    intervalo: str,
    agora_utc: datetime | None = None,
) -> pd.DataFrame:
    """Descarta barras diárias (`1d`) do dia corrente (pregão ainda potencialmente aberto)."""
    if df is None or df.empty:
        return df
    if str(intervalo).strip().lower() != "1d":
        return df

    agora = agora_utc if agora_utc is not None else _agora_utc()
    if agora.tzinfo is None:
        agora = agora.replace(tzinfo=timezone.utc)
    else:
        agora = agora.astimezone(timezone.utc)
    hoje_utc = pd.Timestamp(agora.date())

    dt_idx = pd.DatetimeIndex(df.index)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_convert("UTC").tz_localize(None)
    datas = dt_idx.normalize()

    mask_fechadas = datas < hoje_utc
    if not bool(mask_fechadas.all()):
        n_desc = int((~mask_fechadas).sum())
        logger.info(
            "Descartando %d barra(s) diária(s) ainda em aberto no dia corrente (%s UTC).",
            n_desc,
            hoje_utc.date(),
        )
        return df.loc[mask_fechadas].copy()
    return df


def tornar_naive(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza o índice temporal para UTC naive, removendo NaT/duplicatas e ordenando."""
    if df.empty:
        return df.copy()
    return normalizar_indice_temporal(df)


def baixar_precos_yahoo(
    simbolos: list[str] | str,
    *,
    period: str | None = None,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1wk",
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Encapsula `yf.download` filtrando apenas FutureWarnings conhecidos do yfinance."""
    import yfinance as yf

    kwargs = {"interval": interval, "progress": False, "auto_adjust": auto_adjust}
    if period is not None:
        kwargs["period"] = period
    if start is not None:
        kwargs["start"] = start
    if end is not None:
        kwargs["end"] = end

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")
        return yf.download(simbolos, **kwargs)


def buscar_info_ticker(ticker: str) -> dict:
    """Obtém o dicionário `info` do Yahoo Finance para um ticker, devolvendo {} em falha."""
    import yfinance as yf

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")
            return yf.Ticker(ticker).info or {}
    except Exception as exc:
        logger.debug("Falha ao buscar info de %s: %s", ticker, exc)
        return {}


def buscar_infos_paralelo(tickers: list[str], max_workers: int = 8) -> dict[str, dict]:
    """Busca metadados (`info`) de vários tickers em paralelo."""
    workers = min(max_workers, max(1, len(tickers)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return dict(zip(tickers, executor.map(buscar_info_ticker, tickers)))
