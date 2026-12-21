"""Camada de acesso a dados externos (yfinance e sessão HTTP resiliente)."""

from __future__ import annotations

import logging
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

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


def tornar_naive(df: pd.DataFrame) -> pd.DataFrame:
    """Remove fuso horário do índice (evita erro ao misturar bolsas de países diferentes)."""
    if df.empty:
        return df.copy()
    copia = df.copy()
    copia.index = pd.DatetimeIndex(pd.to_datetime(copia.index)).tz_localize(None)
    return copia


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
