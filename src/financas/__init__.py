"""Pacote `financas`: screener quantitativo multi-mercado e motor de backtest."""

from financas import graficos
from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester
from financas.cache import CacheDados, gerar_chave_cache
from financas.config import (
    ConfigAnalise,
    ConfigBacktest,
    ConfigWalkForward,
    carregar_config_yaml,
    configurar_logging,
)
from financas.diagnostico import diagnosticar_fontes
from financas.estatistica import bootstrap_sharpe
from financas.mercados import listar_mercados
from financas.walkforward import (
    JanelaWalkForward,
    ResultadoWalkForward,
    ValidadorWalkForward,
    gerar_janelas_walkforward,
)

__version__ = "4.2.0"

__all__ = [
    "AnalistaQuantitativo",
    "Backtester",
    "CacheDados",
    "ConfigAnalise",
    "ConfigBacktest",
    "ConfigWalkForward",
    "JanelaWalkForward",
    "ResultadoWalkForward",
    "ValidadorWalkForward",
    "bootstrap_sharpe",
    "carregar_config_yaml",
    "configurar_logging",
    "diagnosticar_fontes",
    "gerar_chave_cache",
    "gerar_janelas_walkforward",
    "graficos",
    "listar_mercados",
    "__version__",
]

