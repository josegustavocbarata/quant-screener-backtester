"""Pacote `financas`: screener quantitativo multi-mercado e motor de backtest."""

from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester
from financas.config import (
    ConfigAnalise,
    ConfigBacktest,
    carregar_config_yaml,
    configurar_logging,
)
from financas.diagnostico import diagnosticar_fontes
from financas.estatistica import bootstrap_sharpe
from financas.mercados import listar_mercados

__version__ = "4.0.0"

__all__ = [
    "AnalistaQuantitativo",
    "Backtester",
    "ConfigAnalise",
    "ConfigBacktest",
    "bootstrap_sharpe",
    "carregar_config_yaml",
    "configurar_logging",
    "diagnosticar_fontes",
    "listar_mercados",
    "__version__",
]

