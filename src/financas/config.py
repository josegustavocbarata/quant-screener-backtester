"""Configuração estruturada (dataclasses + YAML opcional) e logging do pacote."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from financas.mercados import FATORES, MOEDAS_SUPORTADAS

ESTRATEGIAS_VALIDAS = ("sma", "rsi", "sma_rsi")
EXECUCOES_VALIDAS = ("abertura", "fechamento")


def configurar_logging(nivel: int = logging.INFO) -> None:
    """Configura o logger do pacote `financas` sem afetar outros loggers globais."""
    logger = logging.getLogger("financas")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(nivel)


@dataclass
class ConfigAnalise:
    """Parâmetros validados para `AnalistaQuantitativo`."""

    tickers: list[str]
    periodo: str = "3y"
    intervalo: str = "1wk"
    rsi_janela: int = 14
    moeda_base: str = "auto"
    moedas: dict[str, str] = field(default_factory=dict)
    taxas_livres_manuais: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tickers:
            raise ValueError("Informe ao menos um ticker em `tickers`.")
        self.tickers = list(dict.fromkeys(str(t).strip().upper() for t in self.tickers if str(t).strip()))
        if not self.tickers:
            raise ValueError("A lista de tickers não pode ficar vazia após limpeza.")

        if self.intervalo not in FATORES:
            raise ValueError(f"Intervalo inválido '{self.intervalo}'. Use um destes: {list(FATORES)}")

        if self.rsi_janela < 2:
            raise ValueError("`rsi_janela` deve ser >= 2.")

        mb = str(self.moeda_base).strip()
        if mb.lower() in ("auto", "local"):
            self.moeda_base = mb.lower()
        elif mb.upper() in MOEDAS_SUPORTADAS:
            self.moeda_base = mb.upper()
        else:
            raise ValueError(
                f"moeda_base deve ser 'auto', 'local' ou uma de: {sorted(MOEDAS_SUPORTADAS)}"
            )

        self.moedas = {k.strip().upper(): v for k, v in self.moedas.items()}
        self.taxas_livres_manuais = {
            k.strip().upper(): float(v) for k, v in self.taxas_livres_manuais.items()
        }


@dataclass
class ConfigBacktest:
    """Parâmetros validados para `Backtester`."""

    estrategia: str = "sma_rsi"
    custo: float = 0.001
    sma_curta: int | None = None
    sma_longa: int | None = None
    rsi_entrada: float | None = None
    rsi_saida: float | None = None
    caixa_rende_rf: bool = True
    execucao: str = "abertura"
    stop_loss: float | None = None
    trailing_stop: float | None = None
    atr_mult: float | None = None
    atr_janela: int = 14
    slippage_base: float = 0.0
    impacto_volume: float = 0.0
    capital_inicial: float = 100_000.0
    aliquota_ir: float = 0.0
    isencao_mensal_ir: float = 0.0

    def __post_init__(self) -> None:
        self.estrategia = str(self.estrategia).strip().lower()
        if self.estrategia not in ESTRATEGIAS_VALIDAS:
            raise ValueError(f"estrategia deve ser uma de: {ESTRATEGIAS_VALIDAS}")
        if self.execucao not in EXECUCOES_VALIDAS:
            raise ValueError(f"execucao deve ser uma de: {EXECUCOES_VALIDAS}")
        if self.custo < 0:
            raise ValueError("`custo` não pode ser negativo.")
        if self.sma_curta is not None and self.sma_curta < 1:
            raise ValueError("`sma_curta` deve ser >= 1.")
        if self.sma_longa is not None and self.sma_longa < 2:
            raise ValueError("`sma_longa` deve ser >= 2.")
        if (
            self.sma_curta is not None
            and self.sma_longa is not None
            and self.sma_curta >= self.sma_longa
        ):
            raise ValueError("`sma_curta` deve ser menor que `sma_longa`.")
        if self.stop_loss is not None and not (0.0 < self.stop_loss < 1.0):
            raise ValueError("`stop_loss` deve satisfazer 0 < stop_loss < 1.")
        if self.trailing_stop is not None and not (0.0 < self.trailing_stop < 1.0):
            raise ValueError("`trailing_stop` deve satisfazer 0 < trailing_stop < 1.")
        if self.atr_mult is not None and not (self.atr_mult > 0.0):
            raise ValueError("`atr_mult` deve ser > 0.")
        if self.atr_janela < 2:
            raise ValueError("`atr_janela` deve ser >= 2.")
        if not (self.slippage_base >= 0.0):
            raise ValueError("`slippage_base` deve ser >= 0.")
        if not (self.impacto_volume >= 0.0):
            raise ValueError("`impacto_volume` deve ser >= 0.")
        if not (self.capital_inicial > 0.0):
            raise ValueError("`capital_inicial` deve ser > 0.")
        if not (0.0 <= self.aliquota_ir < 1.0):
            raise ValueError("`aliquota_ir` deve satisfazer 0 <= aliquota_ir < 1.")
        if not (self.isencao_mensal_ir >= 0.0):
            raise ValueError("`isencao_mensal_ir` deve ser >= 0.")


def carregar_config_yaml(caminho: str | Path) -> tuple[ConfigAnalise, ConfigBacktest]:
    """Carrega `ConfigAnalise` e `ConfigBacktest` a partir de um arquivo YAML."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "Para carregar arquivos YAML, instale PyYAML (`pip install pyyaml`)."
        ) from exc

    dados: dict[str, Any] = yaml.safe_load(Path(caminho).read_text(encoding="utf-8")) or {}
    cfg_analise = ConfigAnalise(**dados.get("analise", {}))
    cfg_backtest = ConfigBacktest(**dados.get("backtest", {}))
    return cfg_analise, cfg_backtest
