"""Configuração estruturada (dataclasses + YAML opcional) e logging do pacote."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from financas.mercados import FATORES, MOEDAS_SUPORTADAS

ESTRATEGIAS_VALIDAS = ("sma", "rsi", "sma_rsi")
EXECUCOES_VALIDAS = ("abertura", "fechamento")
MODOS_WALKFORWARD_VALIDOS = ("rolling", "anchored")
CRITERIOS_WALKFORWARD_VALIDOS = ("sharpe", "retorno_total", "calmar", "sortino")
PARAMETROS_GRADE_WALKFORWARD = (
    "sma_curta",
    "sma_longa",
    "rsi_entrada",
    "rsi_saida",
    "stop_loss",
    "trailing_stop",
    "atr_mult",
    "atr_janela",
)
_RE_PERIODO = re.compile(r"^(?:[1-9]\d*(?:d|wk|mo|y)|ytd|max)$")


def _validar_float_finito(valor: Any, nome: str) -> float:
    if isinstance(valor, bool):
        raise ValueError(f"`{nome}` deve ser um número finito.")
    try:
        num = float(valor)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"`{nome}` deve ser um número finito.") from exc
    if not math.isfinite(num):
        raise ValueError(f"`{nome}` deve ser finito (não NaN/Inf).")
    return num


def _validar_int_minimo(valor: Any, nome: str, minimo: int) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < minimo:
        raise ValueError(f"`{nome}` deve ser um inteiro >= {minimo}.")
    return valor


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
    usar_cache: bool = True
    forcar_atualizacao: bool = False
    cache_ttl_horas: float = 24.0
    cache_dir: str | Path | None = None

    def __post_init__(self) -> None:
        if isinstance(self.tickers, (str, bytes)):
            raise ValueError("`tickers` deve ser uma coleção de strings (ex.: ['AAPL']), não uma string única.")
        if not self.tickers:
            raise ValueError("Informe ao menos um ticker em `tickers`.")
        tickers_limpos: list[str] = []
        for t in self.tickers:
            if t is None or not isinstance(t, str):
                raise ValueError("Todos os elementos de `tickers` devem ser strings válidas.")
            norm = t.strip().upper()
            if norm:
                tickers_limpos.append(norm)
        self.tickers = list(dict.fromkeys(tickers_limpos))
        if not self.tickers:
            raise ValueError("A lista de tickers não pode ficar vazia após limpeza.")

        if not isinstance(self.periodo, str) or not self.periodo.strip():
            raise ValueError("`periodo` deve ser uma string válida (ex.: '1y', '3y', '5y', 'ytd', 'max').")
        self.periodo = self.periodo.strip().lower()
        if not _RE_PERIODO.match(self.periodo):
            raise ValueError(
                f"Período inválido '{self.periodo}'. Use formatos como '1y', '3y', '6mo', 'ytd' ou 'max'."
            )

        if not isinstance(self.intervalo, str):
            raise ValueError(f"Intervalo inválido '{self.intervalo}'. Use um destes: {list(FATORES)}")
        self.intervalo = self.intervalo.strip().lower()
        if self.intervalo not in FATORES:
            raise ValueError(f"Intervalo inválido '{self.intervalo}'. Use um destes: {list(FATORES)}")

        self.rsi_janela = _validar_int_minimo(self.rsi_janela, "rsi_janela", 2)

        mb = str(self.moeda_base).strip()
        if mb.lower() in ("auto", "local"):
            self.moeda_base = mb.lower()
        elif mb.upper() in MOEDAS_SUPORTADAS:
            self.moeda_base = mb.upper()
        else:
            raise ValueError(
                f"moeda_base deve ser 'auto', 'local' ou uma de: {sorted(MOEDAS_SUPORTADAS)}"
            )

        self.moedas = {str(k).strip().upper(): str(v).strip() for k, v in self.moedas.items()}
        taxas_validas: dict[str, float] = {}
        for k, v in self.taxas_livres_manuais.items():
            taxa = _validar_float_finito(v, f"taxas_livres_manuais[{k!r}]")
            if taxa <= -100.0:
                raise ValueError("`taxas_livres_manuais` deve informar taxas > -100% a.a.")
            taxas_validas[str(k).strip().upper()] = taxa
        self.taxas_livres_manuais = taxas_validas

        self.usar_cache = bool(self.usar_cache)
        self.forcar_atualizacao = bool(self.forcar_atualizacao)
        self.cache_ttl_horas = _validar_float_finito(self.cache_ttl_horas, "cache_ttl_horas")
        if self.cache_ttl_horas < 0.0:
            raise ValueError("`cache_ttl_horas` deve ser >= 0.")
        if self.cache_dir is not None and not str(self.cache_dir).strip():
            self.cache_dir = None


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
    penalidade_sem_volume: float = 0.01

    def __post_init__(self) -> None:
        self.estrategia = str(self.estrategia).strip().lower()
        if self.estrategia not in ESTRATEGIAS_VALIDAS:
            raise ValueError(f"estrategia deve ser uma de: {ESTRATEGIAS_VALIDAS}")
        self.execucao = str(self.execucao).strip().lower()
        if self.execucao not in EXECUCOES_VALIDAS:
            raise ValueError(f"execucao deve ser uma de: {EXECUCOES_VALIDAS}")

        self.custo = _validar_float_finito(self.custo, "custo")
        if not (0.0 <= self.custo < 1.0):
            raise ValueError("`custo` deve satisfazer 0 <= custo < 1.")

        if self.sma_curta is not None:
            self.sma_curta = _validar_int_minimo(self.sma_curta, "sma_curta", 1)
        if self.sma_longa is not None:
            self.sma_longa = _validar_int_minimo(self.sma_longa, "sma_longa", 2)
        if (
            self.sma_curta is not None
            and self.sma_longa is not None
            and self.sma_curta >= self.sma_longa
        ):
            raise ValueError("`sma_curta` deve ser menor que `sma_longa`.")

        if self.rsi_entrada is not None:
            self.rsi_entrada = _validar_float_finito(self.rsi_entrada, "rsi_entrada")
            if not (0.0 < self.rsi_entrada < 100.0):
                raise ValueError("`rsi_entrada` deve satisfazer 0 < rsi_entrada < 100.")
        if self.rsi_saida is not None:
            self.rsi_saida = _validar_float_finito(self.rsi_saida, "rsi_saida")
            if not (0.0 < self.rsi_saida < 100.0):
                raise ValueError("`rsi_saida` deve satisfazer 0 < rsi_saida < 100.")
        if (
            self.rsi_entrada is not None
            and self.rsi_saida is not None
            and self.rsi_entrada >= self.rsi_saida
        ):
            raise ValueError("`rsi_entrada` deve ser menor que `rsi_saida`.")

        if self.stop_loss is not None:
            self.stop_loss = _validar_float_finito(self.stop_loss, "stop_loss")
            if not (0.0 < self.stop_loss < 1.0):
                raise ValueError("`stop_loss` deve satisfazer 0 < stop_loss < 1.")
        if self.trailing_stop is not None:
            self.trailing_stop = _validar_float_finito(self.trailing_stop, "trailing_stop")
            if not (0.0 < self.trailing_stop < 1.0):
                raise ValueError("`trailing_stop` deve satisfazer 0 < trailing_stop < 1.")
        if self.atr_mult is not None:
            self.atr_mult = _validar_float_finito(self.atr_mult, "atr_mult")
            if not (self.atr_mult > 0.0):
                raise ValueError("`atr_mult` deve ser > 0.")

        self.atr_janela = _validar_int_minimo(self.atr_janela, "atr_janela", 2)

        self.slippage_base = _validar_float_finito(self.slippage_base, "slippage_base")
        if not (0.0 <= self.slippage_base < 1.0):
            raise ValueError("`slippage_base` deve satisfazer 0 <= slippage_base < 1.")
        if self.custo + self.slippage_base >= 1.0:
            raise ValueError("`custo + slippage_base` deve ser < 1.")

        self.impacto_volume = _validar_float_finito(self.impacto_volume, "impacto_volume")
        if self.impacto_volume < 0.0:
            raise ValueError("`impacto_volume` deve ser >= 0.")

        self.capital_inicial = _validar_float_finito(self.capital_inicial, "capital_inicial")
        if not (self.capital_inicial > 0.0):
            raise ValueError("`capital_inicial` deve ser > 0.")

        self.aliquota_ir = _validar_float_finito(self.aliquota_ir, "aliquota_ir")
        if not (0.0 <= self.aliquota_ir < 1.0):
            raise ValueError("`aliquota_ir` deve satisfazer 0 <= aliquota_ir < 1.")

        self.isencao_mensal_ir = _validar_float_finito(self.isencao_mensal_ir, "isencao_mensal_ir")
        if self.isencao_mensal_ir < 0.0:
            raise ValueError("`isencao_mensal_ir` deve ser >= 0.")

        self.penalidade_sem_volume = _validar_float_finito(
            self.penalidade_sem_volume, "penalidade_sem_volume"
        )
        if not (0.0 <= self.penalidade_sem_volume < 1.0):
            raise ValueError("`penalidade_sem_volume` deve satisfazer 0 <= penalidade_sem_volume < 1.")


@dataclass
class ConfigWalkForward:
    """Parâmetros validados para validação walk-forward out-of-sample."""

    modo: str = "rolling"
    janela_treino: int = 52
    janela_teste: int = 13
    passo: int | None = None
    grade_parametros: dict[str, Sequence[Any]] | Sequence[dict[str, Any]] | None = None
    criterio_selecao: str = "sharpe"
    min_trades_treino: int = 1
    n_amostras_bootstrap: int = 1000
    tamanho_bloco_bootstrap: int | None = None
    seed_bootstrap: int | None = 42

    def __post_init__(self) -> None:
        if not isinstance(self.modo, str):
            raise ValueError(f"`modo` deve ser um de: {MODOS_WALKFORWARD_VALIDOS}")
        self.modo = self.modo.strip().lower()
        if self.modo not in MODOS_WALKFORWARD_VALIDOS:
            raise ValueError(f"`modo` deve ser um de: {MODOS_WALKFORWARD_VALIDOS}")

        self.janela_treino = _validar_int_minimo(self.janela_treino, "janela_treino", 2)
        self.janela_teste = _validar_int_minimo(self.janela_teste, "janela_teste", 1)

        if self.passo is None:
            self.passo = self.janela_teste
        else:
            self.passo = _validar_int_minimo(self.passo, "passo", 1)
            if self.passo > self.janela_teste:
                raise ValueError(
                    f"`passo` ({self.passo}) não pode ser maior que `janela_teste` ({self.janela_teste}), "
                    "pois criaria lacunas temporais sem cobertura na curva OOS."
                )

        if not isinstance(self.criterio_selecao, str):
            raise ValueError(f"`criterio_selecao` deve ser um de: {CRITERIOS_WALKFORWARD_VALIDOS}")
        self.criterio_selecao = self.criterio_selecao.strip().lower()
        if self.criterio_selecao not in CRITERIOS_WALKFORWARD_VALIDOS:
            raise ValueError(f"`criterio_selecao` deve ser um de: {CRITERIOS_WALKFORWARD_VALIDOS}")

        self.min_trades_treino = _validar_int_minimo(self.min_trades_treino, "min_trades_treino", 0)
        self.n_amostras_bootstrap = _validar_int_minimo(
            self.n_amostras_bootstrap,
            "n_amostras_bootstrap",
            1,
        )
        if self.tamanho_bloco_bootstrap is not None:
            self.tamanho_bloco_bootstrap = _validar_int_minimo(
                self.tamanho_bloco_bootstrap,
                "tamanho_bloco_bootstrap",
                1,
            )
        if self.seed_bootstrap is not None:
            if isinstance(self.seed_bootstrap, bool) or not isinstance(self.seed_bootstrap, int):
                raise ValueError("`seed_bootstrap` deve ser um inteiro ou None.")

        if self.grade_parametros is not None:
            self.grade_parametros = self._validar_grade(self.grade_parametros)

    @staticmethod
    def _validar_grade(
        grade: dict[str, Sequence[Any]] | Sequence[dict[str, Any]],
    ) -> dict[str, list[Any]] | list[dict[str, Any]]:
        if isinstance(grade, dict):
            if not grade:
                raise ValueError("`grade_parametros` não pode ser vazia.")
            grade_norm: dict[str, list[Any]] = {}
            for chave, valores in grade.items():
                if not isinstance(chave, str) or chave not in PARAMETROS_GRADE_WALKFORWARD:
                    raise ValueError(
                        f"Parâmetro '{chave}' não permitido em `grade_parametros`. "
                        f"Permitidos: {PARAMETROS_GRADE_WALKFORWARD}"
                    )
                if isinstance(valores, (str, bytes)) or not isinstance(valores, Sequence):
                    raise ValueError(
                        f"Os valores de `{chave}` em `grade_parametros` devem ser uma sequência não vazia."
                    )
                lista_vals = list(valores)
                if not lista_vals:
                    raise ValueError(f"A sequência de valores de `{chave}` em `grade_parametros` não pode ser vazia.")
                grade_norm[chave] = lista_vals
            return grade_norm

        if isinstance(grade, Sequence) and not isinstance(grade, (str, bytes)):
            if not grade:
                raise ValueError("`grade_parametros` não pode ser vazia.")
            combos_norm: list[dict[str, Any]] = []
            for item in grade:
                if not isinstance(item, dict) or not item:
                    raise ValueError("Cada elemento de `grade_parametros` deve ser um dicionário não vazio.")
                for chave in item:
                    if not isinstance(chave, str) or chave not in PARAMETROS_GRADE_WALKFORWARD:
                        raise ValueError(
                            f"Parâmetro '{chave}' não permitido em `grade_parametros`. "
                            f"Permitidos: {PARAMETROS_GRADE_WALKFORWARD}"
                        )
                combos_norm.append({k: item[k] for k in sorted(item)})
            return combos_norm

        raise ValueError(
            "`grade_parametros` deve ser um dicionário {parametro: [valores]} ou uma sequência de dicionários."
        )


def carregar_config_yaml(caminho: str | Path) -> tuple[ConfigAnalise, ConfigBacktest]:
    """Carrega `ConfigAnalise` e `ConfigBacktest` a partir de um arquivo YAML."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "Para carregar arquivos YAML, instale PyYAML (`pip install pyyaml`)."
        ) from exc

    bruto = yaml.safe_load(Path(caminho).read_text(encoding="utf-8"))
    if bruto is None:
        dados: dict[str, Any] = {}
    elif isinstance(bruto, dict):
        dados = bruto
    else:
        raise ValueError("O arquivo YAML deve conter um mapeamento na raiz.")

    sec_analise = dados.get("analise") or {}
    sec_backtest = dados.get("backtest") or {}
    if not isinstance(sec_analise, dict) or not isinstance(sec_backtest, dict):
        raise ValueError("As seções `analise` e `backtest` do YAML devem ser mapeamentos.")
    if "tickers" not in sec_analise:
        raise ValueError("Seção `analise` ausente ou sem `tickers` no arquivo YAML.")

    cfg_analise = ConfigAnalise(**sec_analise)
    cfg_backtest = ConfigBacktest(**sec_backtest)
    return cfg_analise, cfg_backtest
