"""Ferramentas estatísticas para avaliação de significância em séries financeiras."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _validar_rf_sequencia(rf: Any, shape_esperado: tuple[int, ...]) -> np.ndarray:
    """Valida e converte `rf` sequencial para vetor 1D float, rejeitando booleanos e 2D+."""
    if isinstance(rf, pd.Series):
        if pd.api.types.is_bool_dtype(rf.dtype):
            raise ValueError("`rf` não pode conter valores booleanos.")
        rf_bruto = rf.to_numpy(dtype=float)
    elif isinstance(rf, (np.ndarray, pd.Index)):
        if rf.dtype == bool or pd.api.types.is_bool_dtype(rf.dtype):
            raise ValueError("`rf` não pode conter valores booleanos.")
        rf_bruto = np.asarray(rf, dtype=float)
    else:
        valores = list(rf)
        if any(isinstance(v, (bool, np.bool_)) for v in valores):
            raise ValueError("`rf` não pode conter valores booleanos.")
        rf_bruto = np.asarray(valores, dtype=float)

    if rf_bruto.ndim != 1 or rf_bruto.shape != shape_esperado:
        raise ValueError("`rf` deve ser 1D e ter o mesmo tamanho de `retornos`.")
    return np.where(np.isfinite(rf_bruto), rf_bruto, 0.0)


def bootstrap_sharpe(
    retornos: pd.Series | np.ndarray,
    rf: pd.Series | np.ndarray | pd.Index | Sequence[float] | float | None = 0.0,
    fator: int | float = 52,
    n_amostras: int = 1000,
    tamanho_bloco: int | None = None,
    seed: int | None = 42,
) -> dict[str, float | int]:
    """Estima intervalo de confiança e p-valor do índice de Sharpe via Moving Block Bootstrap.

    Usa blocos contíguos sobrepostos (Moving Block Bootstrap) para preservar a
    autocorrelação temporal de curto prazo dos retornos.

    Parâmetros
    ----------
    retornos:
        Série temporal unidimensional (1D) de retornos por barra (fração decimal).
    rf:
        Taxa livre de risco por barra (escalar, `None`, série alinhada ao índice de `retornos`
        ou sequência/array/Index 1D de mesmo comprimento). Valores não finitos em `rf` são tratados
        como `0.0`. Valores booleanos são rejeitados.
    fator:
        Fator de anualização finito e positivo (ex.: 52 semanal, 252 diário, 12 mensal).
    n_amostras:
        Número inteiro positivo de reamostragens bootstrap.
    tamanho_bloco:
        Tamanho inteiro positivo do bloco em barras (limitado a `n - 1`). Se `None`, usa
        `round(n ** (1/3))` (entre 1 e `n - 1`).
    seed:
        Semente do gerador aleatório para reprodutibilidade.

    Retorna
    -------
    dict
        Dicionário com `sharpe_obs`, `ic_inf` (p2.5), `ic_sup` (p97.5), `p_valor`
        (fração das amostras com Sharpe <= 0) e `tamanho_bloco` efetivo.
    """
    if isinstance(fator, bool) or not isinstance(fator, (int, float, np.number)):
        raise ValueError("`fator` deve ser um número finito e > 0.")
    fator_val = float(fator)
    if not math.isfinite(fator_val) or fator_val <= 0.0:
        raise ValueError("`fator` deve ser finito e > 0.")

    if isinstance(n_amostras, bool) or not isinstance(n_amostras, (int, np.integer)) or int(n_amostras) < 1:
        raise ValueError("`n_amostras` deve ser um inteiro >= 1.")
    n_amostras_int = int(n_amostras)

    tamanho_bloco_int: int | None
    if tamanho_bloco is not None:
        if (
            isinstance(tamanho_bloco, bool)
            or not isinstance(tamanho_bloco, (int, np.integer))
            or int(tamanho_bloco) < 1
        ):
            raise ValueError("`tamanho_bloco` deve ser um inteiro >= 1.")
        tamanho_bloco_int = int(tamanho_bloco)
    else:
        tamanho_bloco_int = None

    if isinstance(retornos, pd.Series):
        if pd.api.types.is_bool_dtype(retornos.dtype):
            raise ValueError("`retornos` não pode conter valores booleanos.")
        arr_ret = retornos.to_numpy(dtype=float)
    else:
        if isinstance(retornos, (str, bytes, bool, np.bool_)):
            raise ValueError("`retornos` deve ser uma série numérica unidimensional (1D).")
        arr_ret = np.asarray(retornos, dtype=float)
        if arr_ret.ndim != 1:
            raise ValueError("`retornos` deve ser unidimensional (1D).")

    if rf is None:
        rf_arr: np.ndarray | float = 0.0
    elif isinstance(rf, (bool, np.bool_)):
        raise ValueError("`rf` não pode ser booleano.")
    elif isinstance(rf, (str, bytes)):
        raise ValueError("`rf` deve ser numérico ou uma sequência numérica 1D.")
    elif isinstance(rf, pd.Series):
        if pd.api.types.is_bool_dtype(rf.dtype):
            raise ValueError("`rf` não pode conter valores booleanos.")
        if isinstance(retornos, pd.Series):
            if rf.index.has_duplicates:
                rf = rf.loc[~rf.index.duplicated(keep="last")]
            if len(retornos) > 0 and len(rf) > 0 and len(retornos.index.intersection(rf.index)) == 0:
                logger.warning(
                    "bootstrap_sharpe: índice de `rf` é completamente disjunto do índice de `retornos`; "
                    "tratando `rf` como 0.0."
                )
            rf_bruto = rf.reindex(retornos.index).to_numpy(dtype=float)
            rf_arr = np.where(np.isfinite(rf_bruto), rf_bruto, 0.0)
        else:
            rf_arr = _validar_rf_sequencia(rf, arr_ret.shape)
    elif isinstance(rf, (np.ndarray, pd.Index, Sequence)):
        rf_arr = _validar_rf_sequencia(rf, arr_ret.shape)
    elif isinstance(rf, (int, float, np.number)):
        rf_esc = float(rf)
        rf_arr = rf_esc if math.isfinite(rf_esc) else 0.0
    else:
        raise ValueError("`rf` deve ser numérico ou uma sequência numérica 1D.")

    excesso_bruto = arr_ret - rf_arr
    finitos_mask = np.isfinite(excesso_bruto)
    if np.any(finitos_mask):
        primeiro_fin = int(np.argmax(finitos_mask))
        ultimo_fin = int(finitos_mask.size - 1 - np.argmax(finitos_mask[::-1]))
        n_intercalados = int(np.count_nonzero(~finitos_mask[primeiro_fin : ultimo_fin + 1]))
        if n_intercalados > 0:
            logger.warning(
                "bootstrap_sharpe: %d valor(es) NaN/não-finito(s) intercalado(s) removido(s) da série; "
                "a contiguidade temporal dos blocos pode ter sido afetada.",
                n_intercalados,
            )
    excesso = excesso_bruto[finitos_mask]

    n = int(excesso.size)
    raiz_fator = float(np.sqrt(fator_val))
    if n >= 2:
        desvio_obs = float(np.std(excesso, ddof=1))
        sharpe_obs = float(np.mean(excesso) / desvio_obs * raiz_fator) if desvio_obs > 1e-12 else np.nan
    else:
        sharpe_obs = np.nan

    if n < 3:
        bloco_eff = 1
        logger.warning(
            "bootstrap_sharpe: série com apenas %d observação(ões) válida(s) (< 3); "
            "retornando IC e p-valor como NaN.",
            n,
        )
        return {
            "sharpe_obs": sharpe_obs,
            "ic_inf": np.nan,
            "ic_sup": np.nan,
            "p_valor": np.nan,
            "tamanho_bloco": bloco_eff,
        }

    if tamanho_bloco_int is not None and tamanho_bloco_int >= n:
        bloco_eff = n - 1
        logger.warning(
            "bootstrap_sharpe: tamanho_bloco (%d) >= n (%d) produz reamostragem degenerada; "
            "limitando bloco efetivo a %d e retornando IC e p-valor como NaN.",
            tamanho_bloco_int,
            n,
            bloco_eff,
        )
        return {
            "sharpe_obs": sharpe_obs,
            "ic_inf": np.nan,
            "ic_sup": np.nan,
            "p_valor": np.nan,
            "tamanho_bloco": bloco_eff,
        }

    if tamanho_bloco_int is None:
        bloco = max(1, min(n - 1, int(round(n ** (1.0 / 3.0)))))
    else:
        bloco = max(1, min(n - 1, tamanho_bloco_int))

    if not math.isfinite(sharpe_obs):
        return {
            "sharpe_obs": np.nan,
            "ic_inf": np.nan,
            "ic_sup": np.nan,
            "p_valor": np.nan,
            "tamanho_bloco": bloco,
        }

    rng = np.random.default_rng(seed)
    n_pos = n - bloco + 1
    n_blocos = int(np.ceil(n / bloco))
    offsets = np.arange(bloco)

    sharpes = np.full(n_amostras_int, np.nan, dtype=float)
    tam_lote = max(1, min(n_amostras_int, 2_000_000 // max(n, 1)))
    n_var_nula = 0
    n_zero_zero = 0
    n_zero_neg = 0
    n_zero_pos = 0
    n_valid_le_zero = 0

    for ini in range(0, n_amostras_int, tam_lote):
        fim = min(ini + tam_lote, n_amostras_int)
        k = fim - ini
        inicios = rng.integers(0, n_pos, size=(k, n_blocos))
        idx_amostras = (inicios[:, :, None] + offsets[None, None, :]).reshape(k, -1)[:, :n]
        amostras = excesso[idx_amostras]

        medias = amostras.mean(axis=1)
        desvios = amostras.std(axis=1, ddof=1)
        validos = desvios > 1e-12
        var_nula = ~validos
        zero_zero = var_nula & (np.abs(medias) <= 1e-12)
        zero_neg = var_nula & (medias < -1e-12)
        zero_pos = var_nula & (medias > 1e-12)

        n_var_nula += int(np.count_nonzero(var_nula))
        n_zero_zero += int(np.count_nonzero(zero_zero))
        n_zero_neg += int(np.count_nonzero(zero_neg))
        n_zero_pos += int(np.count_nonzero(zero_pos))

        sharpes_lote = np.full(k, np.nan, dtype=float)
        sharpes_validos_lote = (medias[validos] / desvios[validos]) * raiz_fator
        sharpes_lote[validos] = sharpes_validos_lote
        sharpes_lote[zero_zero] = 0.0
        n_valid_le_zero += int(np.count_nonzero(sharpes_validos_lote <= 0.0))
        sharpes[ini:fim] = sharpes_lote

    p_valor = float((n_valid_le_zero + n_zero_zero + n_zero_neg) / n_amostras_int)

    if n_zero_neg > 0 or n_zero_pos > 0:
        logger.warning(
            "bootstrap_sharpe: %d/%d reamostra(s) tiveram variância nula com média não nula "
            "(negativas=%d contabilizadas como <= 0 no p_valor; positivas=%d contabilizadas como > 0); "
            "retornando IC como NaN.",
            n_zero_neg + n_zero_pos,
            n_amostras_int,
            n_zero_neg,
            n_zero_pos,
        )
        return {
            "sharpe_obs": sharpe_obs,
            "ic_inf": np.nan,
            "ic_sup": np.nan,
            "p_valor": p_valor,
            "tamanho_bloco": bloco,
        }

    frac_var_nula = n_var_nula / n_amostras_int
    if frac_var_nula >= 0.05:
        logger.warning(
            "bootstrap_sharpe: %.1f%% das reamostras (%d/%d) tiveram variância nula "
            "(reamostras 100%% em caixa com média 0 foram tratadas como Sharpe 0.0).",
            frac_var_nula * 100.0,
            n_var_nula,
            n_amostras_int,
        )

    sharpes_validos = sharpes[np.isfinite(sharpes)]
    if sharpes_validos.size == 0:
        return {
            "sharpe_obs": sharpe_obs,
            "ic_inf": np.nan,
            "ic_sup": np.nan,
            "p_valor": np.nan,
            "tamanho_bloco": bloco,
        }

    ic_inf, ic_sup = np.percentile(sharpes_validos, [2.5, 97.5])

    return {
        "sharpe_obs": sharpe_obs,
        "ic_inf": float(ic_inf),
        "ic_sup": float(ic_sup),
        "p_valor": p_valor,
        "tamanho_bloco": bloco,
    }
