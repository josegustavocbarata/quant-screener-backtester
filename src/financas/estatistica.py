"""Ferramentas estatísticas para avaliação de significância em séries financeiras."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def bootstrap_sharpe(
    retornos: pd.Series | np.ndarray,
    rf: pd.Series | np.ndarray | Sequence[float] | float | None = 0.0,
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
        Série temporal de retornos por barra (fração decimal).
    rf:
        Taxa livre de risco por barra (escalar, `None`, série alinhada ao índice de `retornos`
        ou sequência/array de mesmo comprimento). Valores não finitos em `rf` são tratados como `0.0`.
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
        arr_ret = retornos.to_numpy(dtype=float)
        if rf is None:
            rf_arr: np.ndarray | float = 0.0
        elif isinstance(rf, pd.Series):
            rf_bruto = rf.reindex(retornos.index).to_numpy(dtype=float)
            rf_arr = np.where(np.isfinite(rf_bruto), rf_bruto, 0.0)
        elif isinstance(rf, (np.ndarray, list, tuple)):
            rf_bruto = np.asarray(rf, dtype=float)
            if rf_bruto.shape != arr_ret.shape:
                raise ValueError("`rf` deve ter o mesmo tamanho de `retornos`.")
            rf_arr = np.where(np.isfinite(rf_bruto), rf_bruto, 0.0)
        else:
            rf_esc = float(rf)
            rf_arr = rf_esc if math.isfinite(rf_esc) else 0.0
    else:
        arr_ret = np.asarray(retornos, dtype=float)
        if rf is None:
            rf_arr = 0.0
        elif isinstance(rf, (pd.Series, np.ndarray, list, tuple)):
            rf_bruto = np.asarray(rf, dtype=float)
            if rf_bruto.shape != arr_ret.shape:
                raise ValueError("`rf` deve ter o mesmo tamanho de `retornos`.")
            rf_arr = np.where(np.isfinite(rf_bruto), rf_bruto, 0.0)
        else:
            rf_esc = float(rf)
            rf_arr = rf_esc if math.isfinite(rf_esc) else 0.0

    excesso = arr_ret - rf_arr
    excesso = excesso[np.isfinite(excesso)]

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

    for ini in range(0, n_amostras_int, tam_lote):
        fim = min(ini + tam_lote, n_amostras_int)
        k = fim - ini
        inicios = rng.integers(0, n_pos, size=(k, n_blocos))
        idx_amostras = (inicios[:, :, None] + offsets[None, None, :]).reshape(k, -1)[:, :n]
        amostras = excesso[idx_amostras]

        medias = amostras.mean(axis=1)
        desvios = amostras.std(axis=1, ddof=1)
        validos = desvios > 1e-12
        caixa_puro = (~validos) & (np.abs(medias) <= 1e-12)
        n_var_nula += int(np.count_nonzero(~validos))

        sharpes_lote = np.full(k, np.nan, dtype=float)
        sharpes_lote[validos] = (medias[validos] / desvios[validos]) * raiz_fator
        sharpes_lote[caixa_puro] = 0.0
        sharpes[ini:fim] = sharpes_lote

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
    p_valor = float(np.mean(sharpes_validos <= 0.0))

    return {
        "sharpe_obs": sharpe_obs,
        "ic_inf": float(ic_inf),
        "ic_sup": float(ic_sup),
        "p_valor": p_valor,
        "tamanho_bloco": bloco,
    }
