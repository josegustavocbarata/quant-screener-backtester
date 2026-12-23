"""Ferramentas estatísticas para avaliação de significância em séries financeiras."""

from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_sharpe(
    retornos: pd.Series | np.ndarray,
    rf: pd.Series | float = 0.0,
    fator: int = 52,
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
        Taxa livre de risco por barra (escalar ou série alinhada ao índice de `retornos`).
    fator:
        Fator de anualização (ex.: 52 semanal, 252 diário, 12 mensal).
    n_amostras:
        Número de reamostragens bootstrap.
    tamanho_bloco:
        Tamanho do bloco em barras. Se `None`, usa `round(n ** (1/3))` (mínimo 1).
    seed:
        Semente do gerador aleatório para reprodutibilidade.

    Retorna
    -------
    dict
        Dicionário com `sharpe_obs`, `ic_inf` (p2.5), `ic_sup` (p97.5), `p_valor`
        (fração das amostras com Sharpe <= 0) e `tamanho_bloco` efetivo.
    """
    if fator <= 0:
        raise ValueError("`fator` deve ser > 0.")
    if n_amostras < 1:
        raise ValueError("`n_amostras` deve ser >= 1.")
    if tamanho_bloco is not None and tamanho_bloco < 1:
        raise ValueError("`tamanho_bloco` deve ser >= 1.")

    if isinstance(retornos, pd.Series):
        s_ret = retornos.dropna()
        if isinstance(rf, pd.Series):
            s_rf = rf.reindex(s_ret.index).fillna(0.0)
            excesso = (s_ret - s_rf).to_numpy(dtype=float)
        else:
            excesso = (s_ret - float(rf)).to_numpy(dtype=float)
        excesso = excesso[np.isfinite(excesso)]
    else:
        arr_ret = np.asarray(retornos, dtype=float)
        if isinstance(rf, (pd.Series, np.ndarray, list, tuple)):
            arr_rf = np.asarray(rf, dtype=float)
            if arr_rf.shape != arr_ret.shape:
                raise ValueError("`rf` deve ter o mesmo tamanho de `retornos`.")
            excesso = arr_ret - np.where(np.isfinite(arr_rf), arr_rf, 0.0)
        else:
            excesso = arr_ret - float(rf)
        excesso = excesso[np.isfinite(excesso)]

    n = int(excesso.size)
    if n < 2:
        bloco_eff = int(tamanho_bloco) if tamanho_bloco is not None else 1
        return {
            "sharpe_obs": np.nan,
            "ic_inf": np.nan,
            "ic_sup": np.nan,
            "p_valor": np.nan,
            "tamanho_bloco": bloco_eff,
        }

    if tamanho_bloco is None:
        bloco = max(1, min(n, int(round(n ** (1.0 / 3.0)))))
    else:
        bloco = max(1, min(n, int(tamanho_bloco)))

    raiz_fator = float(np.sqrt(fator))
    desvio_obs = float(np.std(excesso, ddof=1))
    sharpe_obs = float(np.mean(excesso) / desvio_obs * raiz_fator) if desvio_obs > 1e-12 else np.nan

    rng = np.random.default_rng(seed)
    n_pos = n - bloco + 1
    n_blocos = int(np.ceil(n / bloco))
    offsets = np.arange(bloco)

    sharpes = np.full(n_amostras, np.nan, dtype=float)
    tam_lote = max(1, min(n_amostras, 2_000_000 // max(n, 1)))

    for ini in range(0, n_amostras, tam_lote):
        fim = min(ini + tam_lote, n_amostras)
        k = fim - ini
        inicios = rng.integers(0, n_pos, size=(k, n_blocos))
        idx_amostras = (inicios[:, :, None] + offsets[None, None, :]).reshape(k, -1)[:, :n]
        amostras = excesso[idx_amostras]

        medias = amostras.mean(axis=1)
        desvios = amostras.std(axis=1, ddof=1)
        validos = desvios > 1e-12
        sharpes_lote = np.full(k, np.nan, dtype=float)
        sharpes_lote[validos] = (medias[validos] / desvios[validos]) * raiz_fator
        sharpes[ini:fim] = sharpes_lote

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
