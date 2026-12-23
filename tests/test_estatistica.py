"""Testes unitários offline do módulo de estatística (Moving Block Bootstrap do Sharpe)."""

import numpy as np
import pandas as pd
import pytest

from financas.estatistica import bootstrap_sharpe


def test_bootstrap_sharpe_determinismo_com_seed_fixa():
    rng = np.random.default_rng(7)
    ret = pd.Series(rng.normal(0.005, 0.02, 150))

    r1 = bootstrap_sharpe(ret, rf=0.0, fator=52, n_amostras=400, tamanho_bloco=5, seed=42)
    r2 = bootstrap_sharpe(ret, rf=0.0, fator=52, n_amostras=400, tamanho_bloco=5, seed=42)
    r3 = bootstrap_sharpe(ret, rf=0.0, fator=52, n_amostras=400, tamanho_bloco=5, seed=99)

    assert r1 == r2
    assert r1["sharpe_obs"] == r3["sharpe_obs"]
    assert r1["tamanho_bloco"] == 5
    assert r1["ic_inf"] != r3["ic_inf"] or r1["ic_sup"] != r3["ic_sup"]


def test_bootstrap_sharpe_positivo_consistente_vs_ruido_media_zero():
    rng_pos = np.random.default_rng(101)
    ret_pos = pd.Series(rng_pos.normal(0.012, 0.010, 200))

    rng_ruido = np.random.default_rng(202)
    bruto_ruido = rng_ruido.normal(0.0, 0.02, 200)
    ret_ruido = pd.Series(bruto_ruido - bruto_ruido.mean())

    res_pos = bootstrap_sharpe(ret_pos, rf=0.0, fator=52, n_amostras=800, seed=42)
    res_ruido = bootstrap_sharpe(ret_ruido, rf=0.0, fator=52, n_amostras=800, seed=42)

    assert res_pos["sharpe_obs"] > 3.0
    assert res_pos["ic_inf"] > 0.0
    assert res_pos["ic_sup"] > res_pos["ic_inf"]
    assert res_pos["p_valor"] < 0.05

    assert np.isclose(res_ruido["sharpe_obs"], 0.0, atol=1e-12)
    assert res_ruido["ic_inf"] < 0.0 < res_ruido["ic_sup"]
    assert res_ruido["p_valor"] > 0.20
    assert res_ruido["p_valor"] > res_pos["p_valor"]


def test_bootstrap_sharpe_tamanho_bloco_e_rf_series():
    idx = pd.date_range("2022-01-03", periods=125, freq="W-MON")
    rng = np.random.default_rng(33)
    ret = pd.Series(rng.normal(0.008, 0.015, len(idx)), index=idx)
    rf = pd.Series(0.001, index=idx)

    res_auto = bootstrap_sharpe(ret, rf=rf, fator=52, n_amostras=300, tamanho_bloco=None, seed=42)
    res_esc = bootstrap_sharpe(ret, rf=0.001, fator=52, n_amostras=300, tamanho_bloco=None, seed=42)

    # round(125 ** (1/3)) == 5
    assert res_auto["tamanho_bloco"] == 5
    assert np.isclose(res_auto["sharpe_obs"], res_esc["sharpe_obs"], atol=1e-12)
    assert np.isclose(res_auto["ic_inf"], res_esc["ic_inf"], atol=1e-12)
    assert np.isclose(res_auto["ic_sup"], res_esc["ic_sup"], atol=1e-12)
    assert np.isclose(res_auto["p_valor"], res_esc["p_valor"], atol=1e-12)

    # Bloco maior que n é limitado ao tamanho da série
    res_grande = bootstrap_sharpe(ret.iloc[:10], rf=0.0, fator=52, n_amostras=50, tamanho_bloco=50, seed=42)
    assert res_grande["tamanho_bloco"] == 10


def test_bootstrap_sharpe_casos_borda_e_validacao():
    res_const = bootstrap_sharpe(np.full(50, 0.01), rf=0.0, fator=52, n_amostras=100, seed=42)
    assert np.isnan(res_const["sharpe_obs"])
    assert np.isnan(res_const["ic_inf"])
    assert np.isnan(res_const["ic_sup"])
    assert np.isnan(res_const["p_valor"])

    res_curto = bootstrap_sharpe(pd.Series([0.02]), rf=0.0, fator=52, n_amostras=100, seed=42)
    assert np.isnan(res_curto["sharpe_obs"])
    assert np.isnan(res_curto["p_valor"])

    with pytest.raises(ValueError):
        bootstrap_sharpe(np.array([0.01, 0.02]), fator=0)
    with pytest.raises(ValueError):
        bootstrap_sharpe(np.array([0.01, 0.02]), n_amostras=0)
    with pytest.raises(ValueError):
        bootstrap_sharpe(np.array([0.01, 0.02]), tamanho_bloco=0)


@pytest.mark.parametrize(
    "retornos",
    [
        pd.Series([], dtype=float),
        np.array([], dtype=float),
        pd.Series([np.nan, np.nan]),
        pd.Series([0.02]),
        np.array([0.02]),
    ],
    ids=["series_vazia", "array_vazio", "somente_nan", "series_1_obs", "array_1_obs"],
)
def test_bootstrap_sharpe_n_menor_que_dois_retorna_nan(retornos):
    res = bootstrap_sharpe(retornos, rf=0.0, fator=52, n_amostras=100, seed=42)

    assert np.isnan(res["sharpe_obs"])
    assert np.isnan(res["ic_inf"])
    assert np.isnan(res["ic_sup"])
    assert np.isnan(res["p_valor"])


@pytest.mark.parametrize(
    ("retornos", "rf"),
    [
        (pd.Series(np.full(50, 0.01)), 0.0),
        (np.zeros(50, dtype=float), 0.0),
        (pd.Series(np.full(30, 0.005)), pd.Series(np.full(30, 0.005))),
    ],
    ids=["constante_positiva", "constante_zero", "excesso_zero_constante"],
)
def test_bootstrap_sharpe_serie_constante_retorna_nan(retornos, rf):
    res = bootstrap_sharpe(retornos, rf=rf, fator=52, n_amostras=100, seed=42)

    assert np.isnan(res["sharpe_obs"])
    assert np.isnan(res["ic_inf"])
    assert np.isnan(res["ic_sup"])
    assert np.isnan(res["p_valor"])
