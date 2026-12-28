"""Testes unitários offline do módulo de estatística (Moving Block Bootstrap do Sharpe)."""

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester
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

    # Bloco maior ou igual a n é limitado a n - 1 e retorna IC/p-valor NaN (evita intervalo degenerado)
    res_grande = bootstrap_sharpe(ret.iloc[:10], rf=0.0, fator=52, n_amostras=50, tamanho_bloco=50, seed=42)
    assert res_grande["tamanho_bloco"] == 9
    assert np.isnan(res_grande["ic_inf"])
    assert np.isnan(res_grande["ic_sup"])
    assert np.isnan(res_grande["p_valor"])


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


def test_bootstrap_sharpe_rf_none_nao_finito_e_sequencia_com_series():
    """Achado #6: trata rf=None/não finito, rf sequência com pd.Series e rf Series com inf sem perder dados."""
    idx = pd.date_range("2022-01-03", periods=80, freq="W-MON")
    rng = np.random.default_rng(77)
    ret = pd.Series(rng.normal(0.006, 0.018, len(idx)), index=idx)

    ref_zero = bootstrap_sharpe(ret, rf=0.0, fator=52, n_amostras=300, seed=42)

    # rf=None e escalares não finitos devem equivaler a rf=0.0 sem propagar NaN
    for rf_invalido in (None, np.nan, np.inf, -np.inf):
        res = bootstrap_sharpe(ret, rf=rf_invalido, fator=52, n_amostras=300, seed=42)
        assert np.isfinite(res["sharpe_obs"])
        assert np.isclose(res["sharpe_obs"], ref_zero["sharpe_obs"], atol=1e-12)
        assert np.isclose(res["ic_inf"], ref_zero["ic_inf"], atol=1e-12)
        assert np.isclose(res["ic_sup"], ref_zero["ic_sup"], atol=1e-12)
        assert np.isclose(res["p_valor"], ref_zero["p_valor"], atol=1e-12)

    # retornos como pd.Series + rf como ndarray/list/tuple de mesmo comprimento
    rf_vals = np.linspace(0.0005, 0.0015, len(idx))
    ref_series = bootstrap_sharpe(ret, rf=pd.Series(rf_vals, index=idx), fator=52, n_amostras=300, seed=42)
    for rf_seq in (rf_vals, rf_vals.tolist(), tuple(rf_vals.tolist())):
        res_seq = bootstrap_sharpe(ret, rf=rf_seq, fator=52, n_amostras=300, seed=42)
        assert np.isclose(res_seq["sharpe_obs"], ref_series["sharpe_obs"], atol=1e-12)
        assert np.isclose(res_seq["ic_inf"], ref_series["ic_inf"], atol=1e-12)
        assert np.isclose(res_seq["ic_sup"], ref_series["ic_sup"], atol=1e-12)
        assert np.isclose(res_seq["p_valor"], ref_series["p_valor"], atol=1e-12)

    with pytest.raises(ValueError):
        bootstrap_sharpe(ret, rf=rf_vals[:-1], fator=52, n_amostras=100, seed=42)

    # rf como pd.Series com inf/-inf/nan não pode descartar observações válidas de retornos
    rf_sujo = pd.Series(0.001, index=idx)
    rf_sujo.iloc[5] = np.inf
    rf_sujo.iloc[15] = -np.inf
    rf_sujo.iloc[25] = np.nan

    rf_limpo = pd.Series(0.001, index=idx)
    rf_limpo.iloc[[5, 15, 25]] = 0.0

    res_sujo = bootstrap_sharpe(ret, rf=rf_sujo, fator=52, n_amostras=300, seed=42)
    res_limpo = bootstrap_sharpe(ret, rf=rf_limpo, fator=52, n_amostras=300, seed=42)
    assert np.isclose(res_sujo["sharpe_obs"], res_limpo["sharpe_obs"], atol=1e-12)
    assert np.isclose(res_sujo["ic_inf"], res_limpo["ic_inf"], atol=1e-12)
    assert np.isclose(res_sujo["ic_sup"], res_limpo["ic_sup"], atol=1e-12)
    assert np.isclose(res_sujo["p_valor"], res_limpo["p_valor"], atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fator": np.nan},
        {"fator": np.inf},
        {"fator": -np.inf},
        {"fator": -52},
        {"fator": True},
        {"n_amostras": 0},
        {"n_amostras": -5},
        {"n_amostras": 10.5},
        {"n_amostras": True},
        {"tamanho_bloco": 0},
        {"tamanho_bloco": -2},
        {"tamanho_bloco": 2.5},
        {"tamanho_bloco": True},
    ],
)
def test_bootstrap_sharpe_validacao_fator_e_inteiros(kwargs):
    """Achado #6: fator não finito e n_amostras/tamanho_bloco não inteiros positivos lançam ValueError."""
    ret = np.array([0.01, 0.02, -0.005, 0.015, 0.008])
    with pytest.raises(ValueError):
        bootstrap_sharpe(ret, **kwargs)


def test_bootstrap_sharpe_bloco_degenerado_e_serie_curta_menor_que_3(caplog):
    """Achado #11: tamanho_bloco >= n ou n < 3 avisa e retorna NaN em vez de IC degenerado e p_valor=0."""
    ret = pd.Series([0.02, 0.01, 0.03, 0.015, 0.025, 0.005, 0.02, 0.01, 0.03, 0.02])

    # tamanho_bloco == n e tamanho_bloco > n
    for bloco in (len(ret), len(ret) + 5):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="financas.estatistica"):
            res = bootstrap_sharpe(ret, rf=0.0, fator=52, n_amostras=200, tamanho_bloco=bloco, seed=42)
        assert np.isfinite(res["sharpe_obs"])
        assert res["tamanho_bloco"] == len(ret) - 1
        assert np.isnan(res["ic_inf"])
        assert np.isnan(res["ic_sup"])
        assert np.isnan(res["p_valor"])
        assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # n == 2 (< 3)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="financas.estatistica"):
        res_2 = bootstrap_sharpe(pd.Series([0.01, 0.03]), rf=0.0, fator=52, n_amostras=200, seed=42)
    assert np.isfinite(res_2["sharpe_obs"])
    assert res_2["tamanho_bloco"] == 1
    assert np.isnan(res_2["ic_inf"])
    assert np.isnan(res_2["ic_sup"])
    assert np.isnan(res_2["p_valor"])
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


def test_bootstrap_sharpe_reamostras_em_caixa_std_zero_contam_como_sharpe_zero(caplog):
    """Achado #11: reamostras 100% em caixa (média 0, std 0) entram como Sharpe 0.0 e disparam warning."""
    # 57 barras em caixa (0.0) e apenas 3 barras positivas -> maioria das reamostras de bloco 10 fica 100% em caixa
    ret = np.zeros(60, dtype=float)
    ret[:3] = [0.02, 0.03, 0.01]

    with caplog.at_level(logging.WARNING, logger="financas.estatistica"):
        res = bootstrap_sharpe(ret, rf=0.0, fator=52, n_amostras=500, tamanho_bloco=10, seed=42)

    assert np.isfinite(res["sharpe_obs"]) and res["sharpe_obs"] > 0.0
    # Sem o descarte silencioso das janelas em caixa, ~70% das reamostras têm Sharpe 0.0
    assert res["p_valor"] > 0.50
    assert np.isclose(res["ic_inf"], 0.0, atol=1e-12)
    assert res["ic_sup"] > 0.0
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


def test_bootstrap_sharpe_caixa_sem_rf_com_rf_positivo_contabiliza_media_negativa(caplog):
    """Passo 3 A1: reamostras com variância nula e média negativa entram em p_valor como <= 0 (não NaN)."""
    # 57 barras em caixa (ret=0.0) com rf=0.002 -> excesso = -0.002 (< -1e-12) e 3 barras de ganho forte
    ret = np.zeros(60, dtype=float)
    ret[:3] = [0.15, 0.16, 0.14]

    with caplog.at_level(logging.WARNING, logger="financas.estatistica"):
        res_neg = bootstrap_sharpe(ret, rf=0.002, fator=52, n_amostras=500, tamanho_bloco=10, seed=42)

    assert np.isfinite(res_neg["sharpe_obs"]) and res_neg["sharpe_obs"] > 0.0
    # Maioria das reamostras fica 100% em caixa (excesso = -0.002 < 0): deve entrar no numerador e denominador!
    assert res_neg["p_valor"] > 0.50
    assert np.isnan(res_neg["ic_inf"])
    assert np.isnan(res_neg["ic_sup"])
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)

    # Caso simétrico: variância nula e média positiva (ex.: 57 barras com +0.01 e 3 barras com -0.02, rf=0)
    ret_pos = np.full(60, 0.01, dtype=float)
    ret_pos[:3] = [-0.02, -0.03, -0.01]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="financas.estatistica"):
        res_pos = bootstrap_sharpe(ret_pos, rf=0.0, fator=52, n_amostras=500, tamanho_bloco=10, seed=42)

    assert np.isfinite(res_pos["sharpe_obs"]) and res_pos["sharpe_obs"] > 0.0
    # Reamostras 100% +0.01 entram apenas no denominador de p_valor (como > 0), retornando NaN para IC com warning
    assert res_pos["p_valor"] < 0.05
    assert np.isnan(res_pos["ic_inf"])
    assert np.isnan(res_pos["ic_sup"])
    assert any(rec.levelno == logging.WARNING for rec in caplog.records)


def test_bootstrap_sharpe_rejeita_rf_booleano_retornos_2d_e_aceita_sequence_generica():
    """Passo 3 M1: rejeita rf bool e retornos 2D; aceita Sequence genérica (pd.Index, range)."""
    rng = np.random.default_rng(19)
    ret = pd.Series(rng.normal(0.005, 0.02, 40))

    # Rejeita rf booleano (escalar e sequência)
    for rf_bool in (True, False, np.bool_(True), [True] * 40, np.zeros(40, dtype=bool), pd.Series([False] * 40)):
        with pytest.raises(ValueError):
            bootstrap_sharpe(ret, rf=rf_bool, fator=52, n_amostras=100, seed=42)
        with pytest.raises(ValueError):
            bootstrap_sharpe(ret.to_numpy(), rf=rf_bool, fator=52, n_amostras=100, seed=42)

    # Rejeita retornos 2D (ndarray 2D e DataFrame)
    with pytest.raises(ValueError):
        bootstrap_sharpe(np.zeros((20, 2)), rf=0.0, fator=52, n_amostras=100, seed=42)
    with pytest.raises(ValueError):
        bootstrap_sharpe(pd.DataFrame({"a": ret, "b": ret}), rf=0.0, fator=52, n_amostras=100, seed=42)

    # Aceita Sequence genérica: pd.Index e range
    rf_idx = pd.Index(np.linspace(0.0005, 0.001, len(ret)))
    ref_idx = bootstrap_sharpe(ret, rf=rf_idx.to_numpy(), fator=52, n_amostras=200, seed=42)
    res_idx_s = bootstrap_sharpe(ret, rf=rf_idx, fator=52, n_amostras=200, seed=42)
    res_idx_arr = bootstrap_sharpe(ret.to_numpy(), rf=rf_idx, fator=52, n_amostras=200, seed=42)
    assert res_idx_s == ref_idx
    assert res_idx_arr == ref_idx

    rf_rng = range(len(ret))
    ref_rng = bootstrap_sharpe(ret, rf=np.arange(len(ret), dtype=float), fator=52, n_amostras=200, seed=42)
    res_rng_s = bootstrap_sharpe(ret, rf=rf_rng, fator=52, n_amostras=200, seed=42)
    res_rng_arr = bootstrap_sharpe(ret.to_numpy(), rf=rf_rng, fator=52, n_amostras=200, seed=42)
    assert res_rng_s == ref_rng
    assert res_rng_arr == ref_rng


def test_bootstrap_sharpe_avisa_indice_disjunto_e_nans_intercalados(caplog):
    """Passo 3 M2: emite logger.warning para índice de rf disjunto de retornos ou NaNs intercalados."""
    idx_ret = pd.date_range("2024-01-01", periods=50, freq="W-MON")
    idx_outro = pd.date_range("2020-01-06", periods=50, freq="W-MON")
    rng = np.random.default_rng(73)
    ret = pd.Series(rng.normal(0.006, 0.018, len(idx_ret)), index=idx_ret)
    rf_disjunto = pd.Series(0.001, index=idx_outro)

    with caplog.at_level(logging.WARNING, logger="financas.estatistica"):
        res_disj = bootstrap_sharpe(ret, rf=rf_disjunto, fator=52, n_amostras=200, seed=42)
    assert np.isfinite(res_disj["sharpe_obs"])
    assert any("disjunt" in rec.message.lower() or "índice" in rec.message.lower() for rec in caplog.records)

    # NaNs intercalados quebram contiguidade dos blocos -> deve emitir logger.warning
    ret_nan = ret.copy()
    ret_nan.iloc[10] = np.nan
    ret_nan.iloc[25] = np.nan
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="financas.estatistica"):
        res_nan = bootstrap_sharpe(ret_nan, rf=0.0, fator=52, n_amostras=200, seed=42)
    assert np.isfinite(res_nan["sharpe_obs"])
    assert any("nan" in rec.message.lower() or "intercalad" in rec.message.lower() for rec in caplog.records)


class _SequenciaCustom(Sequence):
    """Implementação mínima de collections.abc.Sequence para testes de compatibilidade genérica."""

    def __init__(self, dados):
        self._dados = list(dados)

    def __getitem__(self, idx):
        return self._dados[idx]

    def __len__(self) -> int:
        return len(self._dados)


@pytest.mark.parametrize("fator", [12, 52, 252])
def test_bootstrap_sharpe_obs_contra_formula_fechada(fator):
    """Valida sharpe_obs contra a fórmula analítica fechada para rf escalar e série."""
    idx = pd.date_range("2023-01-02", periods=60, freq="W-MON")
    rng = np.random.default_rng(1234)
    ret = pd.Series(rng.normal(0.007, 0.019, len(idx)), index=idx)
    rf_serie = pd.Series(np.linspace(0.0004, 0.0016, len(idx)), index=idx)

    for rf_in, rf_vals in ((0.0, 0.0), (0.0012, 0.0012), (rf_serie, rf_serie.to_numpy())):
        excesso = ret.to_numpy() - rf_vals
        esperado = float(np.mean(excesso) / np.std(excesso, ddof=1) * np.sqrt(fator))
        res = bootstrap_sharpe(ret, rf=rf_in, fator=fator, n_amostras=200, seed=42)
        assert np.isclose(res["sharpe_obs"], esperado, atol=1e-12)


def test_bootstrap_sharpe_caixa_rende_rf_false_com_rf_positivo():
    """Integra Backtester(caixa_rende_rf=False) com rf > 0 e verifica excesso negativo em caixa."""
    idx = pd.date_range("2022-01-03", periods=80, freq="W-MON")
    # Série cai forte no início (fica em caixa) e depois oscila subindo
    precos = np.concatenate(
        [
            np.linspace(120.0, 80.0, 45),
            80.0 * np.exp(0.012 * np.arange(35) + 0.05 * np.sin(np.arange(35) / 2.0)),
        ]
    )
    close = pd.Series(precos, index=idx)
    rf_pos = pd.Series(0.0025, index=idx)

    a = AnalistaQuantitativo(["AAA"], periodo="2y", intervalo="1wk", moeda_base="USD")
    a.rsi_janela = 6
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAA": "US"}
    a.moeda_de = {"AAA": "USD"}
    a.escala_de = {"AAA": 1.0}
    a.dados_precos = pd.DataFrame({"AAA": close}, index=idx)
    a.dados_abertura = pd.DataFrame({"AAA": close}, index=idx)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    a.taxas_livres = pd.DataFrame({"AAA": rf_pos}, index=idx)

    bt = Backtester(a, estrategia="sma", sma_curta=3, sma_longa=10, custo=0.0, caixa_rende_rf=False)
    bt.executar()
    ret_est = bt.resultados["AAA"]["estrategia"]
    assert (bt.resultados["AAA"]["rf"] == 0.0).all()
    assert (ret_est == 0.0).sum() >= 10

    # 1) avaliar_significancia() respeita rf=0 armazenado quando caixa_rende_rf=False
    sig_bt = bt.avaliar_significancia(n_amostras=250, seed=42)
    excesso_zero = ret_est.to_numpy()
    sh_zero_esp = float(np.mean(excesso_zero) / np.std(excesso_zero, ddof=1) * np.sqrt(a.fator))
    assert np.isclose(sig_bt.loc["AAA", "Sharpe_Obs"], sh_zero_esp, atol=1e-12)

    # 2) Avaliando a mesma série (caixa=0) contra rf > 0: excesso nas barras em caixa é -rf < 0
    rf_alinhado = rf_pos.reindex(ret_est.index)
    bs_rf_pos = bootstrap_sharpe(ret_est, rf=rf_alinhado, fator=a.fator, n_amostras=250, seed=42)
    excesso_pos = (ret_est - rf_alinhado).to_numpy()
    sh_pos_esp = float(np.mean(excesso_pos) / np.std(excesso_pos, ddof=1) * np.sqrt(a.fator))
    assert np.isclose(bs_rf_pos["sharpe_obs"], sh_pos_esp, atol=1e-12)
    assert bs_rf_pos["sharpe_obs"] < sig_bt.loc["AAA", "Sharpe_Obs"]


def test_bootstrap_sharpe_sequence_generica_indice_desalinhado_rf_bool_e_retornos_2d():
    """Cobre Sequence customizada, índice parcialmente desalinhado, rf booleano e retornos 2D."""
    idx = pd.date_range("2023-01-02", periods=50, freq="W-MON")
    rng = np.random.default_rng(505)
    ret = pd.Series(rng.normal(0.008, 0.017, len(idx)), index=idx)

    # 1) Sequence genérica (subclasse customizada de collections.abc.Sequence)
    rf_vals = np.linspace(0.0002, 0.0012, len(idx))
    rf_custom = _SequenciaCustom(rf_vals.tolist())
    ref = bootstrap_sharpe(ret, rf=rf_vals, fator=52, n_amostras=200, seed=42)
    assert bootstrap_sharpe(ret, rf=rf_custom, fator=52, n_amostras=200, seed=42) == ref
    assert bootstrap_sharpe(ret.to_numpy(), rf=rf_custom, fator=52, n_amostras=200, seed=42) == ref

    # Sequence genérica contendo bool ou com comprimento incorreto deve ser rejeitada
    with pytest.raises(ValueError):
        bootstrap_sharpe(ret, rf=_SequenciaCustom([True] * len(idx)), fator=52, n_amostras=100, seed=42)
    with pytest.raises(ValueError):
        bootstrap_sharpe(ret, rf=_SequenciaCustom(rf_vals[:-2].tolist()), fator=52, n_amostras=100, seed=42)

    # 2) Índice parcialmente desalinhado: ordem embaralhada + datas extras + datas faltantes (-> 0.0)
    idx_comuns = idx[10:]
    idx_extras = pd.date_range("2026-01-05", periods=5, freq="W-MON")
    rf_desalinhado = pd.Series(
        np.linspace(0.001, 0.003, len(idx_comuns) + len(idx_extras)),
        index=idx_comuns.append(idx_extras),
    ).iloc[::-1]  # ordem invertida para provar alinhamento por rótulo, não por posição

    rf_esperado = rf_desalinhado.reindex(idx).fillna(0.0)
    excesso_esp = (ret - rf_esperado).to_numpy()
    sh_esp = float(np.mean(excesso_esp) / np.std(excesso_esp, ddof=1) * np.sqrt(52))

    res_desal = bootstrap_sharpe(ret, rf=rf_desalinhado, fator=52, n_amostras=200, seed=42)
    res_esp = bootstrap_sharpe(ret, rf=rf_esperado, fator=52, n_amostras=200, seed=42)
    assert np.isclose(res_desal["sharpe_obs"], sh_esp, atol=1e-12)
    assert res_desal == res_esp

    # 3) rf booleano em pd.Index e retornos 2D (lista de listas e ndarray 2D)
    with pytest.raises(ValueError):
        bootstrap_sharpe(ret, rf=pd.Index([False] * len(idx)), fator=52, n_amostras=100, seed=42)
    with pytest.raises(ValueError):
        bootstrap_sharpe([[0.01, 0.02], [0.03, -0.01], [0.02, 0.01]], rf=0.0, fator=52, n_amostras=100, seed=42)
    with pytest.raises(ValueError):
        bootstrap_sharpe(np.ones((20, 1)), rf=0.0, fator=52, n_amostras=100, seed=42)


def test_bootstrap_sharpe_deduplica_indice_rf_duplicado():
    """B3: bootstrap_sharpe deduplica rf.index com keep='last' antes de reindex sem levantar ValueError."""
    idx = pd.date_range("2023-01-02", periods=60, freq="W-MON")
    rng = np.random.default_rng(909)
    ret = pd.Series(rng.normal(0.008, 0.018, len(idx)), index=idx)

    # Cria rf com datas duplicadas (valores antigos devem ser descartados em favor do último)
    idx_dup = idx.append(pd.DatetimeIndex([idx[5], idx[20], idx[40]]))
    vals_dup = np.concatenate([np.full(len(idx), 0.001), np.array([0.004, 0.005, 0.006])])
    rf_dup = pd.Series(vals_dup, index=idx_dup)
    assert rf_dup.index.has_duplicates

    rf_esperado = rf_dup.loc[~rf_dup.index.duplicated(keep="last")]
    res_dup = bootstrap_sharpe(ret, rf=rf_dup, fator=52, n_amostras=300, seed=42)
    res_esp = bootstrap_sharpe(ret, rf=rf_esperado, fator=52, n_amostras=300, seed=42)

    assert np.isfinite(res_dup["sharpe_obs"])
    assert res_dup == res_esp
