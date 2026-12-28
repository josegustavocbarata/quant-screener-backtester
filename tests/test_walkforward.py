"""Testes offline do motor de validação walk-forward out-of-sample (v4.2)."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import financas
from financas import (
    AnalistaQuantitativo,
    Backtester,
    ConfigBacktest,
    ConfigWalkForward,
    JanelaWalkForward,
    ResultadoWalkForward,
    ValidadorWalkForward,
    bootstrap_sharpe,
    gerar_janelas_walkforward,
)
from financas.walkforward import (
    _calcular_estabilidade_parametros,
    _calcular_wfe,
    _eh_melhor_candidato,
)


def _analista_sintetico(
    fecho: pd.Series,
    abertura: pd.Series | None = None,
    maxima: pd.Series | None = None,
    minima: pd.Series | None = None,
    volume: pd.Series | None = None,
    rf: pd.Series | None = None,
    ticker: str = "TEST",
    intervalo: str = "1wk",
) -> AnalistaQuantitativo:
    idx = fecho.index
    if abertura is None:
        abertura = fecho.copy()
    a = AnalistaQuantitativo([ticker], periodo="5y", intervalo=intervalo, moeda_base="USD")
    a.moeda_efetiva = "USD"
    a.mercado_de = {ticker: "US"}
    a.moeda_de = {ticker: "USD"}
    a.escala_de = {ticker: 1.0}
    a.dados_precos = pd.DataFrame({ticker: fecho}, index=idx)
    a.dados_abertura = pd.DataFrame({ticker: abertura}, index=idx)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    if maxima is not None:
        a.dados_maxima = pd.DataFrame({ticker: maxima}, index=idx)
        a.maxima_nativa = a.dados_maxima.copy()
    if minima is not None:
        a.dados_minima = pd.DataFrame({ticker: minima}, index=idx)
        a.minima_nativa = a.dados_minima.copy()
    if volume is not None:
        a.dados_volume = pd.DataFrame({ticker: volume}, index=idx)
    if rf is None:
        rf = pd.Series(0.0, index=idx)
    a.taxas_livres = pd.DataFrame({ticker: rf}, index=idx)
    return a


def _serie_oscilatoria(n: int = 160, seed: int = 7) -> tuple[pd.Series, pd.Series]:
    """Gera série de preços com ciclos claros para produzir trades em SMA e RSI."""
    idx = pd.date_range("2020-01-06", periods=n, freq="W-MON")
    t = np.arange(n, dtype=float)
    rng = np.random.default_rng(seed)
    onda = 0.22 * np.sin(2.0 * np.pi * t / 18.0) + 0.08 * np.cos(2.0 * np.pi * t / 9.0)
    tendencia = 0.0025 * t
    ruido = rng.normal(0.0, 0.015, size=n)
    close = pd.Series(100.0 * np.exp(tendencia + onda + ruido), index=idx)
    open_s = close.shift(1).fillna(close.iloc[0]) * (1.0 + rng.normal(0.0, 0.003, size=n))
    return close, open_s


# ------------------------------------------------------------------
# 1. Validação de entradas e contratos públicos
# ------------------------------------------------------------------
def test_api_publica_exporta_walkforward_e_preserva_retrocompatibilidade():
    esperados = {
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
    }
    assert esperados.issubset(set(financas.__all__))
    assert hasattr(financas, "graficos")
    assert financas.__version__ == "4.2.0"


def test_config_walkforward_defaults_e_normalizacao():
    cfg = ConfigWalkForward(modo=" Anchored ", janela_treino=40, janela_teste=12, criterio_selecao=" Sortino ")
    assert cfg.modo == "anchored"
    assert cfg.passo == 12
    assert cfg.criterio_selecao == "sortino"
    assert cfg.min_trades_treino == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"modo": "expanding"},
        {"modo": ""},
        {"criterio_selecao": "omega"},
        {"criterio_selecao": ""},
        {"janela_treino": 0},
        {"janela_treino": 1},
        {"janela_treino": -10},
        {"janela_treino": True},
        {"janela_treino": 12.5},
        {"janela_teste": 0},
        {"janela_teste": -5},
        {"janela_teste": False},
        {"passo": 0},
        {"passo": -1},
        {"passo": 2.5},
        {"min_trades_treino": -1},
        {"min_trades_treino": True},
        {"grade_parametros": {}},
        {"grade_parametros": []},
        {"grade_parametros": {"param_inexistente": [1, 2]}},
        {"grade_parametros": {"sma_curta": []}},
        {"grade_parametros": {"sma_curta": 10}},
        {"grade_parametros": {"sma_curta": "10"}},
        {"grade_parametros": [{}]},
        {"grade_parametros": [{"param_desconhecido": 5}]},
        {"grade_parametros": "sma_curta"},
        {"n_amostras_bootstrap": 0},
        {"n_amostras_bootstrap": -10},
        {"tamanho_bloco_bootstrap": 0},
    ],
)
def test_config_walkforward_rejeita_entradas_invalidas(kwargs):
    with pytest.raises(ValueError):
        ConfigWalkForward(**kwargs)


def test_validador_rejeita_analista_vazio_serie_curta_e_grade_invalida():
    a_vazio = AnalistaQuantitativo(["AAA"], periodo="2y", intervalo="1wk")
    with pytest.raises(ValueError, match="extrair_dados"):
        ValidadorWalkForward(a_vazio)

    close, open_s = _serie_oscilatoria(n=30)
    a_curto = _analista_sintetico(close, open_s)
    # Todas combinações inválidas (sma_curta >= sma_longa)
    with pytest.raises(ValueError, match="combinação"):
        ValidadorWalkForward(
            a_curto,
            config_backtest=ConfigBacktest(estrategia="sma"),
            config_walkforward=ConfigWalkForward(
                janela_treino=20,
                janela_teste=10,
                grade_parametros={"sma_curta": [20, 30], "sma_longa": [10, 15]},
            ),
        )

    # Série curta demais para formar ao menos 1 fold (30 < 35 + 10)
    a_curto.rsi_janela = 5
    wf = ValidadorWalkForward(
        a_curto,
        config_backtest=ConfigBacktest(estrategia="sma"),
        config_walkforward=ConfigWalkForward(
            janela_treino=35,
            janela_teste=10,
            grade_parametros={"sma_curta": [3, 5], "sma_longa": [10, 12]},
        ),
    )
    with pytest.raises(ValueError, match="fold"):
        wf.executar()

    # Conflito entre config_walkforward e kwargs explícitos
    with pytest.raises(ValueError):
        ValidadorWalkForward(
            a_curto,
            config_walkforward=ConfigWalkForward(janela_treino=20, janela_teste=5),
            modo="anchored",
        )


# ------------------------------------------------------------------
# 2. Janelas rolling e anchored + não-sobreposição estrita
# ------------------------------------------------------------------
def test_gerar_janelas_rolling_sem_sobreposicao():
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    janelas = gerar_janelas_walkforward(idx, modo="rolling", janela_treino=40, janela_teste=20)
    assert len(janelas) == 3
    assert all(isinstance(j, JanelaWalkForward) for j in janelas)

    for k, j in enumerate(janelas):
        assert j.fold == k + 1
        assert j.pos_fim_treino - j.pos_inicio_treino == 40
        assert j.pos_fim_teste - j.pos_inicio_teste == 20
        assert j.pos_fim_treino == j.pos_inicio_teste
        assert j.inicio_treino <= j.fim_treino < j.inicio_teste <= j.fim_teste
        if k > 0:
            ant = janelas[k - 1]
            # Em rolling com passo == janela_teste: treino desliza e testes são disjuntos e contíguos
            assert j.pos_inicio_treino == ant.pos_inicio_treino + 20
            assert ant.fim_teste < j.inicio_teste
            assert j.pos_inicio_teste == ant.pos_fim_teste


def test_gerar_janelas_anchored_expande_treino_e_preserva_nao_sobreposicao():
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    janelas = gerar_janelas_walkforward(idx, modo="anchored", janela_treino=40, janela_teste=20, passo=20)
    assert len(janelas) == 3

    for k, j in enumerate(janelas):
        assert j.pos_inicio_treino == 0
        assert j.inicio_treino == idx[0]
        assert j.pos_fim_treino == 40 + k * 20
        assert j.pos_fim_teste - j.pos_inicio_teste == 20
        assert j.fim_treino < j.inicio_teste
        if k > 0:
            assert janelas[k - 1].fim_teste < j.inicio_teste
            assert j.fim_treino > janelas[k - 1].fim_treino


# ------------------------------------------------------------------
# 3. Zero look-ahead bias (invariância estrita a dados futuros)
# ------------------------------------------------------------------
@pytest.mark.parametrize("modo", ["rolling", "anchored"])
@pytest.mark.parametrize("estrategia", ["sma", "rsi", "sma_rsi"])
def test_zero_look_ahead_alteracao_futura_nao_muda_selecao_nem_folds_anteriores(modo, estrategia):
    close, open_s = _serie_oscilatoria(n=140, seed=19)
    a_orig = _analista_sintetico(close, open_s)
    a_orig.rsi_janela = 7

    if estrategia == "rsi":
        grade = {"rsi_entrada": [30.0, 40.0], "rsi_saida": [60.0, 70.0]}
    elif estrategia == "sma":
        grade = {"sma_curta": [3, 6], "sma_longa": [12, 20]}
    else:
        grade = {
            "sma_curta": [3, 6],
            "sma_longa": [12, 18],
            "rsi_entrada": [42.0, 48.0],
            "rsi_saida": [62.0, 70.0],
        }

    cfg_bt = ConfigBacktest(estrategia=estrategia, custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo=modo,
        janela_treino=50,
        janela_teste=20,
        passo=20,
        grade_parametros=grade,
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=100,
    )

    res_orig = ValidadorWalkForward.de_config(a_orig, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res_orig.folds) >= 3

    # Verifica estritamente fim_treino < inicio_teste em todos os folds
    for _, row in res_orig.folds.iterrows():
        assert row["fim_treino"] < row["inicio_teste"]

    # Perturba drasticamente TODOS os preços a partir do inicio_teste do fold 2 (índice 70 em diante)
    corte_fold2_teste = res_orig.folds.iloc[1]["inicio_teste"]
    close_pert = close.copy()
    open_pert = open_s.copy()
    mascara_futuro = close_pert.index >= corte_fold2_teste
    close_pert.loc[mascara_futuro] = close_pert.loc[mascara_futuro] * 4.5
    open_pert.loc[mascara_futuro] = open_pert.loc[mascara_futuro] * 4.5

    a_pert = _analista_sintetico(close_pert, open_pert)
    a_pert.rsi_janela = 7
    res_pert = ValidadorWalkForward.de_config(a_pert, cfg_bt, cfg_wf).executar_ativo("TEST")

    # 1) Fold 1 (IS + OOS completamente antes do corte): tudo deve ser idêntico bit-a-bit
    f1_orig = res_orig.folds.iloc[0]
    f1_pert = res_pert.folds.iloc[0]
    assert f1_orig["parametros"] == f1_pert["parametros"]
    assert np.isclose(f1_orig["score_is"], f1_pert["score_is"], equal_nan=True)
    assert np.isclose(f1_orig["retorno_oos"], f1_pert["retorno_oos"], equal_nan=True)
    assert np.isclose(f1_orig["sharpe_oos"], f1_pert["sharpe_oos"], equal_nan=True)

    # 2) Fold 2 treino (strictly < corte_fold2_teste): seleção de parâmetros e métricas IS idênticas!
    f2_orig = res_orig.folds.iloc[1]
    f2_pert = res_pert.folds.iloc[1]
    assert f2_orig["parametros"] == f2_pert["parametros"]
    assert np.isclose(f2_orig["score_is"], f2_pert["score_is"], equal_nan=True)
    assert f2_orig["trades_is"] == f2_pert["trades_is"]

    # 3) Retornos OOS antes do corte são idênticos
    pd.testing.assert_series_equal(
        res_orig.retornos_oos.loc[res_orig.retornos_oos.index < corte_fold2_teste],
        res_pert.retornos_oos.loc[res_pert.retornos_oos.index < corte_fold2_teste],
    )


def test_oos_inicia_com_estado_zerado_sem_gap_de_treino_para_teste():
    """Na primeira barra do teste (execução na abertura), não pode absorver gap vindo de fim_treino."""
    idx = pd.date_range("2022-01-03", periods=45, freq="W-MON")
    # Tendência estritamente crescente até fim_treino (pos=29), com gap artificial enorme na abertura de pos=30
    close = pd.Series(np.linspace(100.0, 145.0, 45), index=idx)
    open_s = close.copy()
    # Na primeira barra de teste (pos=30), abertura salta +50% acima do close anterior e fecha +5% acima da abertura
    open_s.iloc[30] = close.iloc[29] * 1.50
    close.iloc[30] = open_s.iloc[30] * 1.05

    a = _analista_sintetico(close, open_s)
    a.rsi_janela = 5
    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.0, caixa_rende_rf=False, execucao="abertura")
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=30,
        janela_teste=15,
        grade_parametros={"sma_curta": [3], "sma_longa": [10]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 1
    assert bool(res.folds.iloc[0]["elegivel"]) is True

    # Entra com estado zerado na abertura da barra 30: captura apenas intra (+5%), não o gap (+50%)
    ret_barra_0 = res.retornos_oos.iloc[0]
    assert np.isclose(ret_barra_0, 0.05, atol=1e-12)
    assert isinstance(res, ResultadoWalkForward)

    # Garante equivalência do estado zerado também no motor bar-a-bar (slippage_base > 0 muito pequeno)
    cfg_bt_ev = ConfigBacktest(
        estrategia="sma",
        custo=0.0,
        slippage_base=1e-12,
        caixa_rende_rf=False,
        execucao="abertura",
    )
    res_ev = ValidadorWalkForward.de_config(a, cfg_bt_ev, cfg_wf).executar_ativo("TEST")
    assert np.isclose(res_ev.retornos_oos.iloc[0], 0.05, atol=1e-9)


# ------------------------------------------------------------------
# 4. Seleção determinística na grade e critérios
# ------------------------------------------------------------------
@pytest.mark.parametrize("criterio", ["sharpe", "retorno_total", "calmar", "sortino"])
def test_selecao_deterministica_corresponde_ao_melhor_criterio_no_treino(criterio):
    close, open_s = _serie_oscilatoria(n=120, seed=42)
    a = _analista_sintetico(close, open_s)
    a.rsi_janela = 7

    combos = [
        {"sma_curta": 3, "sma_longa": 10},
        {"sma_curta": 5, "sma_longa": 15},
        {"sma_curta": 8, "sma_longa": 20},
    ]
    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf1 = ConfigWalkForward(
        modo="rolling",
        janela_treino=60,
        janela_teste=20,
        grade_parametros=combos,
        criterio_selecao=criterio,
        min_trades_treino=1,
        n_amostras_bootstrap=100,
    )
    # Mesma grade em ordem invertida deve produzir seleção rigorosamente idêntica (incluindo desempates)
    cfg_wf2 = ConfigWalkForward(
        modo="rolling",
        janela_treino=60,
        janela_teste=20,
        grade_parametros=list(reversed(combos)),
        criterio_selecao=criterio,
        min_trades_treino=1,
        n_amostras_bootstrap=100,
    )

    res1 = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf1).executar_ativo("TEST")
    res2 = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf2).executar_ativo("TEST")

    pd.testing.assert_frame_equal(res1.folds, res2.folds)
    pd.testing.assert_series_equal(res1.retornos_oos, res2.retornos_oos)

    # Confere manualmente no fold 1 que o vencedor realmente maximiza o critério na subjanela IS comum [20:60]
    a_treino1 = _analista_sintetico(close.iloc[:60], open_s.iloc[:60])
    a_treino1.rsi_janela = 7
    mapa_chave = {"sharpe": "sharpe", "retorno_total": "total", "calmar": "calmar", "sortino": "sortino"}
    scores_manuais = {}
    for c in combos:
        bt_m = Backtester(a_treino1, estrategia="sma", custo=0.001, caixa_rende_rf=False, **c)
        r_m = bt_m._rodar_ativo("TEST", min_barras=2, inicio_corte=close.index[19])
        assert r_m is not None
        scores_manuais[tuple(sorted(c.items()))] = r_m["m_est"][mapa_chave[criterio]]

    melhor_score = max(v for v in scores_manuais.values() if np.isfinite(v))
    assert np.isclose(res1.folds.iloc[0]["score_is"], melhor_score, atol=1e-12)


def test_desempate_deterministico_por_ordem_canonica_de_parametros():
    """Se duas combinações tiverem exatamente o mesmo score no treino, o desempate independe da ordem da grade."""
    idx = pd.date_range("2021-01-04", periods=80, freq="W-MON")
    # Série estritamente crescente: qualquer par SMA curta < SMA longa fica 100% comprado após warmup;
    # usando mesmo sma_longa=10, sma_curta=2 e sma_curta=4 geram a mesma sequência exata de retornos!
    close = pd.Series(np.linspace(100.0, 200.0, 80), index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 5
    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.0, caixa_rende_rf=False)

    grade_a = [{"sma_curta": 2, "sma_longa": 10}, {"sma_curta": 4, "sma_longa": 10}]
    grade_b = [{"sma_curta": 4, "sma_longa": 10}, {"sma_curta": 2, "sma_longa": 10}]

    res_a = ValidadorWalkForward.de_config(
        a,
        cfg_bt,
        ConfigWalkForward(
            janela_treino=40,
            janela_teste=20,
            grade_parametros=grade_a,
            criterio_selecao="retorno_total",
            min_trades_treino=1,
            n_amostras_bootstrap=50,
        ),
    ).executar_ativo("TEST")
    res_b = ValidadorWalkForward.de_config(
        a,
        cfg_bt,
        ConfigWalkForward(
            janela_treino=40,
            janela_teste=20,
            grade_parametros=grade_b,
            criterio_selecao="retorno_total",
            min_trades_treino=1,
            n_amostras_bootstrap=50,
        ),
    ).executar_ativo("TEST")

    assert res_a.folds.iloc[0]["parametros"] == {"sma_curta": 2, "sma_longa": 10}
    assert res_b.folds.iloc[0]["parametros"] == {"sma_curta": 2, "sma_longa": 10}


# ------------------------------------------------------------------
# 5. Tratamento de folds sem trades suficientes (`min_trades_treino`)
# ------------------------------------------------------------------
def test_folds_sem_trades_suficientes_caem_para_caixa_com_aviso(caplog):
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    # Série constante -> zero cruzamentos de SMA -> 0 trades em todas as combinações
    close = pd.Series(100.0, index=idx)
    rf = pd.Series(0.002, index=idx)
    a = _analista_sintetico(close, rf=rf)
    a.rsi_janela = 5

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=True)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        grade_parametros={"sma_curta": [3, 5], "sma_longa": [10, 15]},
        criterio_selecao="sharpe",
        min_trades_treino=2,
        n_amostras_bootstrap=50,
    )

    with caplog.at_level(logging.WARNING, logger="financas.walkforward"):
        res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")

    assert len(res.folds) == 3
    assert (res.folds["elegivel"] == False).all()  # noqa: E712
    assert (res.folds["motivo_fallback"] == "min_trades_treino").all()
    assert res.folds["parametros"].isna().all()
    assert res.metricas_oos["folds_validos"] == 0
    assert res.metricas_oos["folds_fallback"] == 3
    # Em fallback com caixa_rende_rf=True, os retornos OOS devem igualar rf exato
    pd.testing.assert_series_equal(res.retornos_oos, rf.iloc[40:], check_names=False)
    assert np.isnan(res.wfe["wfe_retorno"])
    assert np.isnan(res.wfe["wfe_sharpe"])
    assert any("min_trades_treino" in r.message for r in caplog.records)


def test_fallback_parcial_um_fold_sem_trades_e_outros_validos():
    """Fold 1 plano (sem trades) cai para caixa; Fold 2 oscilatório seleciona parâmetros normalmente."""
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    t = np.arange(60, dtype=float)
    osc = 100.0 * np.exp(0.002 * t + 0.25 * np.sin(2.0 * np.pi * t / 10.0))
    precos = np.concatenate([np.full(40, 100.0), osc])
    close = pd.Series(precos, index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 5

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        passo=20,
        grade_parametros={"sma_curta": [2, 4], "sma_longa": [8, 12]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=100,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 3
    assert bool(res.folds.iloc[0]["elegivel"]) is False
    assert bool(res.folds.iloc[1]["elegivel"]) is True
    assert res.folds.iloc[1]["parametros"] is not None
    # Fold 1 ficou em caixa com rf=0 -> retorno OOS = 0.0
    assert np.isclose(res.folds.iloc[0]["retorno_oos"], 0.0, atol=1e-12)


# ------------------------------------------------------------------
# 6. Encadeamento OOS, WFE, estabilidade e significância bootstrap
# ------------------------------------------------------------------
def test_encadeamento_curva_oos_wfe_estabilidade_e_bootstrap():
    close, open_s = _serie_oscilatoria(n=160, seed=101)
    rf = pd.Series(0.0005, index=close.index)
    a = _analista_sintetico(close, open_s, rf=rf)
    a.rsi_janela = 7

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=True)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=60,
        janela_teste=25,
        passo=25,
        grade_parametros={"sma_curta": [4, 8], "sma_longa": [16, 24]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=200,
        seed_bootstrap=123,
    )

    wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf)
    resumo = wf.executar()
    assert "TEST" in resumo.index
    res = wf.resultados["TEST"]

    # 1) Curva OOS encadeada cobre exatamente os 4 folds (4 * 25 = 100 barras) sem datas duplicadas
    assert len(res.folds) == 4
    assert len(res.retornos_oos) == 100
    assert res.retornos_oos.index.is_monotonic_increasing
    assert not res.retornos_oos.index.has_duplicates

    # 2) Encadeamento multiplicativo exato: produto dos (1 + retorno_oos) por fold == curva final
    eq_esperada = (1.0 + res.retornos_oos).cumprod()
    pd.testing.assert_series_equal(res.curva_patrimonio_oos, eq_esperada)
    prod_folds = float(np.prod(1.0 + res.folds["retorno_oos"].to_numpy(dtype=float)))
    assert np.isclose(res.curva_patrimonio_oos.iloc[-1], prod_folds, rtol=1e-10)
    assert np.isclose(res.metricas_oos["retorno_total"], prod_folds - 1.0, rtol=1e-10)

    # 3) WFE consistente com razão anualizada por barra OOS / IS (protegido contra denominador baixo)
    ret_is_med = res.wfe["retorno_anualizado_is"]
    ret_oos_med = res.wfe["retorno_anualizado_oos"]
    assert "wfe_indefinido" in res.wfe
    if np.isfinite(ret_is_med) and ret_is_med >= 0.01:
        assert np.isclose(res.wfe["wfe_retorno"], ret_oos_med / ret_is_med, rtol=1e-10)
    else:
        assert np.isnan(res.wfe["wfe_retorno"])

    sharpe_is_med = res.wfe["sharpe_is_medio"]
    sharpe_oos = res.wfe["sharpe_oos"]
    if np.isfinite(sharpe_is_med) and sharpe_is_med >= 0.1:
        assert np.isclose(res.wfe["wfe_sharpe"], sharpe_oos / sharpe_is_med, rtol=1e-10)
    else:
        assert np.isnan(res.wfe["wfe_sharpe"])
        assert res.wfe["wfe_indefinido"] is True

    # 4) Estabilidade de parâmetros
    estab = res.estabilidade_parametros
    assert estab["n_folds_validos"] == int(res.folds["elegivel"].sum())
    assert 0.0 < estab["frequencia_combinacao_moda"] <= 1.0
    assert 0.0 <= estab["taxa_troca_parametros"] <= 1.0
    assert set(estab["por_parametro"].keys()) == {"sma_curta", "sma_longa"}

    # 5) Significância via bootstrap_sharpe coincide exatamente com chamada direta
    bs_direto = bootstrap_sharpe(
        res.retornos_oos,
        rf=res.rf_oos,
        fator=a.fator,
        n_amostras=200,
        seed=123,
    )
    assert res.significancia_oos == bs_direto

    df_sig = wf.avaliar_significancia(n_amostras=200, seed=123)
    assert "TEST" in df_sig.index
    assert np.isclose(df_sig.loc["TEST", "Sharpe_Obs"], bs_direto["sharpe_obs"], equal_nan=True)
    assert np.isclose(df_sig.loc["TEST", "P_Valor"], bs_direto["p_valor"], equal_nan=True)


def test_passo_menor_que_janela_teste_emite_aviso_e_preserva_indice_unico(caplog):
    close, open_s = _serie_oscilatoria(n=120, seed=11)
    a = _analista_sintetico(close, open_s)
    a.rsi_janela = 7
    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=20,
        passo=10,
        grade_parametros={"sma_curta": [4, 8], "sma_longa": [16, 24]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    with caplog.at_level(logging.WARNING, logger="financas.walkforward"):
        res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")

    assert len(res.folds) == 6
    assert res.retornos_oos.index.is_monotonic_increasing
    assert not res.retornos_oos.index.has_duplicates
    # Cobre exatamente de pos=50 até pos=119 (70 barras únicas)
    assert len(res.retornos_oos) == 70
    assert any("sobrep" in r.message.lower() for r in caplog.records)


def test_walkforward_com_motor_eventos_stops_e_ir():
    """Garante compatibilidade e impacto numérico real de stops, slippage e IR no walk-forward."""
    close, open_s = _serie_oscilatoria(n=130, seed=55)
    # Adiciona deriva de alta moderada para gerar trades lucrativos tributáveis além dos recuos com stop
    fator_alta = pd.Series(np.exp(0.005 * np.arange(len(close))), index=close.index)
    close = close * fator_alta
    open_s = open_s * fator_alta
    high = np.maximum(close, open_s) * 1.03
    low = np.minimum(close, open_s) * 0.97
    vol = pd.Series(5_000_000.0, index=close.index)
    a = _analista_sintetico(close, open_s, maxima=high, minima=low, volume=vol)
    a.rsi_janela = 7

    cfg_wf = ConfigWalkForward(
        modo="anchored",
        janela_treino=50,
        janela_teste=20,
        grade_parametros={"sma_curta": [4, 8], "sma_longa": [14, 22]},
        criterio_selecao="calmar",
        min_trades_treino=1,
        n_amostras_bootstrap=100,
    )
    cfg_base = ConfigBacktest(
        estrategia="sma",
        custo=0.001,
        caixa_rende_rf=False,
    )
    cfg_slip = ConfigBacktest(
        estrategia="sma",
        custo=0.001,
        slippage_base=0.002,
        impacto_volume=0.05,
        caixa_rende_rf=False,
    )
    cfg_full = ConfigBacktest(
        estrategia="sma",
        custo=0.001,
        stop_loss=0.06,
        trailing_stop=0.08,
        slippage_base=0.002,
        impacto_volume=0.05,
        aliquota_ir=0.15,
        caixa_rende_rf=False,
    )

    res_base = ValidadorWalkForward.de_config(a, cfg_base, cfg_wf).executar_ativo("TEST")
    res_slip = ValidadorWalkForward.de_config(a, cfg_slip, cfg_wf).executar_ativo("TEST")
    res_full = ValidadorWalkForward.de_config(a, cfg_full, cfg_wf).executar_ativo("TEST")

    assert len(res_full.folds) == 4
    assert len(res_full.retornos_oos) == 80
    assert res_full.metricas_oos["folds_validos"] > 0
    assert res_full.metricas_oos["trades_total"] > 0
    assert int(res_full.folds["trades_oos"].sum()) > 0
    assert np.isfinite(res_full.curva_patrimonio_oos.iloc[-1])
    assert res_full.curva_patrimonio_oos.iloc[-1] > 0.0

    # Stops e IR devem de fato atuar no cenário completo
    assert res_full.metricas_oos["stops_total"] > 0
    assert res_full.metricas_oos["ir_pago"] > 0.0

    # Slippage positivo altera a curva OOS e reduz o retorno final frente ao baseline com mesma grade fixa
    cfg_wf_fixa = ConfigWalkForward(
        modo="anchored",
        janela_treino=50,
        janela_teste=20,
        grade_parametros={"sma_curta": [4], "sma_longa": [14]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res_fix_base = ValidadorWalkForward.de_config(a, cfg_base, cfg_wf_fixa).executar_ativo("TEST")
    res_fix_slip = ValidadorWalkForward.de_config(a, cfg_slip, cfg_wf_fixa).executar_ativo("TEST")
    res_fix_stops_sem_ir = ValidadorWalkForward.de_config(
        a,
        ConfigBacktest(
            estrategia="sma",
            custo=0.001,
            stop_loss=0.06,
            trailing_stop=0.08,
            aliquota_ir=0.0,
            caixa_rende_rf=False,
        ),
        cfg_wf_fixa,
    ).executar_ativo("TEST")
    res_fix_stops_com_ir = ValidadorWalkForward.de_config(
        a,
        ConfigBacktest(
            estrategia="sma",
            custo=0.001,
            stop_loss=0.06,
            trailing_stop=0.08,
            aliquota_ir=0.15,
            caixa_rende_rf=False,
        ),
        cfg_wf_fixa,
    ).executar_ativo("TEST")
    assert res_fix_slip.curva_patrimonio_oos.iloc[-1] < res_fix_base.curva_patrimonio_oos.iloc[-1]
    assert res_fix_stops_sem_ir.metricas_oos["stops_total"] > 0
    assert not np.allclose(
        res_fix_base.retornos_oos.to_numpy(),
        res_fix_stops_sem_ir.retornos_oos.to_numpy(),
    )
    assert res_fix_stops_com_ir.metricas_oos["ir_pago"] > 0.0
    assert res_fix_stops_com_ir.curva_patrimonio_oos.iloc[-1] < res_fix_stops_sem_ir.curva_patrimonio_oos.iloc[-1]
    assert not np.allclose(res_base.retornos_oos.to_numpy(), res_slip.retornos_oos.to_numpy())
    assert not np.allclose(res_base.retornos_oos.to_numpy(), res_full.retornos_oos.to_numpy())


# ------------------------------------------------------------------
# 7. Multiativo com calendários distintos (B3 x EUA) e fixture offline
# ------------------------------------------------------------------
def test_walkforward_multiativo_calendarios_distintos_b3_e_eua():
    idx = pd.date_range("2020-01-06", periods=130, freq="W-MON")
    close_us, open_us = _serie_oscilatoria(n=130, seed=3)
    close_br, open_br = _serie_oscilatoria(n=130, seed=9)
    close_us.index = idx
    open_us.index = idx
    close_br.index = idx
    open_br.index = idx

    # Simula calendários assimétricos (feriados distintos entre EUA e B3)
    close_us.iloc[[15, 45, 75, 105]] = np.nan
    open_us.iloc[[15, 45, 75, 105]] = np.nan
    close_br.iloc[[20, 50, 80, 95, 110, 120]] = np.nan
    open_br.iloc[[20, 50, 80, 95, 110, 120]] = np.nan

    a = AnalistaQuantitativo(["AAPL", "PETR4.SA"], periodo="5y", intervalo="1wk", moeda_base="USD")
    a.rsi_janela = 7
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAPL": "US", "PETR4.SA": "BR"}
    a.moeda_de = {"AAPL": "USD", "PETR4.SA": "BRL"}
    a.escala_de = {"AAPL": 1.0, "PETR4.SA": 1.0}
    a.dados_precos = pd.DataFrame({"AAPL": close_us, "PETR4.SA": close_br}, index=idx)
    a.dados_abertura = pd.DataFrame({"AAPL": open_us, "PETR4.SA": open_br}, index=idx)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    a.taxas_livres = pd.DataFrame({"AAPL": 0.0008, "PETR4.SA": 0.0020}, index=idx)

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=True)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=20,
        grade_parametros={"sma_curta": [4, 8], "sma_longa": [16, 22]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=100,
    )

    wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf)
    resumo = wf.executar()

    for t in ("AAPL", "PETR4.SA"):
        assert t in resumo.index
        res_t = wf.resultados[t]
        assert res_t.metricas_oos["folds_validos"] > 0
        assert res_t.metricas_oos["trades_total"] > 0
        assert int(res_t.folds["trades_oos"].sum()) > 0
        assert (res_t.rf_oos > 0.0).all()

    assert "CARTEIRA (peso igual)" in resumo.index
    assert wf.carteira_oos is not None
    ret_cart = wf.carteira_oos["retornos"]
    curva_cart = wf.carteira_oos["curva_patrimonio"]
    rf_cart = wf.carteira_oos["rf"]

    assert ret_cart.index.is_monotonic_increasing
    assert not ret_cart.index.has_duplicates
    assert (rf_cart > 0.0).all()

    # Validação numérica exata da composição da carteira sobre a interseção comum [inicio_comum, fim_comum]
    r_us = wf.resultados["AAPL"]
    r_br = wf.resultados["PETR4.SA"]
    inicio_comum = max(r_us.retornos_oos.index[0], r_br.retornos_oos.index[0])
    fim_comum = min(r_us.retornos_oos.index[-1], r_br.retornos_oos.index[-1])
    assert ret_cart.index[0] >= inicio_comum
    assert ret_cart.index[-1] <= fim_comum

    s_us = r_us.retornos_oos.loc[(r_us.retornos_oos.index >= inicio_comum) & (r_us.retornos_oos.index <= fim_comum)]
    s_br = r_br.retornos_oos.loc[(r_br.retornos_oos.index >= inicio_comum) & (r_br.retornos_oos.index <= fim_comum)]
    eq_df = pd.concat(
        {"AAPL": (1.0 + s_us).cumprod(), "PETR4.SA": (1.0 + s_br).cumprod()},
        axis=1,
        sort=True,
    ).ffill().fillna(1.0)
    curva_esperada = eq_df.mean(axis=1)
    pd.testing.assert_series_equal(curva_cart, curva_esperada, atol=1e-12)

    ret_esperado = curva_esperada.pct_change().fillna(0.0)
    ret_esperado.iloc[0] = float(curva_esperada.iloc[0] - 1.0)
    pd.testing.assert_series_equal(ret_cart, ret_esperado, atol=1e-12)
    assert np.isclose(
        resumo.loc["CARTEIRA (peso igual)", "Retorno_OOS_%"],
        (curva_esperada.iloc[-1] - 1.0) * 100.0,
        atol=1e-10,
    )

    df_sig = wf.avaliar_significancia(n_amostras=100, seed=42)
    assert "CARTEIRA (peso igual)" in df_sig.index
    assert np.isfinite(df_sig.loc["CARTEIRA (peso igual)", "Sharpe_Obs"])
    assert df_sig.loc["CARTEIRA (peso igual)", "IC_Inf"] <= df_sig.loc["CARTEIRA (peso igual)", "IC_Sup"]
    assert 0.0 <= df_sig.loc["CARTEIRA (peso igual)", "P_Valor"] <= 1.0


def test_walkforward_com_fixture_offline_sample_prices():
    caminho = Path(__file__).parent / "fixtures" / "sample_prices.csv"
    df = pd.read_csv(caminho, parse_dates=["Date"]).set_index("Date")
    a = AnalistaQuantitativo(["AAPL", "PETR4.SA"], periodo="2y", intervalo="1wk", moeda_base="USD")
    a.rsi_janela = 7
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAPL": "US", "PETR4.SA": "BR"}
    a.moeda_de = {"AAPL": "USD", "PETR4.SA": "BRL"}
    a.escala_de = {"AAPL": 1.0, "PETR4.SA": 1.0}
    a.dados_precos = pd.DataFrame({"AAPL": df["AAPL_Close"], "PETR4.SA": df["PETR4.SA_Close"]}, index=df.index)
    a.dados_abertura = pd.DataFrame({"AAPL": df["AAPL_Open"], "PETR4.SA": df["PETR4.SA_Open"]}, index=df.index)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    a.dados_volume = pd.DataFrame({"AAPL": df["AAPL_Volume"], "PETR4.SA": df["PETR4.SA_Volume"]}, index=df.index)
    a.taxas_livres = pd.DataFrame({"AAPL": 0.0, "PETR4.SA": 0.0}, index=df.index)

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=44,
        janela_teste=12,
        grade_parametros={"sma_curta": [3, 5, 8], "sma_longa": [12, 18, 24]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=150,
    )
    wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf)
    resumo = wf.executar()
    for t in ("AAPL", "PETR4.SA"):
        res_t = wf.resultados[t]
        assert len(res_t.folds) == 3
        assert res_t.metricas_oos["folds_validos"] > 0
        assert res_t.metricas_oos["trades_total"] > 0
        assert int(res_t.folds["trades_oos"].sum()) > 0
        eq_esp = (1.0 + res_t.retornos_oos).cumprod()
        pd.testing.assert_series_equal(res_t.curva_patrimonio_oos, eq_esp, atol=1e-12)
        assert np.isclose(resumo.loc[t, "Retorno_OOS_%"], (eq_esp.iloc[-1] - 1.0) * 100.0, atol=1e-10)
        assert np.isclose(resumo.loc[t, "Sharpe_OOS"], res_t.metricas_oos["sharpe"], equal_nan=True)

    assert "CARTEIRA (peso igual)" in resumo.index
    assert wf.carteira_oos is not None
    assert np.isclose(
        resumo.loc["CARTEIRA (peso igual)", "Retorno_OOS_%"],
        (wf.carteira_oos["curva_patrimonio"].iloc[-1] - 1.0) * 100.0,
        atol=1e-10,
    )


def test_wfe_retorna_nan_quando_is_negativo_sem_sinal_invertido():
    """Quando CAGR/Sharpe IS <= 0, WFE deve ser NaN (evita razão positiva falsa de negativo/negativo)."""
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    t = np.arange(100, dtype=float)
    # Tendência de queda com oscilações que geram trades perdedores no treino
    close = pd.Series(100.0 * np.exp(-0.008 * t + 0.06 * np.sin(2.0 * np.pi * t / 10.0)), index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 5
    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.002, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=25,
        grade_parametros={"sma_curta": [2, 3], "sma_longa": [6, 8]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert res.wfe["retorno_anualizado_is"] <= 0.0
    assert np.isnan(res.wfe["wfe_retorno"])
    assert np.isnan(res.wfe["wfe_sharpe"])


@pytest.mark.parametrize("estrategia", ["sma", "rsi", "sma_rsi"])
def test_grade_parametros_default_funciona_para_todas_estrategias(estrategia):
    close, open_s = _serie_oscilatoria(n=140, seed=31)
    a = _analista_sintetico(close, open_s)
    wf = ValidadorWalkForward(
        a,
        config_backtest=ConfigBacktest(estrategia=estrategia, custo=0.001, caixa_rende_rf=False),
        modo="rolling",
        janela_treino=60,
        janela_teste=20,
        min_trades_treino=0,
        n_amostras_bootstrap=50,
    )
    resumo = wf.executar()
    assert "TEST" in resumo.index
    res = wf.resultados["TEST"]
    assert len(res.folds) == 4
    assert res.metricas_oos["folds_validos"] > 0
    assert res.metricas_oos["trades_total"] > 0
    assert int(res.folds["trades_oos"].sum()) > 0
    assert np.isfinite(res.curva_patrimonio_oos.iloc[-1])
    assert res.curva_patrimonio_oos.iloc[-1] > 0.0
    assert res.folds.loc[res.folds["elegivel"], "parametros"].notna().all()


# ------------------------------------------------------------------
# 8. Regressivos do 2º lote de revisão técnica (A1, A2, M1-M6, B1-B4)
# ------------------------------------------------------------------
def test_encadeamento_continuo_posicao_e_gap_entre_folds_sem_custo_duplicado():
    """A1: sinal contínuo == 1 entre folds paga só 1 entrada e captura gap noturno na fronteira."""
    idx = pd.date_range("2022-01-03", periods=80, freq="W-MON")
    close = pd.Series(100.0 * (1.01 ** np.arange(80)), index=idx)
    open_s = close.shift(1).fillna(close.iloc[0])

    # Na primeira barra do Fold 2 (pos=60), cria gap noturno de +20% e alta intrabarra de +2%
    open_s.iloc[60] = close.iloc[59] * 1.20
    close.iloc[60] = open_s.iloc[60] * 1.02
    # Mantém a tendência crescente após pos=60 sem distorcer os demais gaps
    for k in range(61, 80):
        open_s.iloc[k] = close.iloc[k - 1]
        close.iloc[k] = open_s.iloc[k] * 1.01

    a = _analista_sintetico(close, open_s)
    a.rsi_janela = 5
    custo = 0.01
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        passo=20,
        grade_parametros={"sma_curta": [2], "sma_longa": [8]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )

    for cfg_bt in (
        ConfigBacktest(estrategia="sma", custo=custo, caixa_rende_rf=False, execucao="abertura"),
        ConfigBacktest(
            estrategia="sma",
            custo=custo,
            slippage_base=1e-12,
            caixa_rende_rf=False,
            execucao="abertura",
        ),
    ):
        res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
        assert len(res.folds) == 2
        assert res.metricas_oos["trades_total"] == 1
        assert int(res.folds.iloc[0]["trades_oos"]) == 1
        assert int(res.folds.iloc[1]["trades_oos"]) == 0

        # Na fronteira Fold 1 -> Fold 2 (pos=60), captura gap (+20%) e intra (+2%) sem pagar custo
        esperado_fronteira = close.iloc[60] / close.iloc[59] - 1.0
        assert np.isclose(res.retornos_oos.loc[idx[60]], esperado_fronteira, atol=1e-9)

        # Patrimônio final OOS equivale a entrar uma única vez na abertura de pos=40 e segurar até pos=79
        eq_esperada_final = (1.0 - custo) * (close.iloc[79] / open_s.iloc[40])
        assert np.isclose(res.curva_patrimonio_oos.iloc[-1], eq_esperada_final, rtol=1e-8)


def test_encadeamento_continuo_ir_prejuizo_acumulado_mes_e_custo_aquisicao():
    """A2: carrega equity, prejuizo_acumulado, vendas mensais e custo de aquisição sem partir meses."""
    # Frequência diária para que a fronteira entre Fold 1 e Fold 2 caia no meio do mesmo mês calendário
    idx = pd.bdate_range("2023-01-02", periods=90)
    precos = np.full(90, 100.0, dtype=float)
    # Treino [0:50]: oscilação que gera trades válidos
    for k in range(50):
        precos[k] = 100.0 + 15.0 * np.sin(2.0 * np.pi * k / 10.0)
    # Fold 1 OOS [50:70]: sobe para entrar, depois cai forte gerando saída com prejuízo (cria prejuízo acumulado)
    # e entra novamente em tendência perto da fronteira (pos=68..69) levando custo_aquisicao aberto para o Fold 2
    for k in range(50, 56):
        precos[k] = 100.0 + 3.0 * (k - 49)  # sobe até 118
    for k in range(56, 63):
        precos[k] = 118.0 - 6.0 * (k - 55)  # cai até 76 -> sai com prejuízo relevante!
    for k in range(63, 70):
        precos[k] = 76.0 + 5.0 * (k - 62)  # volta a subir até 111 -> reentra comprado antes da fronteira
    # Fold 2 OOS [70:90]: continua subindo e depois realiza lucro no mesmo mês da fronteira + mês seguinte
    for k in range(70, 78):
        precos[k] = 111.0 + 5.0 * (k - 69)  # sobe até 151
    for k in range(78, 84):
        precos[k] = 151.0 - 8.0 * (k - 77)  # cai para 103 -> fecha posição com lucro que compensa prejuízo do Fold 1
    for k in range(84, 90):
        precos[k] = 103.0 + 4.0 * (k - 83)

    close = pd.Series(precos, index=idx)
    open_s = close.shift(1).fillna(close.iloc[0])
    a = _analista_sintetico(close, open_s, intervalo="1d")
    a.rsi_janela = 4

    cfg_bt = ConfigBacktest(
        estrategia="sma",
        sma_curta=2,
        sma_longa=5,
        custo=0.001,
        caixa_rende_rf=False,
        execucao="abertura",
        capital_inicial=100_000.0,
        aliquota_ir=0.15,
        isencao_mensal_ir=20_000.0,
    )
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=20,
        passo=20,
        grade_parametros={"sma_curta": [2], "sma_longa": [5]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )

    res_wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res_wf.folds) == 2

    # Com grade fixa de 1 combinação, a simulação OOS contínua deve coincidir exatamente com Backtester único
    bt_ref = Backtester.de_config(a, cfg_bt)
    res_ref = bt_ref._rodar_ativo("TEST", min_barras=1, inicio_corte=idx[49])
    assert res_ref is not None

    pd.testing.assert_series_equal(res_wf.retornos_oos, res_ref["estrategia"], atol=1e-12)
    assert np.isclose(res_wf.metricas_oos["ir_pago"], res_ref["ir_pago"], atol=1e-10)


def test_validacao_janela_treino_contra_max_warmup():
    """M1: ValidadorWalkForward exige janela_treino - max_warmup >= 20 na configuração."""
    close, open_s = _serie_oscilatoria(n=100, seed=17)
    a = _analista_sintetico(close, open_s)
    a.rsi_janela = 5

    # max_warmup = 15 (sma_longa=15); 30 - 15 = 15 < 20 -> deve rejeitar
    with pytest.raises(ValueError, match="max_warmup|aquecimento|janela_treino"):
        ValidadorWalkForward(
            a,
            config_backtest=ConfigBacktest(estrategia="sma"),
            config_walkforward=ConfigWalkForward(
                janela_treino=30,
                janela_teste=10,
                grade_parametros={"sma_curta": [3], "sma_longa": [10, 15]},
            ),
        )

    # max_warmup = 25 (atr_janela=25 com atr_mult ativo); 40 - 25 = 15 < 20 -> deve rejeitar
    with pytest.raises(ValueError, match="max_warmup|aquecimento|janela_treino"):
        ValidadorWalkForward(
            a,
            config_backtest=ConfigBacktest(estrategia="sma", atr_mult=2.0),
            config_walkforward=ConfigWalkForward(
                janela_treino=40,
                janela_teste=10,
                grade_parametros={"sma_curta": [3], "sma_longa": [10], "atr_janela": [14, 25]},
            ),
        )

    # Exatamente 20 barras úteis (35 - 15 == 20) -> deve aceitar
    wf_ok = ValidadorWalkForward(
        a,
        config_backtest=ConfigBacktest(estrategia="sma"),
        config_walkforward=ConfigWalkForward(
            janela_treino=35,
            janela_teste=10,
            grade_parametros={"sma_curta": [3], "sma_longa": [10, 15]},
        ),
    )
    assert wf_ok is not None


def test_janela_is_comum_para_todos_candidatos_da_grade():
    """M1: todos os candidatos da grade são avaliados sobre a mesma subjanela IS [max_warmup:janela_treino]."""
    idx = pd.date_range("2021-01-04", periods=65, freq="W-MON")
    # Barras 0..24: forte queda seguida de reversão (se sma_longa=5 for avaliado antes de pos=25, pega esse ruído)
    # Barras 25..64: tendência estritamente crescente (tanto sma_longa=5 quanto sma_longa=25 ficam 100% comprados)
    precos = np.empty(65, dtype=float)
    precos[:12] = np.linspace(100.0, 200.0, 12)
    precos[12:25] = np.linspace(200.0, 110.0, 13)
    precos[25:] = np.linspace(120.0, 250.0, 40)

    close = pd.Series(precos, index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 4

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.0, caixa_rende_rf=False, execucao="fechamento")
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=45,
        janela_teste=20,
        grade_parametros=[
            {"sma_curta": 2, "sma_longa": 5},
            {"sma_curta": 2, "sma_longa": 25},
        ],
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")

    # Compara score_is com a avaliação manual na subjanela comum idx[25:45] (inicio_corte = idx[24])
    a_tr = _analista_sintetico(close.iloc[:45])
    a_tr.rsi_janela = 4
    bt_5 = Backtester(
        a_tr,
        estrategia="sma",
        sma_curta=2,
        sma_longa=5,
        custo=0.0,
        caixa_rende_rf=False,
        execucao="fechamento",
    )
    r_5_comum = bt_5._rodar_ativo("TEST", min_barras=2, inicio_corte=idx[24])
    r_5_sem_corte = bt_5._rodar_ativo("TEST", min_barras=2)
    assert r_5_comum is not None and r_5_sem_corte is not None
    # Garante que sem janela comum os retornos seriam distintos
    assert not np.isclose(r_5_comum["m_est"]["total"], r_5_sem_corte["m_est"]["total"], atol=1e-4)

    # O score_is registrado no fold 1 deve ser exatamente o da janela comum idx[25:45]
    assert np.isclose(res.folds.iloc[0]["score_is"], r_5_comum["m_est"]["total"], atol=1e-12)


def test_rolling_oos_preserva_ewm_e_maquina_de_estados_sem_reiniciar():
    """B4: modo rolling usa contexto causal idx[:pos_fim_teste] no OOS para não reiniciar RSI/estado."""
    idx = pd.date_range("2021-01-04", periods=80, freq="W-MON")
    precos = np.full(80, 100.0, dtype=float)
    # Barras 0..10: queda acentuada derruba RSI < 35 (entra comprado: estado=1)
    precos[:11] = np.linspace(100.0, 60.0, 11)
    # Barras 11..79: leve oscilação lateral/altista mantendo RSI sempre entre 40 e 65
    # (nunca dispara nova entrada < 35 nem saída > 75!)
    for k in range(11, 80):
        precos[k] = precos[k - 1] * (1.006 if k % 2 == 1 else 0.996)

    close = pd.Series(precos, index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 5

    # Confirma que a série completa mantém estado == 1 em todo o período [40:70]
    bt_full = Backtester(
        a,
        estrategia="rsi",
        sma_curta=2,
        sma_longa=6,
        rsi_entrada=30.0,
        rsi_saida=75.0,
        custo=0.0,
        caixa_rende_rf=False,
        execucao="fechamento",
    )
    pos_full = bt_full._posicao(close)
    assert (pos_full.iloc[39:70] == 1.0).all()

    cfg_bt = ConfigBacktest(
        estrategia="rsi",
        sma_curta=2,
        sma_longa=6,
        custo=0.0,
        caixa_rende_rf=False,
        execucao="fechamento",
    )
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=15,
        passo=15,
        grade_parametros={"rsi_entrada": [30.0], "rsi_saida": [75.0]},
        criterio_selecao="retorno_total",
        min_trades_treino=0,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 2

    # Se Fold 2 reiniciasse o estado em pos=15 (após a queda de 0..10), ficaria zerado (retorno 0.0)!
    # Com contexto causal idx[:pos_fim_teste], mantém posição aberta no Fold 2 com retornos iguais ao ativo.
    ret_fold2 = res.retornos_oos.loc[idx[55:70]]
    ret_ativo_fold2 = close.pct_change().loc[idx[55:70]]
    pd.testing.assert_series_equal(ret_fold2, ret_ativo_fold2, atol=1e-12)


def test_ordenacao_segura_com_none_na_grade_e_estabilidade():
    """M2: None em grade_parametros (ex.: stop_loss=[None, 0.05]) não lança TypeError."""
    # 1) Diretamente em _calcular_estabilidade_parametros com empate entre None e 0.05
    estab = _calcular_estabilidade_parametros(
        [
            {"sma_curta": 3, "sma_longa": 10, "stop_loss": 0.05},
            {"sma_curta": 3, "sma_longa": 10, "stop_loss": None},
        ]
    )
    assert estab["n_folds_validos"] == 2
    assert estab["combinacao_mais_frequente"]["stop_loss"] is None
    assert estab["por_parametro"]["stop_loss"]["moda"] is None

    # 2) Desempate completo em ValidadorWalkForward (série crescente onde stop nunca dispara -> empate exato)
    idx = pd.date_range("2021-01-04", periods=80, freq="W-MON")
    close = pd.Series(np.linspace(100.0, 200.0, 80), index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 5

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.0, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        grade_parametros={"sma_curta": [3], "sma_longa": [10], "stop_loss": [0.05, None]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 2
    assert res.folds.iloc[0]["parametros"]["stop_loss"] is None
    assert res.estabilidade_parametros["por_parametro"]["stop_loss"]["moda"] is None


def test_wfe_usa_apenas_folds_elegiveis_e_piso_denominador_com_wfe_indefinido():
    """M3: WFE compara IS e OOS apenas sobre folds elegíveis e aplica piso material no denominador."""
    # 1) Teste direto: denominador Sharpe IS positivo porém abaixo do piso 0.1 -> wfe_indefinido=True
    df_piso = pd.DataFrame(
        [
            {
                "fold": 1,
                "elegivel": True,
                "n_barras_treino": 50,
                "n_barras_is": 30,
                "n_barras_teste": 20,
                "retorno_medio_barra_is": 0.002,
                "retorno_medio_barra_oos": 0.001,
                "cagr_is": 0.10,
                "sharpe_is": 0.05,
                "sharpe_oos": 0.50,
            }
        ]
    )
    ret_oos_1 = pd.Series([0.001, 0.003] * 10, index=pd.date_range("2022-01-03", periods=20, freq="W-MON"))
    rf_oos_1 = pd.Series(0.0, index=ret_oos_1.index)
    wfe_piso = _calcular_wfe(
        df_piso,
        retornos_oos=ret_oos_1,
        rf_oos=rf_oos_1,
        datas_elegiveis=ret_oos_1.index,
        fator=52,
    )
    assert np.isnan(wfe_piso["wfe_sharpe"])
    assert wfe_piso["wfe_indefinido"] is True

    # 2) Fold 1 fallback com RF alto (+0.8%/barra) NÃO pode contaminar o OOS usado na WFE do Fold 2 elegível
    idx = pd.date_range("2020-01-06", periods=80, freq="W-MON")
    t = np.arange(40, dtype=float)
    # Fold 1 treino [0:40] plano (0 trades -> fallback), Fold 2 treino [20:60] com forte alta + oscilação
    subida = 100.0 * np.exp(0.03 * t + 0.04 * np.sin(2.0 * np.pi * t / 6.0))
    precos = np.concatenate([np.full(40, 100.0), subida])
    close = pd.Series(precos, index=idx)
    rf = pd.Series(0.0, index=idx)
    # RF distinto apenas na janela OOS do Fold 1 (pos=40..59), mantendo excesso positivo no treino do Fold 2
    rf.iloc[40:60] = 0.008
    a = _analista_sintetico(close, rf=rf)
    a.rsi_janela = 4

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.0, caixa_rende_rf=True, execucao="fechamento")
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        passo=20,
        grade_parametros={"sma_curta": [2], "sma_longa": [6]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 2
    assert bool(res.folds.iloc[0]["elegivel"]) is False
    assert bool(res.folds.iloc[1]["elegivel"]) is True

    # retorno_medio_barra_oos da WFE deve coincidir com a média APENAS do Fold 2 (pos=60..79)
    media_fold2 = float(res.retornos_oos.iloc[20:].mean())
    media_todos = float(res.retornos_oos.mean())
    assert not np.isclose(media_fold2, media_todos, atol=1e-4)
    assert np.isclose(res.wfe["retorno_medio_barra_oos"], media_fold2, atol=1e-12)
    assert np.isclose(res.wfe["retorno_anualizado_oos"], media_fold2 * a.fator, atol=1e-12)
    assert res.wfe["wfe_indefinido"] is False
    assert np.isfinite(res.wfe["wfe_retorno"])
    assert np.isfinite(res.wfe["wfe_sharpe"])


@pytest.mark.parametrize("criterio", ["calmar", "sortino"])
def test_calmar_e_sortino_ranqueiam_retorno_positivo_sem_drawdown_como_inf(criterio):
    """M4: candidato com ganho positivo e drawdown/downside zero recebe +inf no ranqueamento (não NaN)."""
    idx = pd.date_range("2021-01-04", periods=60, freq="W-MON")
    # Série estritamente crescente: retorno positivo todo período, max_dd == 0 e desvio_neg == 0
    close = pd.Series(100.0 * (1.015 ** np.arange(60)), index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 4

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.0, caixa_rende_rf=False, execucao="fechamento")
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        grade_parametros={"sma_curta": [2], "sma_longa": [8]},
        criterio_selecao=criterio,
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 1
    assert bool(res.folds.iloc[0]["elegivel"]) is True
    assert res.folds.iloc[0]["parametros"] == {"sma_curta": 2, "sma_longa": 8}
    assert math.isinf(res.folds.iloc[0]["score_is"]) and res.folds.iloc[0]["score_is"] > 0


def test_carteira_oos_trunca_em_fim_comum_sem_preencher_fold_faltante():
    """M5: carteira OOS trunca em fim_comum = min(ultimo_indice) quando um ativo tem menos folds."""
    idx = pd.date_range("2020-01-06", periods=130, freq="W-MON")
    close_us, open_us = _serie_oscilatoria(n=130, seed=13)
    close_br, open_br = _serie_oscilatoria(n=130, seed=29)
    close_us.index = idx
    open_us.index = idx
    close_br.index = idx
    open_br.index = idx

    # B3 tem 18 feriados a mais -> forma 1 fold OOS a menos que AAPL (termina antes!)
    feriados_br = list(range(5, 125, 7))
    close_br.iloc[feriados_br] = np.nan
    open_br.iloc[feriados_br] = np.nan

    a = AnalistaQuantitativo(["AAPL", "PETR4.SA"], periodo="5y", intervalo="1wk", moeda_base="USD")
    a.rsi_janela = 6
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAPL": "US", "PETR4.SA": "BR"}
    a.moeda_de = {"AAPL": "USD", "PETR4.SA": "BRL"}
    a.escala_de = {"AAPL": 1.0, "PETR4.SA": 1.0}
    a.dados_precos = pd.DataFrame({"AAPL": close_us, "PETR4.SA": close_br}, index=idx)
    a.dados_abertura = pd.DataFrame({"AAPL": open_us, "PETR4.SA": open_br}, index=idx)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    a.taxas_livres = pd.DataFrame({"AAPL": 0.0, "PETR4.SA": 0.0}, index=idx)

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=20,
        grade_parametros={"sma_curta": [3, 6], "sma_longa": [12, 18]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf)
    wf.executar()

    fim_aapl = wf.resultados["AAPL"].retornos_oos.index[-1]
    fim_petr = wf.resultados["PETR4.SA"].retornos_oos.index[-1]
    assert fim_petr < fim_aapl
    assert wf.carteira_oos is not None
    fim_comum = min(fim_aapl, fim_petr)
    assert wf.carteira_oos["retornos"].index[-1] <= fim_comum


def test_carteira_oos_bloqueia_moedas_mistas_em_modo_local():
    """M6: moeda_efetiva == 'local' com ativos BRL e USD bloqueia agregação da carteira."""
    close_us, open_us = _serie_oscilatoria(n=100, seed=5)
    close_br, open_br = _serie_oscilatoria(n=100, seed=8)
    idx = close_us.index
    close_br.index = idx
    open_br.index = idx

    a = AnalistaQuantitativo(["AAPL", "PETR4.SA"], periodo="5y", intervalo="1wk", moeda_base="local")
    a.rsi_janela = 6
    a.moeda_efetiva = "local"
    a.mercado_de = {"AAPL": "US", "PETR4.SA": "BR"}
    a.moeda_de = {"AAPL": "USD", "PETR4.SA": "BRL"}
    a.escala_de = {"AAPL": 1.0, "PETR4.SA": 1.0}
    a.dados_precos = pd.DataFrame({"AAPL": close_us, "PETR4.SA": close_br}, index=idx)
    a.dados_abertura = pd.DataFrame({"AAPL": open_us, "PETR4.SA": open_br}, index=idx)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    a.taxas_livres = pd.DataFrame({"AAPL": 0.0, "PETR4.SA": 0.0}, index=idx)

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=45,
        janela_teste=20,
        grade_parametros={"sma_curta": [3, 6], "sma_longa": [12, 16]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf)
    with pytest.raises(ValueError, match="moeda"):
        wf.executar()

    # Já dois ativos da MESMA moeda em modo local (ambos BRL) devem funcionar normalmente
    a_brl = AnalistaQuantitativo(["PETR4.SA", "VALE3.SA"], periodo="5y", intervalo="1wk", moeda_base="local")
    a_brl.rsi_janela = 6
    a_brl.moeda_efetiva = "local"
    a_brl.mercado_de = {"PETR4.SA": "BR", "VALE3.SA": "BR"}
    a_brl.moeda_de = {"PETR4.SA": "BRL", "VALE3.SA": "BRL"}
    a_brl.escala_de = {"PETR4.SA": 1.0, "VALE3.SA": 1.0}
    a_brl.dados_precos = pd.DataFrame({"PETR4.SA": close_br, "VALE3.SA": close_us}, index=idx)
    a_brl.dados_abertura = pd.DataFrame({"PETR4.SA": open_br, "VALE3.SA": open_us}, index=idx)
    a_brl.precos_nativos = a_brl.dados_precos.copy()
    a_brl.abertura_nativa = a_brl.dados_abertura.copy()
    a_brl.taxas_livres = pd.DataFrame({"PETR4.SA": 0.0, "VALE3.SA": 0.0}, index=idx)

    wf_brl = ValidadorWalkForward.de_config(a_brl, cfg_bt, cfg_wf)
    resumo_brl = wf_brl.executar()
    assert "CARTEIRA (peso igual)" in resumo_brl.index


def test_gerar_janelas_rejeita_passo_maior_que_janela_teste():
    """B1: gerar_janelas_walkforward rejeita passo > janela_teste para evitar lacunas OOS."""
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    with pytest.raises(ValueError, match="passo"):
        gerar_janelas_walkforward(idx, modo="rolling", janela_treino=40, janela_teste=10, passo=15)


def test_trades_oos_total_deduplicado_quando_passo_menor_que_janela_teste():
    """B2: com passo < janela_teste, trades_oos_total é contado pós-deduplicação sem dobrar sobreposição."""
    close, open_s = _serie_oscilatoria(n=120, seed=11)
    a = _analista_sintetico(close, open_s)
    a.rsi_janela = 6

    cfg_bt = ConfigBacktest(estrategia="sma", sma_curta=3, sma_longa=10, custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=20,
        passo=10,
        grade_parametros={"sma_curta": [3], "sma_longa": [10]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")

    # Com grade fixa de 1 combinação, o total deduplicado deve igualar o backtest contínuo único
    bt_ref = Backtester.de_config(a, cfg_bt)
    res_ref = bt_ref._rodar_ativo("TEST", min_barras=1, inicio_corte=close.index[49])
    assert res_ref is not None
    assert res.metricas_oos["trades_total"] == int(res_ref["trades"])
    assert res.metricas_oos["trades_total"] < int(res.folds["trades_oos"].sum())


def test_buy_and_hold_verifica_coluna_ticker_em_dados_abertura():
    """B3: dados_abertura não vazio mas sem a coluna do ticker não lança KeyError nem zera 1ª barra BH."""
    idx = pd.date_range("2021-01-04", periods=80, freq="W-MON")
    close_aapl = pd.Series(100.0 * (1.01 ** np.arange(80)), index=idx)
    close_petr = pd.Series(50.0 * (1.02 ** np.arange(80)), index=idx)

    a = AnalistaQuantitativo(["AAPL", "PETR4.SA"], periodo="3y", intervalo="1wk", moeda_base="USD")
    a.rsi_janela = 5
    a.moeda_efetiva = "USD"
    a.mercado_de = {"AAPL": "US", "PETR4.SA": "BR"}
    a.moeda_de = {"AAPL": "USD", "PETR4.SA": "BRL"}
    a.escala_de = {"AAPL": 1.0, "PETR4.SA": 1.0}
    a.dados_precos = pd.DataFrame({"AAPL": close_aapl, "PETR4.SA": close_petr}, index=idx)
    # dados_abertura tem APENAS AAPL (não vazio, porém sem PETR4.SA)
    a.dados_abertura = pd.DataFrame({"AAPL": close_aapl}, index=idx)
    a.precos_nativos = a.dados_precos.copy()
    a.abertura_nativa = a.dados_abertura.copy()
    a.taxas_livres = pd.DataFrame({"AAPL": 0.0, "PETR4.SA": 0.0}, index=idx)

    custo = 0.001
    cfg_bt = ConfigBacktest(estrategia="sma", custo=custo, caixa_rende_rf=False, execucao="abertura")
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        grade_parametros={"sma_curta": [3], "sma_longa": [10]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("PETR4.SA")
    # Sem coluna de abertura para PETR4.SA, BH usa retorno close-to-close (+2%) na 1ª barra com custo
    esperado_bh0 = (1.0 - custo) * (1.0 + 0.02) - 1.0
    assert np.isclose(res.retornos_bh_oos.iloc[0], esperado_bh0, atol=1e-12)

    # Backtester direto (vetorizado e eventos) também deve checar ticker in dados_abertura.columns sem KeyError
    res_bt = Backtester.de_config(a, cfg_bt)._rodar_ativo("PETR4.SA", min_barras=1, inicio_corte=idx[39])
    assert res_bt is not None
    assert np.isclose(res_bt["bh"].iloc[0], esperado_bh0, atol=1e-12)

    cfg_bt_ev = ConfigBacktest(
        estrategia="sma",
        custo=custo,
        slippage_base=1e-12,
        caixa_rende_rf=False,
        execucao="abertura",
    )
    res_bt_ev = Backtester.de_config(a, cfg_bt_ev)._rodar_ativo("PETR4.SA", min_barras=1, inicio_corte=idx[39])
    assert res_bt_ev is not None
    assert np.isclose(res_bt_ev["bh"].iloc[0], esperado_bh0, atol=1e-12)


# ------------------------------------------------------------------
# 9. Regressivos do Lote C (cobertura completa de bordas e contratos)
# ------------------------------------------------------------------
def test_grade_com_none_em_stops_e_atr_mult():
    """Grade misturando None e valores numéricos em stop_loss/trailing_stop/atr_mult roda sem TypeError."""
    close, open_s = _serie_oscilatoria(n=130, seed=21)
    high = np.maximum(close, open_s) * 1.03
    low = np.minimum(close, open_s) * 0.97
    a = _analista_sintetico(close, open_s, maxima=high, minima=low)
    a.rsi_janela = 6

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    grade_dict = {
        "sma_curta": [4, 6],
        "sma_longa": [14],
        "stop_loss": [None, 0.05],
        "trailing_stop": [None, 0.08],
        "atr_mult": [None, 2.0],
    }
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=20,
        grade_parametros=grade_dict,
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 4
    assert res.metricas_oos["folds_validos"] > 0
    assert res.metricas_oos["trades_total"] > 0
    assert np.isfinite(res.curva_patrimonio_oos.iloc[-1])

    # Também valida lista de dicionários com valores None explícitos
    grade_lista = [
        {"sma_curta": 4, "sma_longa": 14, "stop_loss": None, "atr_mult": None},
        {"sma_curta": 4, "sma_longa": 14, "stop_loss": 0.05, "atr_mult": 2.0},
    ]
    res_lista = ValidadorWalkForward.de_config(
        a,
        cfg_bt,
        ConfigWalkForward(
            modo="rolling",
            janela_treino=50,
            janela_teste=20,
            grade_parametros=grade_lista,
            criterio_selecao="retorno_total",
            min_trades_treino=1,
            n_amostras_bootstrap=50,
        ),
    ).executar_ativo("TEST")
    assert res_lista.metricas_oos["folds_validos"] > 0
    assert "stop_loss" in res_lista.estabilidade_parametros["por_parametro"]


def test_motivos_fallback_warmup_insuficiente_score_nao_finito_e_falha_oos(monkeypatch, caplog):
    """Cobre explicitamente os motivos warmup_insuficiente, score_nao_finito e falha OOS."""
    idx = pd.date_range("2020-01-06", periods=80, freq="W-MON")
    rf = pd.Series(0.001, index=idx)

    # 1) score_nao_finito: preço constante + min_trades_treino=0 + criterio='sharpe' -> std=0 -> score=NaN
    close_const = pd.Series(100.0, index=idx)
    a_const = _analista_sintetico(close_const, rf=rf)
    a_const.rsi_janela = 5
    cfg_bt_rf = ConfigBacktest(estrategia="sma", custo=0.0, caixa_rende_rf=True)
    cfg_wf_score = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        grade_parametros={"sma_curta": [3], "sma_longa": [10]},
        criterio_selecao="sharpe",
        min_trades_treino=0,
        n_amostras_bootstrap=50,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="financas.walkforward"):
        res_score = ValidadorWalkForward.de_config(a_const, cfg_bt_rf, cfg_wf_score).executar_ativo("TEST")
    assert (res_score.folds["elegivel"] == False).all()  # noqa: E712
    assert (res_score.folds["motivo_fallback"] == "score_nao_finito").all()
    pd.testing.assert_series_equal(res_score.retornos_oos, rf.iloc[40:], check_names=False)
    assert any("score_nao_finito" in r.message for r in caplog.records)

    # 2) warmup_insuficiente: (a) chamada direta com sub_treino curto (<= max_warmup) e (b) IS retorna None
    close_osc, open_osc = _serie_oscilatoria(n=80, seed=12)
    a_osc = _analista_sintetico(close_osc, open_osc, rf=rf)
    a_osc.rsi_janela = 5
    wf_wu = ValidadorWalkForward.de_config(a_osc, cfg_bt_rf, cfg_wf_score)
    sub_curto = _analista_sintetico(close_osc.iloc[:8], open_osc.iloc[:8], rf=rf.iloc[:8])
    params_wu, cfg_wu, res_wu, score_wu, motivo_wu = wf_wu._otimizar_fold("TEST", sub_curto)
    assert params_wu is None and cfg_wu is None and res_wu is None
    assert np.isnan(score_wu)
    assert motivo_wu == "warmup_insuficiente"

    orig_rodar = Backtester._rodar_ativo

    def _rodar_is_none(self, ticker, *args, **kwargs):
        if kwargs.get("pos_ef_override") is None:
            return None
        return orig_rodar(self, ticker, *args, **kwargs)

    monkeypatch.setattr(Backtester, "_rodar_ativo", _rodar_is_none)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="financas.walkforward"):
        res_wu_full = wf_wu.executar_ativo("TEST")
    assert (res_wu_full.folds["elegivel"] == False).all()  # noqa: E712
    assert (res_wu_full.folds["motivo_fallback"] == "warmup_insuficiente").all()
    assert any("warmup_insuficiente" in r.message for r in caplog.records)

    # 3) falha_oos (Lote B: simulação OOS contínua retorna None -> ValueError explícito)
    def _rodar_oos_none(self, ticker, *args, **kwargs):
        if kwargs.get("pos_ef_override") is not None:
            return None
        return orig_rodar(self, ticker, *args, **kwargs)

    monkeypatch.setattr(Backtester, "_rodar_ativo", _rodar_oos_none)
    with pytest.raises(ValueError, match="falha ao simular série OOS contínua"):
        wf_wu.executar_ativo("TEST")


def test_walkforward_execucao_fechamento_vetorizado_e_eventos():
    """Valida execucao='fechamento' contra Backtester de referência e BH close-to-close."""
    close, open_s = _serie_oscilatoria(n=100, seed=41)
    # Gap artificial na 1ª barra OOS não deve afetar execucao='fechamento' nem BH close-to-close
    open_s = open_s.copy()
    open_s.iloc[50] = close.iloc[49] * 1.40

    a = _analista_sintetico(close, open_s)
    a.rsi_janela = 6
    custo = 0.002
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=25,
        passo=25,
        grade_parametros={"sma_curta": [4], "sma_longa": [14]},
        criterio_selecao="retorno_total",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )

    for slippage in (0.0, 1e-12):
        cfg_bt = ConfigBacktest(
            estrategia="sma",
            sma_curta=4,
            sma_longa=14,
            custo=custo,
            slippage_base=slippage,
            caixa_rende_rf=False,
            execucao="fechamento",
        )
        res_wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
        res_ref = Backtester.de_config(a, cfg_bt)._rodar_ativo("TEST", min_barras=1, inicio_corte=close.index[49])
        assert res_ref is not None
        assert res_wf.metricas_oos["folds_validos"] == 2
        assert res_wf.metricas_oos["trades_total"] > 0
        pd.testing.assert_series_equal(res_wf.retornos_oos, res_ref["estrategia"], atol=1e-11)

        r_bruto_0 = float(close.iloc[50] / close.iloc[49] - 1.0)
        esperado_bh_0 = (1.0 - custo) * (1.0 + r_bruto_0) - 1.0
        assert np.isclose(res_wf.retornos_bh_oos.iloc[0], esperado_bh_0, atol=1e-12)


def test_passo_maior_que_janela_teste_rejeitado_conforme_lote_b():
    """Lote B: passo > janela_teste é rejeitado em ConfigWalkForward, ValidadorWalkForward e gerar_janelas."""
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    close, open_s = _serie_oscilatoria(n=100, seed=15)
    a = _analista_sintetico(close, open_s)

    with pytest.raises(ValueError, match="passo"):
        ConfigWalkForward(janela_treino=40, janela_teste=10, passo=11)
    with pytest.raises(ValueError, match="passo"):
        ValidadorWalkForward(a, janela_treino=40, janela_teste=10, passo=11)
    with pytest.raises(ValueError, match="passo"):
        gerar_janelas_walkforward(idx, modo="rolling", janela_treino=40, janela_teste=10, passo=11)


def test_eh_melhor_candidato_desempate_intermediario():
    """Valida todos os níveis de desempate em _eh_melhor_candidato (score -> sharpe -> total -> chave)."""
    chave_a = (("sma_curta", 3), ("sma_longa", 10))
    chave_b = (("sma_curta", 5), ("sma_longa", 10))
    chave_none = (("sma_curta", 3), ("stop_loss", None))
    chave_float = (("sma_curta", 3), ("stop_loss", 0.05))

    # 1) Primeiro candidato sempre vence
    assert _eh_melhor_candidato(1.0, 0.5, 0.1, chave_a, None) is True

    # 2) Score maior vence (incluindo +inf sobre finito)
    melhor_base = (1.0, 0.5, 0.1, chave_a)
    assert _eh_melhor_candidato(1.5, 0.1, 0.01, chave_b, melhor_base) is True
    assert _eh_melhor_candidato(math.inf, 0.1, 0.01, chave_b, melhor_base) is True
    assert _eh_melhor_candidato(0.9, 5.0, 2.0, chave_a, melhor_base) is False

    # 3) Empate no score (dentro de 1e-12 ou ambos +inf): desempata por Sharpe
    assert _eh_melhor_candidato(1.0 + 1e-13, 0.8, 0.05, chave_b, melhor_base) is True
    assert _eh_melhor_candidato(1.0, 0.4, 0.99, chave_a, melhor_base) is False
    melhor_inf = (math.inf, 1.2, 0.2, chave_a)
    assert _eh_melhor_candidato(math.inf, 1.8, 0.1, chave_b, melhor_inf) is True
    # Sharpe finito vence Sharpe NaN
    assert _eh_melhor_candidato(1.0, 0.1, 0.05, chave_b, (1.0, math.nan, 0.5, chave_a)) is True

    # 4) Empate no score e no Sharpe: desempata por retorno total
    assert _eh_melhor_candidato(1.0, 0.5 + 1e-13, 0.25, chave_b, melhor_base) is True
    assert _eh_melhor_candidato(1.0, 0.5, 0.05, chave_a, melhor_base) is False
    # Total finito vence total NaN quando score e sharpe empatam
    assert _eh_melhor_candidato(1.0, 0.5, -0.1, chave_b, (1.0, 0.5, math.nan, chave_a)) is True

    # 5) Empate total (score, sharpe e total): desempata pela chave canónica (None < numérico)
    assert _eh_melhor_candidato(1.0, 0.5, 0.1, chave_a, (1.0, 0.5, 0.1, chave_b)) is True
    assert _eh_melhor_candidato(1.0, 0.5, 0.1, chave_b, (1.0, 0.5, 0.1, chave_a)) is False
    assert _eh_melhor_candidato(1.0, 0.5, 0.1, chave_none, (1.0, 0.5, 0.1, chave_float)) is True
    assert _eh_melhor_candidato(1.0, 0.5, 0.1, chave_float, (1.0, 0.5, 0.1, chave_none)) is False


def test_executar_falha_parcial_de_ticker_e_avaliar_significancia_antes_de_executar(caplog):
    """Testa falha parcial de ticker em executar() (1 válido e 2 válidos) e erro antes de executar()."""
    idx = pd.date_range("2020-01-06", periods=100, freq="W-MON")
    c1, o1 = _serie_oscilatoria(n=100, seed=5)
    c2, o2 = _serie_oscilatoria(n=100, seed=11)
    c_curto = pd.Series(np.nan, index=idx)
    c_curto.iloc[-20:] = np.linspace(10.0, 12.0, 20)
    c1.index = idx
    o1.index = idx
    c2.index = idx
    o2.index = idx

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=45,
        janela_teste=20,
        grade_parametros={"sma_curta": [3, 6], "sma_longa": [12, 16]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=50,
    )

    # Caso 1: 1 ticker válido + 1 ticker curto -> sucesso parcial sem carteira + erro antes de executar()
    a_parcial = AnalistaQuantitativo(["LONGO", "CURTO"], periodo="3y", intervalo="1wk", moeda_base="USD")
    a_parcial.rsi_janela = 6
    a_parcial.moeda_efetiva = "USD"
    a_parcial.mercado_de = {"LONGO": "US", "CURTO": "US"}
    a_parcial.moeda_de = {"LONGO": "USD", "CURTO": "USD"}
    a_parcial.escala_de = {"LONGO": 1.0, "CURTO": 1.0}
    a_parcial.dados_precos = pd.DataFrame({"LONGO": c1, "CURTO": c_curto}, index=idx)
    a_parcial.dados_abertura = pd.DataFrame({"LONGO": o1, "CURTO": c_curto}, index=idx)
    a_parcial.precos_nativos = a_parcial.dados_precos.copy()
    a_parcial.abertura_nativa = a_parcial.dados_abertura.copy()
    a_parcial.taxas_livres = pd.DataFrame({"LONGO": 0.0, "CURTO": 0.0}, index=idx)

    wf_parcial = ValidadorWalkForward.de_config(a_parcial, cfg_bt, cfg_wf)
    with pytest.raises(ValueError, match="executar"):
        wf_parcial.avaliar_significancia()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="financas.walkforward"):
        resumo_1 = wf_parcial.executar()
    assert list(resumo_1.index) == ["LONGO"]
    assert wf_parcial.carteira_oos is None
    assert any("CURTO" in r.message for r in caplog.records)

    # Caso 2: 2 tickers válidos + 1 ticker curto -> gera carteira apenas com os 2 válidos
    a_tri = AnalistaQuantitativo(["A", "B", "CURTO"], periodo="3y", intervalo="1wk", moeda_base="USD")
    a_tri.rsi_janela = 6
    a_tri.moeda_efetiva = "USD"
    a_tri.mercado_de = {"A": "US", "B": "US", "CURTO": "US"}
    a_tri.moeda_de = {"A": "USD", "B": "USD", "CURTO": "USD"}
    a_tri.escala_de = {"A": 1.0, "B": 1.0, "CURTO": 1.0}
    a_tri.dados_precos = pd.DataFrame({"A": c1, "B": c2, "CURTO": c_curto}, index=idx)
    a_tri.dados_abertura = pd.DataFrame({"A": o1, "B": o2, "CURTO": c_curto}, index=idx)
    a_tri.precos_nativos = a_tri.dados_precos.copy()
    a_tri.abertura_nativa = a_tri.dados_abertura.copy()
    a_tri.taxas_livres = pd.DataFrame({"A": 0.0, "B": 0.0, "CURTO": 0.0}, index=idx)

    wf_tri = ValidadorWalkForward.de_config(a_tri, cfg_bt, cfg_wf)
    resumo_2 = wf_tri.executar()
    assert set(resumo_2.index) == {"A", "B", "CARTEIRA (peso igual)"}
    assert wf_tri.carteira_oos is not None


def test_validador_walkforward_parametros_default():
    """M1: ValidadorWalkForward(analista) com parâmetros default (janela_treino=60) instancia e executa."""
    cfg_default = ConfigWalkForward()
    assert cfg_default.janela_treino == 60
    assert cfg_default.janela_teste == 13
    assert cfg_default.passo == 13

    close, open_s = _serie_oscilatoria(n=120, seed=77)
    janelas_default = gerar_janelas_walkforward(close.index)
    assert len(janelas_default) > 0
    assert janelas_default[0].pos_fim_treino == 60

    a = _analista_sintetico(close, open_s)
    wf = ValidadorWalkForward(a)
    assert wf.config_walkforward.janela_treino == 60

    resumo = wf.executar()
    assert "TEST" in resumo.index
    res = wf.resultados["TEST"]
    assert len(res.folds) == len(janelas_default)
    assert len(res.retornos_oos) == len(janelas_default) * cfg_default.janela_teste
    assert np.isfinite(res.curva_patrimonio_oos.iloc[-1])
    assert res.curva_patrimonio_oos.iloc[-1] > 0.0
