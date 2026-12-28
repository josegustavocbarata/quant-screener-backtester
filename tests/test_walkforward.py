"""Testes offline do motor de validação walk-forward out-of-sample (v4.2)."""

from __future__ import annotations

import logging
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
        "listar_mercados",
    }
    assert esperados.issubset(set(financas.__all__))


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

    # Série curta demais para formar ao menos 1 fold (30 < 25 + 10)
    wf = ValidadorWalkForward(
        a_curto,
        config_backtest=ConfigBacktest(estrategia="sma"),
        config_walkforward=ConfigWalkForward(
            janela_treino=25,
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
    janelas = gerar_janelas_walkforward(idx, modo="anchored", janela_treino=40, janela_teste=15, passo=20)
    assert len(janelas) == 3

    for k, j in enumerate(janelas):
        assert j.pos_inicio_treino == 0
        assert j.inicio_treino == idx[0]
        assert j.pos_fim_treino == 40 + k * 20
        assert j.pos_fim_teste - j.pos_inicio_teste == 15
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

    # Confere manualmente no fold 1 que o vencedor realmente maximiza o critério no treino [0:60]
    a_treino1 = _analista_sintetico(close.iloc[:60], open_s.iloc[:60])
    a_treino1.rsi_janela = 7
    mapa_chave = {"sharpe": "sharpe", "retorno_total": "total", "calmar": "calmar", "sortino": "sortino"}
    scores_manuais = {}
    for c in combos:
        bt_m = Backtester(a_treino1, estrategia="sma", custo=0.001, caixa_rende_rf=False, **c)
        r_m = bt_m._rodar_ativo("TEST", min_barras=2)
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
    idx = pd.date_range("2020-01-06", periods=110, freq="W-MON")
    t = np.arange(70, dtype=float)
    osc = 100.0 * np.exp(0.002 * t + 0.25 * np.sin(2.0 * np.pi * t / 12.0))
    precos = np.concatenate([np.full(40, 100.0), osc])
    close = pd.Series(precos, index=idx)
    a = _analista_sintetico(close)
    a.rsi_janela = 5

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=40,
        janela_teste=20,
        passo=30,
        grade_parametros={"sma_curta": [2, 4], "sma_longa": [8, 12]},
        criterio_selecao="retorno_total",
        min_trades_treino=2,
        n_amostras_bootstrap=100,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 2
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

    # 3) WFE consistente com razão anualizada OOS / IS (protegido contra IS <= 0)
    cagr_is_med = res.wfe["retorno_anualizado_is"]
    cagr_oos = res.wfe["retorno_anualizado_oos"]
    assert np.isclose(cagr_oos, res.metricas_oos["cagr"], equal_nan=True)
    if np.isfinite(cagr_is_med) and cagr_is_med > 1e-12:
        assert np.isclose(res.wfe["wfe_retorno"], cagr_oos / cagr_is_med, rtol=1e-10)
    else:
        assert np.isnan(res.wfe["wfe_retorno"])

    sharpe_is_med = res.wfe["sharpe_is_medio"]
    sharpe_oos = res.wfe["sharpe_oos"]
    if np.isfinite(sharpe_is_med) and sharpe_is_med > 1e-12:
        assert np.isclose(res.wfe["wfe_sharpe"], sharpe_oos / sharpe_is_med, rtol=1e-10)
    else:
        assert np.isnan(res.wfe["wfe_sharpe"])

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
    """Garante compatibilidade do motor bar-a-bar (stops, slippage, IR) no walk-forward."""
    close, open_s = _serie_oscilatoria(n=130, seed=55)
    high = np.maximum(close, open_s) * 1.03
    low = np.minimum(close, open_s) * 0.97
    vol = pd.Series(5_000_000.0, index=close.index)
    a = _analista_sintetico(close, open_s, maxima=high, minima=low, volume=vol)
    a.rsi_janela = 7

    cfg_bt = ConfigBacktest(
        estrategia="sma",
        custo=0.001,
        stop_loss=0.08,
        trailing_stop=0.10,
        slippage_base=0.0005,
        impacto_volume=0.05,
        aliquota_ir=0.15,
        caixa_rende_rf=False,
    )
    cfg_wf = ConfigWalkForward(
        modo="anchored",
        janela_treino=50,
        janela_teste=20,
        grade_parametros={"sma_curta": [4, 8], "sma_longa": [14, 22]},
        criterio_selecao="calmar",
        min_trades_treino=1,
        n_amostras_bootstrap=100,
    )
    res = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf).executar_ativo("TEST")
    assert len(res.folds) == 4
    assert len(res.retornos_oos) == 80
    assert np.isfinite(res.curva_patrimonio_oos.iloc[-1])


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

    # Simula feriados distintos: US fechado em alguns dias, B3 fechada em outros
    close_us.iloc[[15, 45, 75, 105]] = np.nan
    open_us.iloc[[15, 45, 75, 105]] = np.nan
    close_br.iloc[[20, 50, 80, 110]] = np.nan
    open_br.iloc[[20, 50, 80, 110]] = np.nan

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
    a.taxas_livres = pd.DataFrame({"AAPL": 0.0, "PETR4.SA": 0.0}, index=idx)

    cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001, caixa_rende_rf=False)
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

    assert "AAPL" in resumo.index
    assert "PETR4.SA" in resumo.index
    assert "CARTEIRA (peso igual)" in resumo.index
    assert wf.carteira_oos is not None
    assert wf.carteira_oos["retornos"].index.is_monotonic_increasing
    assert not wf.carteira_oos["retornos"].index.has_duplicates
    assert np.isfinite(wf.carteira_oos["curva_patrimonio"].iloc[-1])

    df_sig = wf.avaliar_significancia(n_amostras=100, seed=42)
    assert "CARTEIRA (peso igual)" in df_sig.index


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
        janela_treino=36,
        janela_teste=14,
        grade_parametros={"sma_curta": [3, 5, 8], "sma_longa": [12, 18, 24]},
        criterio_selecao="sharpe",
        min_trades_treino=1,
        n_amostras_bootstrap=150,
    )
    wf = ValidadorWalkForward.de_config(a, cfg_bt, cfg_wf)
    resumo = wf.executar()
    assert len(wf.resultados["AAPL"].folds) == 3
    assert len(wf.resultados["PETR4.SA"].folds) == 3
    assert "CARTEIRA (peso igual)" in resumo.index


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
    assert len(wf.resultados["TEST"].folds) == 4
