"""Testes de fumaça offline da interface Streamlit (`app.py`) e artefatos de deploy."""

from __future__ import annotations

import ast
import importlib.util
import py_compile
import re
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
import yaml

import financas
from financas import (
    AnalistaQuantitativo,
    Backtester,
    ConfigAnalise,
    ConfigBacktest,
    ConfigWalkForward,
    ValidadorWalkForward,
)

RAIZ_REPO = Path(__file__).resolve().parent.parent
APP_PATH = RAIZ_REPO / "app.py"
STREAMLIT_CFG_PATH = RAIZ_REPO / ".streamlit" / "config.toml"
REQUIREMENTS_PATH = RAIZ_REPO / "requirements.txt"
PYPROJECT_PATH = RAIZ_REPO / "pyproject.toml"
KEEPALIVE_WF_PATH = RAIZ_REPO / ".github" / "workflows" / "keep-alive-streamlit.yml"


def _carregar_modulo_app() -> Any:
    if "app" in sys.modules:
        return sys.modules["app"]
    spec = importlib.util.spec_from_file_location("app", APP_PATH)
    assert spec is not None and spec.loader is not None
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["app"] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def _analista_sintetico(
    tickers: list[str],
    *,
    n_barras: int = 120,
    intervalo: str = "1wk",
    seed: int = 42,
) -> AnalistaQuantitativo:
    """Constrói `AnalistaQuantitativo` offline com preços oscilatórios sintéticos e screener pronto."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-03", periods=n_barras, freq="W-MON")
    t = np.arange(n_barras, dtype=float)

    precos: dict[str, pd.Series] = {}
    aberturas: dict[str, pd.Series] = {}
    maximas: dict[str, pd.Series] = {}
    minimas: dict[str, pd.Series] = {}
    volumes: dict[str, pd.Series] = {}

    for i, ticker in enumerate(tickers):
        fase = i * 1.1
        onda = 0.18 * np.sin(2.0 * np.pi * t / (16.0 + 2.0 * i) + fase)
        tend = (0.002 + 0.0005 * i) * t
        ruido = rng.normal(0.0, 0.015, size=n_barras)
        close = pd.Series(100.0 * np.exp(tend + onda + ruido), index=idx)
        open_s = close.shift(1).fillna(close.iloc[0]) * (1.0 + rng.normal(0.0, 0.003, size=n_barras))
        high_s = np.maximum(close, open_s) * 1.015
        low_s = np.minimum(close, open_s) * 0.985
        precos[ticker] = close
        aberturas[ticker] = open_s
        maximas[ticker] = high_s
        minimas[ticker] = low_s
        volumes[ticker] = pd.Series(1_000_000.0, index=idx)

    analista = AnalistaQuantitativo(tickers, periodo="3y", intervalo=intervalo, moeda_base="USD", usar_cache=False)
    analista.moeda_efetiva = "USD"
    analista.mercado_de = {tk: "US" for tk in tickers}
    analista.moeda_de = {tk: "USD" for tk in tickers}
    analista.escala_de = {tk: 1.0 for tk in tickers}
    analista.dados_precos = pd.DataFrame(precos, index=idx)
    analista.dados_abertura = pd.DataFrame(aberturas, index=idx)
    analista.dados_maxima = pd.DataFrame(maximas, index=idx)
    analista.dados_minima = pd.DataFrame(minimas, index=idx)
    analista.precos_nativos = analista.dados_precos.copy()
    analista.abertura_nativa = analista.dados_abertura.copy()
    analista.maxima_nativa = analista.dados_maxima.copy()
    analista.minima_nativa = analista.dados_minima.copy()
    analista.dados_volume = pd.DataFrame(volumes, index=idx)
    analista.precos_benchmarks = pd.DataFrame({"^GSPC": precos[tickers[0]] * 0.98}, index=idx)
    analista.retornos = analista.dados_precos.pct_change().iloc[1:]
    analista.taxas_livres = pd.DataFrame({tk: pd.Series(0.0005, index=idx) for tk in tickers}, index=idx)
    analista.dados_fundamentos = pd.DataFrame(
        {
            "Moeda_Orig": ["USD"] * len(tickers),
            "Volume_Medio": [1_000_000.0] * len(tickers),
            "Market_Cap_Bi": [100.0 + 10.0 * i for i in range(len(tickers))],
            "PE": [20.0] * len(tickers),
            "PB": [4.0] * len(tickers),
            "ROE_%": [18.0] * len(tickers),
        },
        index=tickers,
    )
    analista.processar_screener()
    return analista


class _FakeContext:
    """Context manager mínimo para `st.sidebar`, `st.columns`, `st.tabs`, `st.expander` e `st.spinner`."""

    def __init__(self, st_stub: _FakeStreamlit) -> None:
        self._st = st_stub

    def __enter__(self) -> _FakeStreamlit:
        return self._st

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._st, name)


class _FakeStreamlit:
    """Stub determinístico de Streamlit para testar o fluxo de `app.main()` sem servidor nem rede."""

    def __init__(self, *, button_clicks: set[str] | None = None) -> None:
        self.session_state: dict[str, Any] = {}
        self.button_clicks = set(button_clicks or ())
        self.page_config: dict[str, Any] | None = None
        self.tab_labels: list[str] = []
        self.charts_rendered: list[go.Figure] = []
        self.errors: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.metrics: list[tuple[str, Any]] = []
        self.metric_helps: dict[str, Any] = {}
        self.sidebar = _FakeContext(self)

    def cache_data(self, **_kwargs: Any) -> Any:
        def _decorator(fn: Any) -> Any:
            return fn

        return _decorator

    def set_page_config(self, **kwargs: Any) -> None:
        self.page_config = kwargs

    def title(self, _text: str) -> None:
        pass

    def header(self, _text: str) -> None:
        pass

    def subheader(self, _text: str) -> None:
        pass

    def caption(self, _text: str) -> None:
        pass

    def markdown(self, _text: str) -> None:
        pass

    def divider(self) -> None:
        pass

    def info(self, text: str) -> None:
        self.infos.append(text)

    def warning(self, text: str) -> None:
        self.warnings.append(text)

    def error(self, text: str) -> None:
        self.errors.append(text)

    def metric(self, label: str, value: Any, **kwargs: Any) -> None:
        self.metrics.append((label, value))
        if "help" in kwargs:
            self.metric_helps[label] = kwargs["help"]

    def dataframe(self, _df: Any, **_kwargs: Any) -> None:
        pass

    def download_button(self, **_kwargs: Any) -> bool:
        return False

    def plotly_chart(self, fig: go.Figure, **_kwargs: Any) -> None:
        self.charts_rendered.append(fig)

    def expander(self, _label: str, **_kwargs: Any) -> _FakeContext:
        return _FakeContext(self)

    def spinner(self, _text: str) -> _FakeContext:
        return _FakeContext(self)

    def columns(self, spec: int | list[Any]) -> list[_FakeContext]:
        n = spec if isinstance(spec, int) else len(spec)
        return [_FakeContext(self) for _ in range(n)]

    def tabs(self, labels: list[str]) -> list[_FakeContext]:
        self.tab_labels = list(labels)
        return [_FakeContext(self) for _ in labels]

    def selectbox(self, _label: str, options: list[Any], index: int = 0, **_kwargs: Any) -> Any:
        return options[index]

    def text_area(self, _label: str, value: str = "", key: str | None = None, **_kwargs: Any) -> str:
        if key is not None and key in self.session_state:
            return str(self.session_state[key])
        return value

    def text_input(self, _label: str, value: str = "", **_kwargs: Any) -> str:
        return value

    def number_input(self, _label: str, value: int | float = 0, **_kwargs: Any) -> int | float:
        return value

    def checkbox(self, _label: str, value: bool = False, **_kwargs: Any) -> bool:
        return value

    def button(self, label: str, key: str | None = None, **_kwargs: Any) -> bool:
        return (label in self.button_clicks) or (key is not None and key in self.button_clicks)


# ------------------------------------------------------------------
# 1. Compilação, importação e contrato estrito com a API pública
# ------------------------------------------------------------------
def test_app_compila_e_importa_sem_rede() -> None:
    compiled = py_compile.compile(str(APP_PATH), doraise=True)
    assert compiled is not None
    app_mod = _carregar_modulo_app()
    assert callable(app_mod.main)
    assert callable(app_mod.obter_figuras_screener)
    assert callable(app_mod.obter_figuras_backtest)


def test_app_consome_exclusivamente_api_publica_financas() -> None:
    arvore = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    publicos = set(financas.__all__)

    for node in ast.walk(arvore):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "financas" or alias.name.startswith("financas."):
                    assert alias.name == "financas", f"Import privado proibido: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            modulo = node.module or ""
            if modulo == "financas" or modulo.startswith("financas."):
                assert modulo == "financas", f"Submódulo interno importado diretamente: {modulo}"
                for alias in node.names:
                    assert alias.name in publicos, f"Símbolo não exportado em financas.__all__: {alias.name}"


def test_sem_caminhos_absolutos_do_sistema_nos_entregaveis() -> None:
    padrao_abs = re.compile(r"(?:[A-Za-z]:\\|/Users/|/home/|/root/)")
    for arquivo in (APP_PATH, STREAMLIT_CFG_PATH, REQUIREMENTS_PATH, KEEPALIVE_WF_PATH):
        conteudo = arquivo.read_text(encoding="utf-8")
        assert not padrao_abs.search(conteudo), f"Caminho absoluto encontrado em {arquivo.name}"


# ------------------------------------------------------------------
# 2. Contratos de parsers e construtores de configuração
# ------------------------------------------------------------------
def test_parsers_e_construtores_de_config() -> None:
    app_mod = _carregar_modulo_app()

    assert app_mod.parsear_tickers("aapl, petr4.sa;\n AAPL  msft ") == ["AAPL", "PETR4.SA", "MSFT"]
    assert app_mod.parsear_tickers("   ") == []
    assert app_mod.parsear_lista_numerica("5, 10, 15, 10", tipo=int) == [5, 10, 15]
    assert app_mod.parsear_lista_numerica("25.5, 30", tipo=float) == [25.5, 30.0]
    assert app_mod.parsear_taxas_manuais("brl=11.5, INR = 6.5") == {"BRL": 11.5, "INR": 6.5}

    with pytest.raises(ValueError):
        app_mod.parsear_lista_numerica("5.5", tipo=int)
    with pytest.raises(ValueError):
        app_mod.parsear_taxas_manuais("BRL_SEM_IGUAL")

    cfg_a = app_mod.montar_config_analise(tickers=["AAPL", "PETR4.SA"], periodo="5y", intervalo="1wk")
    assert isinstance(cfg_a, ConfigAnalise)
    assert cfg_a.tickers == ["AAPL", "PETR4.SA"]

    cfg_bt = app_mod.montar_config_backtest(
        estrategia="sma",
        custo_pct=0.10,
        slippage_base_pct=0.05,
        stop_loss_pct=0.0,
        trailing_stop_pct=8.0,
        atr_mult=2.5,
        aliquota_ir_pct=15.0,
        isencao_mensal_ir=20_000.0,
    )
    assert isinstance(cfg_bt, ConfigBacktest)
    assert np.isclose(cfg_bt.custo, 0.001)
    assert np.isclose(cfg_bt.slippage_base, 0.0005)
    assert cfg_bt.stop_loss is None
    assert np.isclose(cfg_bt.trailing_stop or 0.0, 0.08)
    assert np.isclose(cfg_bt.aliquota_ir, 0.15)

    grade = app_mod.montar_grade_walkforward("sma", sma_curta_texto="5, 10", sma_longa_texto="20, 30")
    cfg_wf = app_mod.montar_config_walkforward(
        modo="rolling",
        janela_treino=60,
        janela_teste=13,
        passo=0,
        grade_parametros=grade,
        tamanho_bloco_bootstrap=0,
    )
    assert isinstance(cfg_wf, ConfigWalkForward)
    assert cfg_wf.passo == 13
    assert cfg_wf.tamanho_bloco_bootstrap is None


# ------------------------------------------------------------------
# 3. Guardas para None, séries vazias e contratos de gráficos/KPIs
# ------------------------------------------------------------------
def test_guardas_none_e_series_vazias() -> None:
    app_mod = _carregar_modulo_app()

    assert app_mod.formatar_numero(None) == "N/D"
    assert app_mod.formatar_numero(np.nan) == "N/D"
    assert app_mod.formatar_numero(np.inf) == "N/D"
    assert app_mod.formatar_numero(12.345, sufixo="%") == "12.35%"
    assert app_mod.preparar_figura_plotly(None) is None

    # Analista vazio (antes de extrair_dados)
    vazio = AnalistaQuantitativo(["AAPL"], usar_cache=False)
    figs_vazio = app_mod.obter_figuras_screener(vazio)
    assert all(fig is None for fig in figs_vazio.values())
    assert app_mod.resumo_kpis_screener(vazio)["n_ativos"] == 0
    assert app_mod.resumo_kpis_backtest(None)["rotulo"] == "N/D"
    assert app_mod.resumo_kpis_walkforward(None)["rotulo"] == "N/D"
    assert app_mod.obter_figuras_backtest(vazio, None) == {"ativo": None, "carteira": None, "unificado": None}
    assert app_mod.grafico_walkforward_curva() is None
    assert app_mod.grafico_walkforward_folds(None) is None
    assert app_mod.grafico_bootstrap_ic(pd.DataFrame()) is None

    bs_vazio = app_mod.calcular_bootstrap_manual(pd.Series(dtype=float))
    assert np.isnan(bs_vazio["sharpe_obs"])
    assert np.isnan(bs_vazio["p_valor"])


def test_formatar_moeda_efetiva_e_metric_tooltip(monkeypatch: pytest.MonkeyPatch) -> None:
    app_mod = _carregar_modulo_app()

    # Moeda explícita
    assert app_mod.formatar_moeda_efetiva("BRL") == ("BRL", "BRL")
    assert app_mod.formatar_moeda_efetiva("usd") == ("USD", "usd")
    assert app_mod.formatar_moeda_efetiva(None) == ("N/D", None)

    # Moeda original/nativa homogênea, mista e sem coluna Moeda_Orig
    df_brl = pd.DataFrame({"Moeda_Orig": ["BRL", "BRL"]}, index=["PETR4.SA", "VALE3.SA"])
    assert app_mod.formatar_moeda_efetiva("moeda original de cada ativo", df_brl) == (
        "Original (BRL)",
        "moeda original de cada ativo",
    )

    df_misto = pd.DataFrame({"Moeda_Orig": ["BRL", "USD"]}, index=["PETR4.SA", "AAPL"])
    assert app_mod.formatar_moeda_efetiva("moeda original de cada ativo", df_misto) == (
        "Original (mista)",
        "moeda original de cada ativo",
    )

    df_sem_col = pd.DataFrame({"Sharpe": [1.0]}, index=["AAPL"])
    assert app_mod.formatar_moeda_efetiva("moeda original de cada ativo", df_sem_col) == (
        "Auto (nativa)",
        "moeda original de cada ativo",
    )

    # Renderização do card na aba 1 com moeda local homogênea e tooltip completo
    a_local = _analista_sintetico(["PETR4.SA", "VALE3.SA"], n_barras=80)
    a_local.moeda_efetiva = "local"
    a_local.screener["Moeda_Orig"] = "BRL"

    st_stub = _FakeStreamlit()
    monkeypatch.setattr(app_mod, "st", st_stub)
    app_mod._render_aba_screener(a_local)

    assert ("Moeda efetiva", "Original (BRL)") in st_stub.metrics
    assert st_stub.metric_helps["Moeda efetiva"] == "moeda original de cada ativo"


def test_contratos_ui_com_1_ativo_e_2_ativos_offline() -> None:
    app_mod = _carregar_modulo_app()

    # 1 ativo: correlação e carteira devem ser None sem exceção
    a1 = _analista_sintetico(["AAPL"], n_barras=90)
    figs_sc1 = app_mod.obter_figuras_screener(a1)
    assert isinstance(figs_sc1["risco_retorno"], go.Figure)
    assert isinstance(figs_sc1["drawdown"], go.Figure)
    assert isinstance(figs_sc1["ativo"], go.Figure)
    assert figs_sc1["correlacao"] is None
    assert figs_sc1["correlacao_movel"] is None

    bt1 = Backtester.de_config(a1, ConfigBacktest(estrategia="sma", sma_curta=5, sma_longa=15, custo=0.001))
    bt1.executar()
    figs_bt1 = app_mod.obter_figuras_backtest(a1, bt1)
    assert isinstance(figs_bt1["ativo"], go.Figure)
    assert figs_bt1["carteira"] is None

    # 2 ativos com série muito curta para correlação móvel (janela semanal padrão = 12): retorna None com segurança
    a_curto = _analista_sintetico(["AAPL", "MSFT"], n_barras=8)
    figs_curto = app_mod.obter_figuras_screener(a_curto, par_correlacao=("AAPL", "MSFT"))
    assert isinstance(figs_curto["correlacao"], go.Figure)
    assert figs_curto["correlacao_movel"] is None

    # 2 ativos com histórico completo: Screener + Backtest + Walk-Forward + Bootstrap
    a2 = _analista_sintetico(["AAPL", "MSFT"], n_barras=120)
    figs_sc2 = app_mod.obter_figuras_screener(a2, par_correlacao=("AAPL", "MSFT"))
    assert isinstance(figs_sc2["correlacao"], go.Figure)
    assert isinstance(figs_sc2["correlacao_movel"], go.Figure)

    cfg_bt = ConfigBacktest(estrategia="sma", sma_curta=5, sma_longa=15, custo=0.001, slippage_base=0.0005)
    bt2 = Backtester.de_config(a2, cfg_bt)
    bt2.executar()
    _, bts_comp = Backtester.comparar_estrategias(a2, custo=0.001, sma_curta=5, sma_longa=15)
    figs_bt2 = app_mod.obter_figuras_backtest(
        a2,
        bt2,
        ticker_alvo="AAPL",
        bts_comparativo=bts_comp,
        alvo_unificado="CARTEIRA",
    )
    assert isinstance(figs_bt2["ativo"], go.Figure)
    assert isinstance(figs_bt2["carteira"], go.Figure)
    assert isinstance(figs_bt2["unificado"], go.Figure)

    cfg_wf = ConfigWalkForward(
        modo="rolling",
        janela_treino=50,
        janela_teste=12,
        grade_parametros={"sma_curta": [5, 10], "sma_longa": [15, 25]},
        min_trades_treino=1,
        n_amostras_bootstrap=100,
        seed_bootstrap=42,
    )
    wf = ValidadorWalkForward.de_config(a2, cfg_bt, cfg_wf)
    wf.executar()
    df_sig_wf = wf.avaliar_significancia(n_amostras=100, seed=42)

    assert isinstance(app_mod.grafico_walkforward_curva(carteira_oos=wf.carteira_oos), go.Figure)
    assert isinstance(app_mod.grafico_walkforward_curva(resultado=wf.resultados["AAPL"]), go.Figure)
    assert isinstance(app_mod.grafico_walkforward_folds(wf.resultados["AAPL"]), go.Figure)
    assert isinstance(app_mod.grafico_bootstrap_ic(df_sig_wf), go.Figure)
    assert app_mod.resumo_kpis_walkforward(wf)["rotulo"] == "CARTEIRA (peso igual)"


# ------------------------------------------------------------------
# 4. Fluxo completo de `app.main()` com Streamlit stubado (sem rede)
# ------------------------------------------------------------------
def test_main_executa_fluxo_completo_offline_com_stub_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    app_mod = _carregar_modulo_app()
    analista_fake = _analista_sintetico(["AAPL", "MSFT"], n_barras=110)

    # 1) Primeiro carregamento (sem clique): renderiza onboarding sem chamar rede
    st_inicial = _FakeStreamlit()
    monkeypatch.setattr(app_mod, "st", st_inicial)
    app_mod.main()
    assert st_inicial.page_config is not None
    assert st_inicial.errors == []
    assert any("Carregar / Atualizar Dados" in msg for msg in st_inicial.infos)

    # 2) Fluxo completo clicando nos botões das 3 abas com extração mockada
    st_ativo = _FakeStreamlit(
        button_clicks={
            "Carregar / Atualizar Dados",
            "btn_executar_bt",
            "btn_executar_wf",
        }
    )
    monkeypatch.setattr(app_mod, "st", st_ativo)
    monkeypatch.setattr(
        app_mod,
        "executar_analise_cached",
        lambda *_args, **_kwargs: (analista_fake, analista_fake.screener),
    )

    # Reduz amostras bootstrap para execução rápida no teste de fumaça
    orig_number_input = st_ativo.number_input

    def _fast_number_input(label: str, value: int | float = 0, **kwargs: Any) -> int | float:
        if "Amostras" in label:
            return 100
        if "Janela de treino" in label:
            return 60
        return orig_number_input(label, value=value, **kwargs)

    st_ativo.number_input = _fast_number_input  # type: ignore[method-assign]

    app_mod.main()

    assert st_ativo.errors == []
    assert len(st_ativo.tab_labels) == 3
    assert "Screener" in st_ativo.tab_labels[0]
    assert "Backtest" in st_ativo.tab_labels[1]
    assert "Walk-Forward" in st_ativo.tab_labels[2]
    assert len(st_ativo.charts_rendered) >= 6


# ------------------------------------------------------------------
# 5. Validação dos arquivos de deploy (.streamlit, requirements, workflow)
# ------------------------------------------------------------------
def test_streamlit_config_compativel_com_streamlit_cloud() -> None:
    assert STREAMLIT_CFG_PATH.is_file()
    cfg = tomllib.loads(STREAMLIT_CFG_PATH.read_text(encoding="utf-8"))
    assert "theme" in cfg
    assert cfg["server"]["headless"] is True
    assert cfg["server"]["port"] == 8501
    assert cfg["server"]["address"] == "0.0.0.0"
    assert cfg["browser"]["gatherUsageStats"] is False


def test_requirements_alinhado_ao_pyproject_e_com_streamlit() -> None:
    assert REQUIREMENTS_PATH.is_file()
    pyproj = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    deps_pyproject = {d.strip().lower() for d in pyproj["project"]["dependencies"]}

    linhas_req = [
        linha.strip()
        for linha in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
        if linha.strip() and not linha.strip().startswith("#")
    ]
    reqs_lower = {linha.lower() for linha in linhas_req}

    assert deps_pyproject.issubset(reqs_lower), f"Dependências faltantes: {deps_pyproject - reqs_lower}"
    assert any(r.startswith("streamlit") for r in reqs_lower)
    assert linhas_req[-1] == ".", "requirements.txt deve incluir `.` ao final para instalar o pacote local `financas`."
    assert not any("==" in r for r in linhas_req), "Evite fixações exatas (==) conflitantes em requirements.txt."


def test_workflow_keep_alive_streamlit_valido_e_com_guarda_url() -> None:
    assert KEEPALIVE_WF_PATH.is_file()
    assert not (RAIZ_REPO / ".github" / "workflows" / "keep-alive-hf.yml").exists()
    wf = yaml.safe_load(KEEPALIVE_WF_PATH.read_text(encoding="utf-8"))
    assert isinstance(wf, dict)
    # PyYAML 1.1 pode interpretar a chave `on` como booleano True
    triggers = wf.get("on", wf.get(True))
    assert isinstance(triggers, dict)
    assert "schedule" in triggers and len(triggers["schedule"]) >= 1
    assert "workflow_dispatch" in triggers

    jobs = wf.get("jobs", {})
    assert len(jobs) == 1
    job = next(iter(jobs.values()))
    env = job.get("env", {})
    assert "STREAMLIT_APP_URL" in env
    assert "vars.STREAMLIT_APP_URL" in str(env["STREAMLIT_APP_URL"])
    assert "secrets.STREAMLIT_APP_URL" in str(env["STREAMLIT_APP_URL"])
    assert "HF_SPACE_URL" in env
    assert "vars.HF_SPACE_URL" in str(env["HF_SPACE_URL"])
    assert "secrets.HF_SPACE_URL" in str(env["HF_SPACE_URL"])

    passos = job.get("steps", [])
    assert passos
    script = "\n".join(str(p.get("run", "")) for p in passos)
    assert "STREAMLIT_APP_URL" in script
    assert "HF_SPACE_URL" in script
    assert script.index("STREAMLIT_APP_URL") < script.index("HF_SPACE_URL")
    assert "exit 0" in script
    assert isinstance(SimpleNamespace(script=script).script, str)
