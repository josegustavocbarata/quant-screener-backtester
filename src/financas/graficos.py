"""Camada de visualização interativa (Plotly) desacoplada dos cálculos."""

from __future__ import annotations

import logging

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from financas.analista import AnalistaQuantitativo
from financas.backtester import Backtester
from financas.mercados import JANELAS_CORR

logger = logging.getLogger(__name__)


def grafico_ativo(analista: AnalistaQuantitativo, ticker: str) -> go.Figure:
    """Preço (moeda original) + médias móveis (painel superior) e RSI (painel inferior)."""
    s = analista.precos_nativos[ticker].dropna()
    rsi = analista.calcular_rsi(s, analista.rsi_janela)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05
    )
    fig.add_trace(go.Scatter(x=s.index, y=s, name="Preço", line=dict(color="royalblue")), row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=s.index,
            y=s.rolling(analista.sma_curta).mean(),
            name=f"SMA {analista.sma_curta}",
            line=dict(color="orange", dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=s.index,
            y=s.rolling(analista.sma_longa).mean(),
            name=f"SMA {analista.sma_longa}",
            line=dict(color="purple", dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=rsi.index, y=rsi, name="RSI", line=dict(color="darkgreen")), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text=f"Preço ({analista.moeda_nativa(ticker)})", row=1, col=1)
    fig.update_layout(
        title=f"{ticker}: preço, médias móveis e RSI({analista.rsi_janela})",
        width=900,
        height=550,
        hovermode="x unified",
    )
    return fig


def grafico_correlacao(analista: AnalistaQuantitativo) -> go.Figure:
    """Heatmap de correlação dos retornos entre os ativos (na moeda base)."""
    ordenados = list(analista.screener.index) if not analista.screener.empty else list(analista.retornos.columns)
    if len(ordenados) < 2:
        raise ValueError("A correlação precisa de pelo menos 2 ativos.")
    matriz = analista.retornos[ordenados].corr()
    return px.imshow(
        matriz,
        text_auto=".2f",
        color_continuous_scale="RdYlGn",
        zmin=-1,
        zmax=1,
        title=f"Correlação geral ({analista.periodo}, retornos em {analista.rotulo_moeda()})",
        width=700,
        height=500,
    )


def grafico_risco_retorno(analista: AnalistaQuantitativo) -> go.Figure:
    """Dispersão de Volatilidade (%) vs CAGR (%) colorido por Sharpe."""
    dados_sc = analista.screener.reset_index().rename(columns={"index": "Ticker"})
    dados_sc = dados_sc.dropna(subset=["Volatilidade_%", "CAGR_%"])
    fig = px.scatter(
        dados_sc,
        x="Volatilidade_%",
        y="CAGR_%",
        text="Ticker",
        color="Sharpe",
        color_continuous_scale="RdYlGn",
        title="Risco x Retorno (CAGR anualizado)",
        width=800,
        height=500,
    )
    fig.update_traces(textposition="top center", marker=dict(size=12))
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    return fig


def grafico_drawdown(analista: AnalistaQuantitativo) -> go.Figure:
    """Drawdown percentual ao longo do tempo."""
    dd = analista.calcular_drawdown(analista.dados_precos) * 100.0
    fig = px.line(dd, title="Drawdown ao longo do tempo (%)", width=900, height=400)
    fig.update_layout(yaxis_title="Drawdown (%)", xaxis_title="Data", legend_title="Ativo")
    return fig


def grafico_correlacao_movel(analista: AnalistaQuantitativo, a1: str, a2: str) -> go.Figure | None:
    """Correlação móvel entre dois ativos na janela padrão do intervalo."""
    janela = JANELAS_CORR.get(analista.intervalo, 12)
    rolling = analista.retornos[a1].rolling(janela).corr(analista.retornos[a2]).dropna()
    if rolling.empty:
        return None
    df_g = rolling.rename_axis("Data").reset_index(name="Correlação")
    fig = px.line(
        df_g,
        x="Data",
        y="Correlação",
        title=f"Correlação móvel de {janela} períodos ({a1} vs {a2})",
        color_discrete_sequence=["darkgreen"],
        width=800,
        height=400,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="red", opacity=0.5)
    return fig


def gerar_dashboard(analista: AnalistaQuantitativo, exibir: bool = True) -> dict[str, go.Figure] | None:
    """Monta todas as figuras do dashboard quantitativo (e opcionalmente as exibe)."""
    figs: dict[str, go.Figure] = {}
    ordenados = list(analista.screener.index)

    if not analista.screener.dropna(subset=["Volatilidade_%", "CAGR_%"]).empty:
        figs["risco_retorno"] = grafico_risco_retorno(analista)
    figs["drawdown"] = grafico_drawdown(analista)

    if len(ordenados) >= 2:
        figs["correlacao"] = grafico_correlacao(analista)
        fig_roll = grafico_correlacao_movel(analista, ordenados[0], ordenados[1])
        if fig_roll is not None:
            figs["correlacao_movel"] = fig_roll
    else:
        logger.warning("Heatmap e correlação móvel não gerados: são necessários pelo menos 2 ativos.")

    for ticker in ordenados:
        figs[f"ativo_{ticker}"] = grafico_ativo(analista, ticker)

    if exibir:
        for fig in figs.values():
            fig.show()
        return None
    return figs


def grafico_backtest(bt: Backtester, ticker: str) -> go.Figure:
    """Painel superior: preço (moeda original) com compra/venda. Painel inferior: patrimônio (base 100)."""
    r = bt.resultados[ticker]
    s, compras, vendas = r["precos"], r["compras"], r["vendas"]

    eq_est = 100.0 * (1.0 + r["estrategia"]).cumprod()
    eq_bh = 100.0 * (1.0 + r["bh"]).cumprod()
    onde = "abertura seguinte" if bt.execucao == "abertura" else "fechamento"

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.5, 0.5], vertical_spacing=0.06
    )
    fig.add_trace(go.Scatter(x=s.index, y=s, name="Preço", line=dict(color="gray")), row=1, col=1)
    fig.add_trace(
        go.Scatter(
            x=compras.index,
            y=compras,
            mode="markers",
            name=f"Compra ({onde})",
            marker=dict(symbol="triangle-up", size=11, color="green"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=vendas.index,
            y=vendas,
            mode="markers",
            name=f"Venda ({onde})",
            marker=dict(symbol="triangle-down", size=11, color="red"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=eq_est.index, y=eq_est, name="Estratégia", line=dict(color="royalblue")),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=eq_bh.index, y=eq_bh, name="Buy & Hold", line=dict(color="orange", dash="dot")),
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text=f"Preço ({bt.a.moeda_nativa(ticker)})", row=1, col=1)
    fig.update_yaxes(title_text=f"Patrimônio (base 100, {bt.a.rotulo_moeda()})", row=2, col=1)
    fig.update_layout(title=f"{ticker}: {bt.descricao()}", width=900, height=650, hovermode="x unified")
    return fig


def grafico_carteira(bt: Backtester) -> go.Figure:
    """Patrimônio da carteira de peso igual: estratégia x Buy & Hold."""
    if bt.carteira is None:
        raise ValueError("A carteira só existe com 2 ou mais ativos válidos.")
    eq_est = 100.0 * (1.0 + bt.carteira["estrategia"]).cumprod()
    eq_bh = 100.0 * (1.0 + bt.carteira["bh"]).cumprod()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq_est.index, y=eq_est, name="Estratégia", line=dict(color="royalblue")))
    fig.add_trace(go.Scatter(x=eq_bh.index, y=eq_bh, name="Buy & Hold", line=dict(color="orange", dash="dot")))
    fig.update_layout(
        title=f"Carteira de peso igual: patrimônio (base 100, {bt.a.rotulo_moeda()})",
        width=900,
        height=450,
        yaxis_title="Patrimônio",
        hovermode="x unified",
    )
    return fig


def grafico_unificado(
    analista: AnalistaQuantitativo,
    alvo: str = "CARTEIRA",
    bts: dict[str, Backtester] | None = None,
    custo: float = 0.001,
    sma_curta: int | None = None,
    sma_longa: int | None = None,
    caixa_rende_rf: bool = True,
    execucao: str = "abertura",
) -> go.Figure:
    """Plota no mesmo gráfico as curvas de patrimônio (base 100) de SMA, RSI, SMA+RSI e Buy & Hold."""
    if bts is None:
        _, bts = Backtester.comparar_estrategias(
            analista,
            custo=custo,
            sma_curta=sma_curta,
            sma_longa=sma_longa,
            caixa_rende_rf=caixa_rende_rf,
            execucao=execucao,
        )

    alvo_norm = str(alvo).strip().upper()
    eh_carteira = alvo_norm in ("CARTEIRA", "CARTEIRA (PESO IGUAL)")
    config_curvas = [
        ("sma", "SMA (Cruzamento)", "royalblue", "solid", 2.2),
        ("rsi", "RSI (Reversão Pura)", "purple", "solid", 2.2),
        ("sma_rsi", "SMA + RSI (Combinada)", "darkgreen", "solid", 2.8),
    ]

    fig = go.Figure()
    serie_bh = None
    moeda = analista.rotulo_moeda()

    for chave, rotulo, cor, estilo, largura in config_curvas:
        bt_inst = bts.get(chave)
        if bt_inst is None:
            continue
        if eh_carteira:
            if bt_inst.carteira is None:
                raise ValueError("A carteira só existe com 2 ou mais ativos válidos.")
            ret_s = bt_inst.carteira["estrategia"]
            if serie_bh is None:
                serie_bh = bt_inst.carteira["bh"]
        else:
            if alvo_norm not in bt_inst.resultados:
                raise ValueError(f"Ativo '{alvo}' não encontrado nos resultados do backtest.")
            ret_s = bt_inst.resultados[alvo_norm]["estrategia"]
            if serie_bh is None:
                serie_bh = bt_inst.resultados[alvo_norm]["bh"]

        eq = 100.0 * (1.0 + ret_s).cumprod()
        fig.add_trace(
            go.Scatter(x=eq.index, y=eq, name=rotulo, line=dict(color=cor, dash=estilo, width=largura))
        )

    if serie_bh is not None:
        eq_bh = 100.0 * (1.0 + serie_bh).cumprod()
        fig.add_trace(
            go.Scatter(
                x=eq_bh.index,
                y=eq_bh,
                name="Buy & Hold",
                line=dict(color="darkorange", dash="dot", width=2.5),
            )
        )

    titulo_alvo = "Carteira de Peso Igual (1/N)" if eh_carteira else alvo_norm
    fig.add_hline(y=100, line_dash="dash", line_color="gray", opacity=0.4)
    fig.update_layout(
        title=(
            f"Curvas de Patrimônio Unificadas — {titulo_alvo}: "
            f"SMA vs RSI vs SMA+RSI vs Buy & Hold (base 100, {moeda})"
        ),
        width=950,
        height=500,
        xaxis_title="Data",
        yaxis_title=f"Patrimônio (base 100, {moeda})",
        legend_title="Estratégia",
        hovermode="x unified",
    )
    return fig
