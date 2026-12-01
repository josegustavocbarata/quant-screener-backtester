"""Motor de backtesting (SMA, RSI e SMA+RSI) sem look-ahead e com execução na abertura."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from financas.analista import AnalistaQuantitativo
from financas.config import ConfigBacktest, ESTRATEGIAS_VALIDAS

logger = logging.getLogger(__name__)


class Backtester:
    """Backtest ativo por ativo e em carteira (peso igual 1/N), comparado com Buy & Hold.

    Desacoplado de gráficos (Plotly) e `display`: use `financas.graficos` para visualização.
    """

    ESTRATEGIAS_VALIDAS = ESTRATEGIAS_VALIDAS

    def __init__(
        self,
        analista: AnalistaQuantitativo,
        estrategia: str = "sma_rsi",
        custo: float = 0.001,
        sma_curta: int | None = None,
        sma_longa: int | None = None,
        rsi_entrada: float | None = None,
        rsi_saida: float | None = None,
        caixa_rende_rf: bool = True,
        execucao: str = "abertura",
    ) -> None:
        cfg = ConfigBacktest(
            estrategia=estrategia,
            custo=custo,
            sma_curta=sma_curta,
            sma_longa=sma_longa,
            rsi_entrada=rsi_entrada,
            rsi_saida=rsi_saida,
            caixa_rende_rf=caixa_rende_rf,
            execucao=execucao,
        )
        if analista.dados_precos.empty:
            raise ValueError("Rode extrair_dados() e processar_screener() antes do backtest.")
        if cfg.execucao == "abertura" and analista.dados_abertura.empty:
            logger.warning("Sem preços de abertura: usando execução no fechamento.")
            cfg.execucao = "fechamento"

        self.config = cfg
        self.a = analista
        self.estrategia = cfg.estrategia
        self.custo = cfg.custo
        self.sma_curta = cfg.sma_curta or analista.sma_curta
        self.sma_longa = cfg.sma_longa or analista.sma_longa
        self.rsi_entrada = (
            (45.0 if self.estrategia == "sma_rsi" else 30.0)
            if cfg.rsi_entrada is None
            else float(cfg.rsi_entrada)
        )
        self.rsi_saida = (
            (65.0 if self.estrategia == "sma_rsi" else 55.0)
            if cfg.rsi_saida is None
            else float(cfg.rsi_saida)
        )
        self.caixa_rende_rf = cfg.caixa_rende_rf
        self.execucao = cfg.execucao

        self.resultados: dict[str, dict] = {}
        self.resumo = pd.DataFrame()
        self.carteira: dict[str, pd.Series] | None = None

    @classmethod
    def de_config(cls, analista: AnalistaQuantitativo, cfg: ConfigBacktest) -> Backtester:
        """Instancia `Backtester` a partir de um objeto `ConfigBacktest`."""
        return cls(
            analista=analista,
            estrategia=cfg.estrategia,
            custo=cfg.custo,
            sma_curta=cfg.sma_curta,
            sma_longa=cfg.sma_longa,
            rsi_entrada=cfg.rsi_entrada,
            rsi_saida=cfg.rsi_saida,
            caixa_rende_rf=cfg.caixa_rende_rf,
            execucao=cfg.execucao,
        )

    def descricao(self) -> str:
        if self.estrategia == "sma":
            return f"Cruzamento de médias (SMA {self.sma_curta} > SMA {self.sma_longa})"
        if self.estrategia == "rsi":
            return f"RSI puro (compra < {self.rsi_entrada:g}, vende > {self.rsi_saida:g})"
        return (
            f"Combinada SMA + RSI (Tendência SMA {self.sma_curta} > SMA {self.sma_longa} | "
            f"Compra RSI < {self.rsi_entrada:g} | Saída RSI > {self.rsi_saida:g} ou perda da SMA)"
        )

    def _posicao(self, s: pd.Series) -> pd.Series:
        """Posição desejada no fechamento de cada data: 1 = comprado, 0 = caixa, NaN = sem sinal."""
        if self.estrategia == "sma":
            curta = s.rolling(self.sma_curta).mean()
            longa = s.rolling(self.sma_longa).mean()
            return (curta > longa).astype(float).where(curta.notna() & longa.notna())

        if self.estrategia == "rsi":
            rsi = self.a.calcular_rsi(s, self.a.rsi_janela)
            pos = pd.Series(np.nan, index=s.index)
            estado = 0.0
            for i, v in enumerate(rsi.values):
                if np.isnan(v):
                    continue
                if estado == 0.0 and v < self.rsi_entrada:
                    estado = 1.0
                elif estado == 1.0 and v > self.rsi_saida:
                    estado = 0.0
                pos.iloc[i] = estado
            return pos

        curta = s.rolling(self.sma_curta).mean()
        longa = s.rolling(self.sma_longa).mean()
        rsi = self.a.calcular_rsi(s, self.a.rsi_janela)
        pos = pd.Series(np.nan, index=s.index)
        estado = 0.0
        c_vals, l_vals, r_vals = curta.values, longa.values, rsi.values
        for i in range(len(s)):
            c_v, l_v, r_v = c_vals[i], l_vals[i], r_vals[i]
            if np.isnan(c_v) or np.isnan(l_v) or np.isnan(r_v):
                continue
            tendencia_alta = c_v > l_v
            if estado == 0.0:
                if tendencia_alta and r_v < self.rsi_entrada:
                    estado = 1.0
            else:
                if (not tendencia_alta) or (r_v > self.rsi_saida):
                    estado = 0.0
            pos.iloc[i] = estado
        return pos

    def _anos(self, ret: pd.Series | pd.DataFrame) -> float:
        return len(ret) / self.a.fator

    def _metricas(self, ret: pd.Series, rf: pd.Series | float) -> dict[str, float]:
        equity = (1.0 + ret).cumprod()
        anos = self._anos(ret)
        total = equity.iloc[-1] - 1.0
        cagr = (1.0 + total) ** (1.0 / anos) - 1.0 if anos > 0 and total > -1.0 else np.nan
        if isinstance(rf, pd.Series):
            rf = rf.reindex(ret.index).fillna(0.0)
        excesso = ret - rf
        desvio = excesso.std()
        sharpe = excesso.mean() / desvio * np.sqrt(self.a.fator) if desvio > 1e-12 else np.nan
        desvio_neg = np.sqrt((excesso.clip(upper=0) ** 2).mean())
        sortino = excesso.mean() / desvio_neg * np.sqrt(self.a.fator) if desvio_neg > 1e-12 else np.nan
        pico = np.maximum(equity.cummax(), 1.0)
        max_dd = (equity / pico - 1.0).min()
        calmar = cagr / abs(max_dd) if not np.isnan(cagr) and max_dd < 0 else np.nan
        return {
            "total": float(total),
            "cagr": float(cagr),
            "vol": float(ret.std() * np.sqrt(self.a.fator)),
            "sharpe": float(sharpe),
            "sortino": float(sortino),
            "max_dd": float(max_dd),
            "calmar": float(calmar),
        }

    def _estatisticas_trades(
        self,
        pos_ef_j: pd.Series,
        gap_j: pd.Series,
        intra_j: pd.Series,
        r_j: pd.Series,
    ) -> tuple[float, float]:
        ret_trades: list[float] = []
        em_trade = False
        acum = 1.0

        for dt in pos_ef_j.index:
            p = pos_ef_j.loc[dt]
            if not em_trade and p == 1.0:
                em_trade = True
                if self.execucao == "abertura":
                    acum = (1.0 - self.custo) * (1.0 + intra_j.loc[dt])
                else:
                    acum = (1.0 - self.custo) * (1.0 + r_j.loc[dt])
            elif em_trade and p == 1.0:
                if self.execucao == "abertura":
                    acum *= (1.0 + gap_j.loc[dt]) * (1.0 + intra_j.loc[dt])
                else:
                    acum *= 1.0 + r_j.loc[dt]
            elif em_trade and p == 0.0:
                if self.execucao == "abertura":
                    acum *= (1.0 + gap_j.loc[dt]) * (1.0 - self.custo)
                else:
                    acum *= 1.0 - self.custo
                ret_trades.append(acum - 1.0)
                em_trade = False
                acum = 1.0

        if em_trade:
            ret_trades.append(acum - 1.0)

        if not ret_trades:
            return np.nan, np.nan
        arr = np.array(ret_trades, dtype=float)
        win_rate = float((arr > 0).mean() * 100.0)
        ganhos = arr[arr > 0]
        perdas = np.abs(arr[arr <= 0])
        ganho_med = float(ganhos.mean()) if len(ganhos) > 0 else np.nan
        perda_med = float(perdas.mean()) if len(perdas) > 0 else np.nan
        payoff = (
            ganho_med / perda_med
            if (not np.isnan(ganho_med) and not np.isnan(perda_med) and perda_med > 0)
            else np.nan
        )
        return win_rate, payoff

    def _rodar_ativo(self, ticker: str, min_barras: int = 20) -> dict | None:
        a = self.a
        base = a.dados_precos[ticker].dropna()
        nativo = a.precos_nativos[ticker].reindex(base.index)
        idx = base.index[nativo.notna().values]
        base, nativo = base[idx], nativo[idx]

        warmup = max(self.sma_longa, a.rsi_janela + 1)
        if len(idx) <= warmup:
            return None

        if self.caixa_rende_rf and ticker in a.taxas_livres.columns:
            rf = a.taxas_livres[ticker].reindex(idx).ffill().fillna(0.0)
        else:
            rf = pd.Series(0.0, index=idx)

        pos = self._posicao(nativo)
        if pos.notna().sum() < 2:
            return None
        inicio = max(pos.first_valid_index(), idx[warmup - 1])
        pos = pos.where(pos.index >= inicio, 0.0).fillna(0.0)

        pos_ef = pos.shift(1).fillna(0.0)
        r = base.pct_change()
        trocas = pos_ef.diff().abs().fillna(0.0)

        if self.execucao == "abertura":
            ab = a.dados_abertura[ticker].reindex(idx)
            ab = ab.where(ab > 0).fillna(base.shift(1)).fillna(base)
            gap = ab / base.shift(1) - 1.0
            intra = base / ab - 1.0
            pos_ant = pos_ef.shift(1).fillna(0.0)
            ret_est = (1.0 + pos_ant * gap) * (1.0 - trocas * self.custo) * (
                1.0 + pos_ef * intra + (1.0 - pos_ef) * rf
            ) - 1.0
        else:
            gap = pd.Series(0.0, index=idx)
            intra = r.copy()
            ret_est = (1.0 - trocas * self.custo) * (
                1.0 + pos_ef * r + (1.0 - pos_ef) * rf
            ) - 1.0

        ret_bh = r.copy()

        janela = idx > inicio
        ret_est, ret_bh, pos_ef_j = ret_est[janela], ret_bh[janela], pos_ef[janela]
        gap_j, intra_j, r_j = gap[janela], intra[janela], r[janela]
        if len(ret_est) < min_barras:
            return None

        if self.execucao == "abertura":
            ret_bh.iloc[0] = (1.0 - self.custo) * (1.0 + intra_j.iloc[0]) - 1.0
        else:
            ret_bh.iloc[0] = (1.0 - self.custo) * (1.0 + ret_bh.iloc[0]) - 1.0

        mud = pos_ef_j.diff()
        mud.iloc[0] = pos_ef_j.iloc[0]
        entradas = int((mud == 1).sum())
        if self.execucao == "abertura":
            ab_nat = a.abertura_nativa[ticker].reindex(idx)
            ab_nat = ab_nat.where(ab_nat > 0).fillna(nativo.shift(1)).fillna(nativo)
            compras = ab_nat[mud.index[(mud == 1).values]]
            vendas = ab_nat[mud.index[(mud == -1).values]]
        else:
            sig = pos[pos.index >= inicio]
            d = sig.diff()
            d.iloc[0] = sig.iloc[0]
            compras = nativo[d.index[(d == 1).values]]
            vendas = nativo[d.index[(d == -1).values]]

        win_rate, payoff = self._estatisticas_trades(pos_ef_j, gap_j, intra_j, r_j)

        pendente = None
        if self.execucao == "abertura" and pos.iloc[-1] != pos_ef.iloc[-1]:
            pendente = "Comprar" if pos.iloc[-1] == 1 else "Vender"

        return {
            "precos": nativo[nativo.index >= inicio],
            "compras": compras,
            "vendas": vendas,
            "rf": rf[janela],
            "estrategia": ret_est,
            "bh": ret_bh,
            "r_bruto": r_j,
            "intra": intra_j,
            "m_est": self._metricas(ret_est, rf[janela]),
            "m_bh": self._metricas(ret_bh, rf[janela]),
            "trades": entradas,
            "win_rate": win_rate,
            "payoff": payoff,
            "tempo_investido": float(pos_ef_j.mean()),
            "pendente": pendente,
        }

    def avisos(self) -> list[str]:
        """Retorna lista de alertas estatísticos e limitações metodológicas do backtest."""
        mensagens: list[str] = []
        poucos = [t for t, r in self.resultados.items() if r["trades"] < 5]
        if poucos:
            mensagens.append(
                f"Poucas operações em {', '.join(poucos)} (menos de 5): resultado sensível a poucos eventos."
            )
        if self.resultados:
            anos_min = min(self._anos(r["estrategia"]) for r in self.resultados.values())
            if anos_min < 5:
                mensagens.append(
                    f"Só {anos_min:.1f} anos de teste. Prefira 10 anos ou mais para cobrir ciclos distintos."
                )
        if self.a.moeda_efetiva == "local" and len({self.a.moeda_nativa(t) for t in self.resultados}) > 1:
            mensagens.append(
                "Ativos de moedas diferentes sem conversão: a CARTEIRA mistura moedas distintas."
            )
        mensagens.append(
            "Limitações: simulação long-only, sem imposto de renda, spread/slippage ou viés de sobrevivência "
            "(detalhes em docs/LIMITATIONS.md)."
        )
        return mensagens

    def executar(self, min_barras: int = 20) -> pd.DataFrame:
        """Executa o backtest para todos os ativos e para a carteira de peso igual."""
        self.resultados = {}
        self.carteira = None

        for t in self.a.tickers:
            res = self._rodar_ativo(t, min_barras=min_barras)
            if res is None:
                logger.warning("%s: poucos dados para esta estratégia. Ignorado.", t)
                continue
            self.resultados[t] = res

        if not self.resultados:
            raise ValueError("Nenhum ativo teve dados suficientes. Use um período maior (ex: 10y).")

        linhas = {}
        for t, r in self.resultados.items():
            e, b = r["m_est"], r["m_bh"]
            linhas[t] = {
                "Anos": round(self._anos(r["estrategia"]), 1),
                "CAGR_Estrat_%": e["cagr"] * 100.0,
                "CAGR_BH_%": b["cagr"] * 100.0,
                "Sharpe_Estrat": e["sharpe"],
                "Sharpe_BH": b["sharpe"],
                "Sortino_Estrat": e["sortino"],
                "Sortino_BH": b["sortino"],
                "MaxDD_Estrat_%": e["max_dd"] * 100.0,
                "MaxDD_BH_%": b["max_dd"] * 100.0,
                "Calmar_Estrat": e["calmar"],
                "Compras": r["trades"],
                "Win_Rate_%": r["win_rate"],
                "Payoff": r["payoff"],
                "Tempo_Investido_%": r["tempo_investido"] * 100.0,
                "Melhor_por_Sharpe": (
                    "Estratégia"
                    if (not np.isnan(e["sharpe"]) and (np.isnan(b["sharpe"]) or e["sharpe"] > b["sharpe"]))
                    else "Buy & Hold"
                ),
            }

        if len(self.resultados) >= 2:
            est_df = pd.concat({t: r["estrategia"] for t, r in self.resultados.items()}, axis=1).dropna()
            if len(est_df) >= min_barras:
                idx_comum = est_df.index
                bh_cols = {}
                for t, r in self.resultados.items():
                    s_bh = r["r_bruto"].reindex(idx_comum).copy()
                    if self.execucao == "abertura":
                        s_bh.iloc[0] = (1.0 - self.custo) * (1.0 + r["intra"].reindex(idx_comum).iloc[0]) - 1.0
                    else:
                        s_bh.iloc[0] = (1.0 - self.custo) * (1.0 + s_bh.iloc[0]) - 1.0
                    bh_cols[t] = s_bh
                bh_df = pd.DataFrame(bh_cols, index=idx_comum)

                eq_est_cart = (1.0 + est_df).cumprod().mean(axis=1)
                eq_bh_cart = (1.0 + bh_df).cumprod().mean(axis=1)
                ret_est_cart = eq_est_cart.pct_change()
                ret_est_cart.iloc[0] = eq_est_cart.iloc[0] - 1.0
                ret_bh_cart = eq_bh_cart.pct_change()
                ret_bh_cart.iloc[0] = eq_bh_cart.iloc[0] - 1.0

                rf_df = pd.concat({t: r["rf"] for t, r in self.resultados.items()}, axis=1)
                rf_med = rf_df.reindex(idx_comum).mean(axis=1)
                self.carteira = {"estrategia": ret_est_cart, "bh": ret_bh_cart}
                e = self._metricas(self.carteira["estrategia"], rf_med)
                b = self._metricas(self.carteira["bh"], rf_med)
                linhas["CARTEIRA (peso igual)"] = {
                    "Anos": round(self._anos(est_df), 1),
                    "CAGR_Estrat_%": e["cagr"] * 100.0,
                    "CAGR_BH_%": b["cagr"] * 100.0,
                    "Sharpe_Estrat": e["sharpe"],
                    "Sharpe_BH": b["sharpe"],
                    "Sortino_Estrat": e["sortino"],
                    "Sortino_BH": b["sortino"],
                    "MaxDD_Estrat_%": e["max_dd"] * 100.0,
                    "MaxDD_BH_%": b["max_dd"] * 100.0,
                    "Calmar_Estrat": e["calmar"],
                    "Compras": np.nan,
                    "Win_Rate_%": np.nan,
                    "Payoff": np.nan,
                    "Tempo_Investido_%": np.nan,
                    "Melhor_por_Sharpe": (
                        "Estratégia"
                        if (not np.isnan(e["sharpe"]) and (np.isnan(b["sharpe"]) or e["sharpe"] > b["sharpe"]))
                        else "Buy & Hold"
                    ),
                }

        self.resumo = pd.DataFrame.from_dict(linhas, orient="index").round(2)

        for msg in self.avisos():
            logger.warning(msg)

        return self.resumo

    @classmethod
    def comparar_estrategias(
        cls,
        analista: AnalistaQuantitativo,
        custo: float = 0.001,
        sma_curta: int | None = None,
        sma_longa: int | None = None,
        caixa_rende_rf: bool = True,
        execucao: str = "abertura",
    ) -> tuple[pd.DataFrame, dict[str, Backtester]]:
        """Executa SMA, RSI e SMA+RSI na mesma janela e devolve `(df_comparativo, bts_dict)`."""
        bts: dict[str, Backtester] = {}
        linhas_comp = []
        for est in cls.ESTRATEGIAS_VALIDAS:
            bt_temp = cls(
                analista,
                estrategia=est,
                custo=custo,
                sma_curta=sma_curta,
                sma_longa=sma_longa,
                caixa_rende_rf=caixa_rende_rf,
                execucao=execucao,
            )
            df_res = bt_temp.executar()
            bts[est] = bt_temp
            for ativo, row in df_res.iterrows():
                linhas_comp.append(
                    {
                        "Ativo": ativo,
                        "Estratégia": est.upper(),
                        "CAGR_Estrat_%": row["CAGR_Estrat_%"],
                        "CAGR_BH_%": row["CAGR_BH_%"],
                        "Sharpe_Estrat": row["Sharpe_Estrat"],
                        "Sharpe_BH": row["Sharpe_BH"],
                        "Sortino_Estrat": row["Sortino_Estrat"],
                        "MaxDD_Estrat_%": row["MaxDD_Estrat_%"],
                        "MaxDD_BH_%": row["MaxDD_BH_%"],
                        "Calmar_Estrat": row["Calmar_Estrat"],
                        "Compras": row["Compras"],
                        "Win_Rate_%": row["Win_Rate_%"],
                        "Payoff": row["Payoff"],
                        "Tempo_Investido_%": row["Tempo_Investido_%"],
                        "Vencedor_vs_BH": row["Melhor_por_Sharpe"],
                    }
                )
        return pd.DataFrame(linhas_comp), bts
