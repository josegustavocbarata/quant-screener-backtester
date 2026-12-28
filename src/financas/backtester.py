"""Motor de backtesting (SMA, RSI e SMA+RSI) sem look-ahead e com execução na abertura."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from financas.analista import AnalistaQuantitativo
from financas.config import ESTRATEGIAS_VALIDAS, ConfigBacktest
from financas.estatistica import bootstrap_sharpe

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
        stop_loss: float | None = None,
        trailing_stop: float | None = None,
        atr_mult: float | None = None,
        atr_janela: int = 14,
        slippage_base: float = 0.0,
        impacto_volume: float = 0.0,
        capital_inicial: float = 100_000.0,
        aliquota_ir: float = 0.0,
        isencao_mensal_ir: float = 0.0,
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
            stop_loss=stop_loss,
            trailing_stop=trailing_stop,
            atr_mult=atr_mult,
            atr_janela=atr_janela,
            slippage_base=slippage_base,
            impacto_volume=impacto_volume,
            capital_inicial=capital_inicial,
            aliquota_ir=aliquota_ir,
            isencao_mensal_ir=isencao_mensal_ir,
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
        self.sma_curta = cfg.sma_curta if cfg.sma_curta is not None else analista.sma_curta
        self.sma_longa = cfg.sma_longa if cfg.sma_longa is not None else analista.sma_longa
        if self.sma_curta >= self.sma_longa:
            raise ValueError(
                f"`sma_curta` ({self.sma_curta}) deve ser menor que `sma_longa` ({self.sma_longa})."
            )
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
        if self.rsi_entrada >= self.rsi_saida:
            raise ValueError(
                f"`rsi_entrada` ({self.rsi_entrada}) deve ser menor que `rsi_saida` ({self.rsi_saida})."
            )
        self.caixa_rende_rf = cfg.caixa_rende_rf
        self.execucao = cfg.execucao
        self.stop_loss = cfg.stop_loss
        self.trailing_stop = cfg.trailing_stop
        self.atr_mult = cfg.atr_mult
        self.atr_janela = cfg.atr_janela
        self.slippage_base = cfg.slippage_base
        self.impacto_volume = cfg.impacto_volume
        self.capital_inicial = cfg.capital_inicial
        self.aliquota_ir = cfg.aliquota_ir
        self.isencao_mensal_ir = cfg.isencao_mensal_ir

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
            stop_loss=cfg.stop_loss,
            trailing_stop=cfg.trailing_stop,
            atr_mult=cfg.atr_mult,
            atr_janela=cfg.atr_janela,
            slippage_base=cfg.slippage_base,
            impacto_volume=cfg.impacto_volume,
            capital_inicial=cfg.capital_inicial,
            aliquota_ir=cfg.aliquota_ir,
            isencao_mensal_ir=cfg.isencao_mensal_ir,
        )

    def _usa_motor_eventos(self) -> bool:
        """Indica se há stop, slippage adicional ou IR ativo (exigindo motor bar-a-bar)."""
        return any(
            (
                self.stop_loss is not None,
                self.trailing_stop is not None,
                self.atr_mult is not None,
                self.slippage_base > 0.0,
                self.impacto_volume > 0.0,
                self.aliquota_ir > 0.0,
            )
        )

    def _taxa_execucao(
        self,
        capital_ordem: float,
        volume_financeiro: float,
        *,
        emitir_aviso: bool = True,
    ) -> float:
        """Taxa total de execução (corretagem + slippage base + impacto proporcional à liquidez)."""
        taxa = self.custo + self.slippage_base
        if self.impacto_volume > 0.0:
            if volume_financeiro > 0.0 and not np.isnan(volume_financeiro):
                taxa += self.impacto_volume * (capital_ordem / volume_financeiro)
            else:
                if emitir_aviso:
                    logger.warning(
                        "Volume financeiro ausente ou <= 0 com impacto_volume=%.4g; "
                        "aplicando penalidade conservadora de liquidez (%.4g).",
                        self.impacto_volume,
                        self.impacto_volume,
                    )
                taxa += self.impacto_volume
        return min(taxa, 0.9999)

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

    @staticmethod
    def _max_dd_duracao(dd: pd.Series) -> int:
        """Duração máxima de drawdown em barras consecutivas abaixo do pico."""
        atual = 0
        maximo = 0
        for val in dd.to_numpy(dtype=float):
            if val < -1e-12:
                atual += 1
                if atual > maximo:
                    maximo = atual
            else:
                atual = 0
        return maximo

    def _metricas(self, ret: pd.Series, rf: pd.Series | float) -> dict[str, float | int]:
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
        dd = equity / pico - 1.0
        max_dd = dd.min()
        max_dd_duracao = self._max_dd_duracao(dd)
        calmar = cagr / abs(max_dd) if not np.isnan(cagr) and max_dd < -1e-12 else np.nan
        return {
            "total": float(total),
            "cagr": float(cagr),
            "vol": float(ret.std() * np.sqrt(self.a.fator)),
            "sharpe": float(sharpe),
            "sortino": float(sortino),
            "max_dd": float(max_dd),
            "max_dd_duracao": int(max_dd_duracao),
            "calmar": float(calmar),
        }

    def _retornos_benchmark(self, ticker: str, indice: pd.Index) -> pd.Series | None:
        """Retornos do benchmark de mercado do ativo alinhados ao índice, ou None se indisponível."""
        a = self.a
        if ticker not in a.mercado_de or a.precos_benchmarks.empty:
            return None
        bench_sym = a.benchmark_de(ticker)
        if bench_sym not in a.precos_benchmarks.columns:
            return None
        serie_p = a.precos_benchmarks[bench_sym].dropna()
        if len(serie_p) < 2:
            return None
        ret_b = serie_p.pct_change(fill_method=None).reindex(indice)
        if ret_b.notna().sum() < 2:
            return None
        return ret_b

    def _metricas_benchmark(
        self,
        ret_est: pd.Series,
        ret_bench: pd.Series | None,
    ) -> dict[str, float]:
        """Calcula excesso de retorno anualizado (CAGR), razão de informação e beta vs benchmark."""
        vazio = {"excesso_retorno": np.nan, "info_ratio": np.nan, "beta": np.nan}
        if ret_bench is None:
            return vazio
        par = pd.DataFrame({"est": ret_est, "bench": ret_bench}).dropna()
        if len(par) < 2:
            return vazio

        anos = self._anos(par)
        tot_est = float((1.0 + par["est"]).prod() - 1.0)
        tot_bench = float((1.0 + par["bench"]).prod() - 1.0)
        cagr_est = (1.0 + tot_est) ** (1.0 / anos) - 1.0 if anos > 0 and tot_est > -1.0 else np.nan
        cagr_bench = (1.0 + tot_bench) ** (1.0 / anos) - 1.0 if anos > 0 and tot_bench > -1.0 else np.nan
        excesso_retorno = (
            float(cagr_est - cagr_bench)
            if not (np.isnan(cagr_est) or np.isnan(cagr_bench))
            else np.nan
        )

        diff = par["est"] - par["bench"]
        desvio_diff = float(diff.std())
        info_ratio = float(diff.mean() / desvio_diff * np.sqrt(self.a.fator)) if desvio_diff > 1e-12 else np.nan

        var_b = float(par["bench"].var())
        beta = float(par["est"].cov(par["bench"]) / var_b) if var_b > 1e-12 else np.nan

        return {
            "excesso_retorno": excesso_retorno,
            "info_ratio": info_ratio,
            "beta": beta,
        }

    @staticmethod
    def _resumo_trades(ret_trades: list[float]) -> tuple[float, float]:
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

        return self._resumo_trades(ret_trades)

    def _rodar_ativo_eventos(
        self,
        ticker: str,
        min_barras: int = 20,
        inicio_corte: pd.Timestamp | None = None,
    ) -> dict | None:
        """Motor bar-a-bar com stops na moeda nativa (sem look-ahead), slippage por liquidez e IR."""
        a = self.a
        base = a.dados_precos[ticker].dropna()
        nativo = a.precos_nativos[ticker].reindex(base.index)
        idx = base.index[nativo.notna().values]
        base, nativo = base[idx], nativo[idx]

        warmup = max(
            self.sma_longa,
            a.rsi_janela + 1,
            self.atr_janela if self.atr_mult is not None else 0,
        )
        if inicio_corte is None and len(idx) <= warmup:
            return None

        if self.caixa_rende_rf and ticker in a.taxas_livres.columns:
            rf = a.taxas_livres[ticker].reindex(idx).ffill().fillna(0.0)
        else:
            rf = pd.Series(0.0, index=idx)

        pos = self._posicao(nativo)
        if inicio_corte is None:
            if pos.notna().sum() < 2:
                return None
            inicio = max(pos.first_valid_index(), idx[warmup - 1])
        else:
            if inicio_corte not in idx:
                raise ValueError(f"`inicio_corte` ({inicio_corte}) não pertence ao índice do ativo {ticker}.")
            inicio = inicio_corte
        pos = pos.where(pos.index >= inicio, 0.0).fillna(0.0)
        pos_ef = pos.shift(1).fillna(0.0)

        r = base.pct_change()
        has_ab_base = not a.dados_abertura.empty and ticker in a.dados_abertura.columns
        has_ab_nat = not a.abertura_nativa.empty and ticker in a.abertura_nativa.columns

        if has_ab_base:
            ab_base_raw = a.dados_abertura[ticker].reindex(idx)
            ab_base_raw = ab_base_raw.where(ab_base_raw > 0)
            ab_base = ab_base_raw.fillna(base.shift(1)).fillna(base)
        else:
            ab_base_raw = pd.Series(np.nan, index=idx)
            ab_base = base.copy()

        if has_ab_nat:
            ab_nat_raw = a.abertura_nativa[ticker].reindex(idx)
            ab_nat_raw = ab_nat_raw.where(ab_nat_raw > 0)
            ab_nat = ab_nat_raw.fillna(nativo.shift(1)).fillna(nativo)
        else:
            ab_nat_raw = pd.Series(np.nan, index=idx)
            ab_nat = nativo.copy()

        if not a.maxima_nativa.empty and ticker in a.maxima_nativa.columns:
            max_nat = a.maxima_nativa[ticker].reindex(idx)
            max_nat = max_nat.where(max_nat > 0).fillna(np.maximum(nativo, ab_nat))
        else:
            max_nat = np.maximum(nativo, ab_nat)

        if not a.minima_nativa.empty and ticker in a.minima_nativa.columns:
            min_nat = a.minima_nativa[ticker].reindex(idx)
            min_nat = min_nat.where(min_nat > 0).fillna(np.minimum(nativo, ab_nat))
        else:
            min_nat = np.minimum(nativo, ab_nat)

        if not a.dados_volume.empty and ticker in a.dados_volume.columns:
            vol = a.dados_volume[ticker].reindex(idx).fillna(0.0).clip(lower=0.0)
        else:
            vol = pd.Series(0.0, index=idx)
        vol_causal = vol.where(vol > 0.0).ffill().shift(1)

        if self.atr_mult is not None:
            atr_prev_s = a.calcular_atr(max_nat, min_nat, nativo, janela=self.atr_janela).shift(1)
        else:
            atr_prev_s = pd.Series(np.nan, index=idx)

        fx_close = (base / nativo.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
        fx_prev = fx_close.shift(1)
        fx_open = (ab_base_raw / ab_nat_raw.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
        fx_causal = fx_open.fillna(fx_prev).fillna(1.0)
        intra = (base / ab_base - 1.0) if self.execucao == "abertura" else r.copy()

        janela = idx > inicio
        idx_j = idx[janela]
        if len(idx_j) < min_barras:
            return None

        k_inicio = int(idx.get_loc(inicio)) + 1
        equity = float(self.capital_inicial)
        em_posicao = False
        cooldown = False
        shares = 0.0
        preco_entrada_nat = 0.0
        pico_trade = 0.0
        custo_aquisicao = 0.0

        prejuizo_acumulado = 0.0
        ir_pago_total = 0.0
        vendas_mes: dict[tuple[int, int], float] = {}
        resultado_liquido_mes: dict[tuple[int, int], float] = {}
        avisou_sem_vol = False

        ret_est_vals = np.zeros(len(idx_j), dtype=float)
        investido_vals = np.zeros(len(idx_j), dtype=float)
        trocas_vals = np.zeros(len(idx_j), dtype=float)
        ret_trades: list[float] = []
        compras_dict: dict[pd.Timestamp, float] = {}
        vendas_dict: dict[pd.Timestamp, float] = {}
        entradas = 0
        stops = 0

        def _calcular_taxa(capital_ordem: float, preco_ref: float, vol_ref: float) -> float:
            nonlocal avisou_sem_vol
            vol_fin = vol_ref * preco_ref if (not np.isnan(vol_ref) and vol_ref > 0.0) else np.nan
            sem_liq = self.impacto_volume > 0.0 and (np.isnan(vol_fin) or vol_fin <= 0.0)
            taxa = self._taxa_execucao(capital_ordem, vol_fin, emitir_aviso=(not avisou_sem_vol))
            if sem_liq:
                avisou_sem_vol = True
            return taxa

        def _liquidar_mes(mes: tuple[int, int]) -> None:
            nonlocal equity, shares, custo_aquisicao, prejuizo_acumulado, ir_pago_total
            vendas = vendas_mes.pop(mes, 0.0)
            resultado = resultado_liquido_mes.pop(mes, 0.0)
            if self.aliquota_ir <= 0.0 or (vendas == 0.0 and resultado == 0.0):
                return

            ir_mes = 0.0
            if resultado < 0.0:
                prejuizo_acumulado += -resultado
            elif resultado > 0.0:
                isento = self.isencao_mensal_ir > 0.0 and vendas <= self.isencao_mensal_ir
                if not isento:
                    compensado = min(prejuizo_acumulado, resultado)
                    prejuizo_acumulado -= compensado
                    ir_mes = (resultado - compensado) * self.aliquota_ir

            ir_cobrado = min(ir_mes, max(0.0, equity))
            if ir_cobrado > 0.0:
                if em_posicao and equity > 0.0:
                    fator_pos = (equity - ir_cobrado) / equity
                    shares *= fator_pos
                    custo_aquisicao *= fator_pos
                equity -= ir_cobrado
                ir_pago_total += ir_cobrado

        def _liquidar_meses_anteriores(mes_limite: tuple[int, int]) -> None:
            pendentes = sorted(m for m in (set(vendas_mes) | set(resultado_liquido_mes)) if m < mes_limite)
            for mes in pendentes:
                _liquidar_mes(mes)

        def _liquidar_todos_meses() -> None:
            pendentes = sorted(set(vendas_mes) | set(resultado_liquido_mes))
            for mes in pendentes:
                _liquidar_mes(mes)

        def _fechar_posicao(
            preco_saida_base: float,
            preco_saida_nat: float,
            vol_barra: float,
            data_saida: pd.Timestamp,
        ) -> float:
            valor_bruto = shares * preco_saida_base
            taxa_out = _calcular_taxa(valor_bruto, preco_saida_base, vol_barra)
            valor_liquido = valor_bruto * (1.0 - taxa_out)

            if self.aliquota_ir > 0.0:
                lucro_op = valor_liquido - custo_aquisicao
                mes = (data_saida.year, data_saida.month)
                vendas_mes[mes] = vendas_mes.get(mes, 0.0) + valor_bruto
                resultado_liquido_mes[mes] = resultado_liquido_mes.get(mes, 0.0) + lucro_op

            if custo_aquisicao > 0.0:
                ret_trades.append(valor_liquido / custo_aquisicao - 1.0)
            vendas_dict[data_saida] = preco_saida_nat
            return valor_liquido

        for j, k in enumerate(range(k_inicio, len(idx))):
            dt = idx[k]
            dt_prev = idx[k - 1]
            mes_dt = (dt.year, dt.month)
            sig = float(pos_ef.iloc[k])
            rf_t = float(rf.iloc[k])
            b_t = float(base.iloc[k])
            b_prev = float(base.iloc[k - 1])
            n_prev = float(nativo.iloc[k - 1])
            ab_b = float(ab_base.iloc[k])
            ab_b_raw = float(ab_base_raw.iloc[k])
            ab_n = float(ab_nat.iloc[k])
            max_n = float(max_nat.iloc[k])
            min_n = float(min_nat.iloc[k])
            vol_k = float(vol_causal.iloc[k])
            fx_k = float(fx_causal.iloc[k])
            atr_prev = float(atr_prev_s.iloc[k])
            eq_prev = equity

            if sig == 0.0:
                cooldown = False

            saiu_por_sinal = False
            if em_posicao and sig == 0.0:
                if self.execucao == "abertura":
                    equity = _fechar_posicao(ab_b, ab_n, vol_k, dt)
                else:
                    equity = _fechar_posicao(b_prev, n_prev, vol_k, dt_prev)
                em_posicao = False
                shares = 0.0
                custo_aquisicao = 0.0
                trocas_vals[j] += 1.0
                saiu_por_sinal = True

            _liquidar_meses_anteriores(mes_dt)

            if saiu_por_sinal:
                equity *= 1.0 + rf_t
                investido_vals[j] = 0.0
            else:
                if not em_posicao and sig == 1.0 and not cooldown:
                    if self.execucao == "abertura":
                        taxa_in = _calcular_taxa(equity, ab_b, vol_k)
                        custo_aquisicao = equity
                        shares = (equity * (1.0 - taxa_in)) / ab_b
                        preco_entrada_nat = ab_n
                        pico_trade = ab_n
                        compras_dict[dt] = ab_n
                    else:
                        taxa_in = _calcular_taxa(equity, b_prev, vol_k)
                        custo_aquisicao = equity
                        shares = (equity * (1.0 - taxa_in)) / b_prev
                        preco_entrada_nat = n_prev
                        pico_trade = n_prev
                        compras_dict[dt_prev] = n_prev
                    em_posicao = True
                    entradas += 1
                    trocas_vals[j] += 1.0

                if not em_posicao:
                    equity *= 1.0 + rf_t
                    investido_vals[j] = 0.0
                else:
                    gatilhos: list[float] = []
                    if self.stop_loss is not None:
                        gatilhos.append(preco_entrada_nat * (1.0 - self.stop_loss))
                    if self.trailing_stop is not None:
                        gatilhos.append(pico_trade * (1.0 - self.trailing_stop))
                    if self.atr_mult is not None and not np.isnan(atr_prev) and atr_prev > 0.0:
                        gatilhos.append(pico_trade - self.atr_mult * atr_prev)
                    gatilho = max(gatilhos) if gatilhos else -np.inf

                    if ab_n <= gatilho:
                        preco_gap_base = ab_b if not np.isnan(ab_b_raw) else ab_n * fx_k
                        equity = _fechar_posicao(preco_gap_base, ab_n, vol_k, dt)
                        em_posicao = False
                        shares = 0.0
                        custo_aquisicao = 0.0
                        cooldown = True
                        stops += 1
                        trocas_vals[j] += 1.0
                        equity *= 1.0 + rf_t
                        investido_vals[j] = 0.0
                    elif min_n <= gatilho:
                        equity = _fechar_posicao(gatilho * fx_k, gatilho, vol_k, dt)
                        em_posicao = False
                        shares = 0.0
                        custo_aquisicao = 0.0
                        cooldown = True
                        stops += 1
                        trocas_vals[j] += 1.0
                        investido_vals[j] = 0.0
                    else:
                        equity = shares * b_t
                        pico_trade = max(pico_trade, max_n)
                        investido_vals[j] = 1.0

            eh_ultima_barra = k == len(idx) - 1
            prox_mes = (idx[k + 1].year, idx[k + 1].month) if not eh_ultima_barra else None
            if eh_ultima_barra:
                _liquidar_todos_meses()
            elif prox_mes != mes_dt and (self.execucao == "abertura" or not em_posicao):
                _liquidar_mes(mes_dt)

            ret_est_vals[j] = equity / eq_prev - 1.0 if eq_prev > 0.0 else 0.0

        if em_posicao and custo_aquisicao > 0.0:
            ret_trades.append((shares * float(base.iloc[-1])) / custo_aquisicao - 1.0)

        ret_est = pd.Series(ret_est_vals, index=idx_j)
        ret_bh = r[janela].copy()
        r_j = r[janela]
        intra_j = intra[janela]
        if self.execucao == "abertura":
            ret_bh.iloc[0] = (1.0 - self.custo) * (1.0 + intra_j.iloc[0]) - 1.0
        else:
            ret_bh.iloc[0] = (1.0 - self.custo) * (1.0 + ret_bh.iloc[0]) - 1.0

        compras = pd.Series(compras_dict, dtype=float)
        vendas = pd.Series(vendas_dict, dtype=float)
        win_rate, payoff = self._resumo_trades(ret_trades)
        trocas_j = pd.Series(trocas_vals, index=idx_j)
        turnover_anual = float(trocas_j.mean() * self.a.fator)
        ret_bench = self._retornos_benchmark(ticker, idx_j)
        m_bench = self._metricas_benchmark(ret_est, ret_bench)

        pendente = None
        if self.execucao == "abertura":
            if em_posicao and pos.iloc[-1] == 0.0:
                pendente = "Vender"
            elif not em_posicao and pos.iloc[-1] == 1.0 and not cooldown:
                pendente = "Comprar"

        return {
            "precos": nativo[nativo.index >= inicio],
            "compras": compras,
            "vendas": vendas,
            "rf": rf[janela],
            "estrategia": ret_est,
            "bh": ret_bh,
            "r_bruto": r_j,
            "intra": intra_j,
            "trocas": trocas_j,
            "benchmark": ret_bench,
            "m_est": self._metricas(ret_est, rf[janela]),
            "m_bh": self._metricas(ret_bh, rf[janela]),
            "m_bench": m_bench,
            "trades": entradas,
            "stops": stops,
            "turnover_anual": turnover_anual,
            "ir_pago": float(ir_pago_total),
            "win_rate": win_rate,
            "payoff": payoff,
            "tempo_investido": float(investido_vals.mean()),
            "pendente": pendente,
        }

    def _rodar_ativo(
        self,
        ticker: str,
        min_barras: int = 20,
        inicio_corte: pd.Timestamp | None = None,
    ) -> dict | None:
        if self._usa_motor_eventos():
            return self._rodar_ativo_eventos(ticker, min_barras=min_barras, inicio_corte=inicio_corte)

        a = self.a
        base = a.dados_precos[ticker].dropna()
        nativo = a.precos_nativos[ticker].reindex(base.index)
        idx = base.index[nativo.notna().values]
        base, nativo = base[idx], nativo[idx]

        warmup = max(self.sma_longa, a.rsi_janela + 1)
        if inicio_corte is None and len(idx) <= warmup:
            return None

        if self.caixa_rende_rf and ticker in a.taxas_livres.columns:
            rf = a.taxas_livres[ticker].reindex(idx).ffill().fillna(0.0)
        else:
            rf = pd.Series(0.0, index=idx)

        pos = self._posicao(nativo)
        if inicio_corte is None:
            if pos.notna().sum() < 2:
                return None
            inicio = max(pos.first_valid_index(), idx[warmup - 1])
        else:
            if inicio_corte not in idx:
                raise ValueError(f"`inicio_corte` ({inicio_corte}) não pertence ao índice do ativo {ticker}.")
            inicio = inicio_corte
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
        trocas_j = trocas[janela]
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
        turnover_anual = float(trocas_j.mean() * self.a.fator)
        ret_bench = self._retornos_benchmark(ticker, ret_est.index)
        m_bench = self._metricas_benchmark(ret_est, ret_bench)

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
            "trocas": trocas_j,
            "benchmark": ret_bench,
            "m_est": self._metricas(ret_est, rf[janela]),
            "m_bh": self._metricas(ret_bh, rf[janela]),
            "m_bench": m_bench,
            "trades": entradas,
            "stops": 0,
            "turnover_anual": turnover_anual,
            "ir_pago": 0.0,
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
        n_ativos_ir = len(self.resultados) if self.resultados else len(self.a.tickers)
        if self.aliquota_ir > 0.0 and n_ativos_ir >= 2:
            mensagens.append(
                "IR na CARTEIRA: agrega o imposto simulado individualmente por ativo, "
                "sem compensação cruzada de prejuízos entre ativos e com isenção mensal aplicada por ativo."
            )
        ausentes: list[str] = []
        if self.aliquota_ir <= 0.0:
            ausentes.append("imposto de renda")
        if self.slippage_base <= 0.0 and self.impacto_volume <= 0.0:
            ausentes.append("spread/slippage")

        ativos: list[str] = []
        if self.aliquota_ir > 0.0:
            ativos.append(f"IR ({self.aliquota_ir * 100.0:.2g}%)")
        if self.slippage_base > 0.0 or self.impacto_volume > 0.0:
            partes_slip: list[str] = []
            if self.slippage_base > 0.0:
                partes_slip.append(f"base {self.slippage_base * 100.0:.2g}%")
            if self.impacto_volume > 0.0:
                partes_slip.append(f"impacto de volume {self.impacto_volume:g}")
            ativos.append(f"spread/slippage ({', '.join(partes_slip)})")

        partes_lim = ["simulação long-only"]
        if ausentes:
            partes_lim.append(f"sem {', '.join(ausentes)}")
        if ativos:
            partes_lim.append(f"com {', '.join(ativos)} ativos")
        partes_lim.append("sem correção de viés de sobrevivência")
        mensagens.append(
            f"Limitações: {'; '.join(partes_lim)} (detalhes em docs/LIMITATIONS.md)."
        )
        return mensagens

    def executar(self, min_barras: int = 20) -> pd.DataFrame:
        """Executa o backtest para todos os ativos e para a carteira de peso igual.

        Observações
        -----------
        Quando ``aliquota_ir > 0`` em carteira multiativo, a coluna ``IR_Pago`` e os
        retornos líquidos da linha ``CARTEIRA (peso igual)`` agregam o imposto simulado
        individualmente por ativo, sem compensação cruzada de prejuízos entre ativos
        distintos e com eventual isenção mensal (``isencao_mensal_ir``) aplicada por ativo.
        """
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
            e, b, mb = r["m_est"], r["m_bh"], r["m_bench"]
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
                "MaxDD_Duracao_Estrat": e["max_dd_duracao"],
                "MaxDD_Duracao_BH": b["max_dd_duracao"],
                "Calmar_Estrat": e["calmar"],
                "Compras": r["trades"],
                "Stops": r["stops"],
                "Turnover_Anual": r["turnover_anual"],
                "Win_Rate_%": r["win_rate"],
                "Payoff": r["payoff"],
                "Tempo_Investido_%": r["tempo_investido"] * 100.0,
                "IR_Pago": r["ir_pago"],
                "Excesso_Bench_%": mb["excesso_retorno"] * 100.0,
                "Info_Ratio": mb["info_ratio"],
                "Beta_Bench": mb["beta"],
                "Melhor_por_Sharpe": (
                    "Estratégia"
                    if (not np.isnan(e["sharpe"]) and (np.isnan(b["sharpe"]) or e["sharpe"] > b["sharpe"]))
                    else "Buy & Hold"
                ),
            }

        if len(self.resultados) >= 2:
            inicio_comum = max(r["estrategia"].index[0] for r in self.resultados.values())
            eq_est_cols: dict[str, pd.Series] = {}
            for t, r in self.resultados.items():
                s_ret = r["estrategia"].loc[r["estrategia"].index >= inicio_comum]
                if not s_ret.empty:
                    eq_est_cols[t] = (1.0 + s_ret).cumprod()

            eq_est_df = (
                pd.concat(eq_est_cols, axis=1, sort=True).ffill().fillna(1.0)
                if len(eq_est_cols) == len(self.resultados)
                else pd.DataFrame()
            )
            if len(eq_est_df) >= min_barras:
                idx_comum = eq_est_df.index
                eq_est_cart = eq_est_df.mean(axis=1)
                ret_est_cart = eq_est_cart.pct_change().fillna(0.0)
                ret_est_cart.iloc[0] = eq_est_cart.iloc[0] - 1.0

                eq_bh_cols: dict[str, pd.Series] = {}
                for t, r in self.resultados.items():
                    s_r = r["r_bruto"].loc[r["r_bruto"].index >= inicio_comum].copy()
                    if s_r.empty:
                        continue
                    if self.execucao == "abertura":
                        s_intra = r["intra"].reindex(s_r.index)
                        s_r.iloc[0] = (1.0 - self.custo) * (1.0 + s_intra.iloc[0]) - 1.0
                    else:
                        s_r.iloc[0] = (1.0 - self.custo) * (1.0 + s_r.iloc[0]) - 1.0
                    eq_bh_cols[t] = (1.0 + s_r).cumprod()
                eq_bh_df = pd.concat(eq_bh_cols, axis=1, sort=True).reindex(idx_comum).ffill().fillna(1.0)
                eq_bh_cart = eq_bh_df.mean(axis=1)
                ret_bh_cart = eq_bh_cart.pct_change().fillna(0.0)
                ret_bh_cart.iloc[0] = eq_bh_cart.iloc[0] - 1.0

                rf_df = pd.concat({t: r["rf"] for t, r in self.resultados.items()}, axis=1, sort=True)
                rf_med = rf_df.reindex(idx_comum).fillna(0.0).mean(axis=1)

                trocas_df = (
                    pd.concat({t: r["trocas"] for t, r in self.resultados.items()}, axis=1, sort=True)
                    .reindex(idx_comum)
                    .fillna(0.0)
                )
                turnover_cart = float(trocas_df.mean(axis=1).mean() * self.a.fator)

                eq_bench_cols: dict[str, pd.Series] = {}
                for t, r in self.resultados.items():
                    if r["benchmark"] is None:
                        continue
                    s_b = r["benchmark"].dropna()
                    s_b = s_b.loc[s_b.index >= inicio_comum]
                    if not s_b.empty:
                        eq_bench_cols[t] = (1.0 + s_b).cumprod()
                ret_bench_cart: pd.Series | None = None
                if eq_bench_cols:
                    eq_bench_df = (
                        pd.concat(eq_bench_cols, axis=1, sort=True)
                        .reindex(idx_comum)
                        .ffill()
                        .fillna(1.0)
                    )
                    if len(eq_bench_df) >= 2:
                        eq_bench_cart = eq_bench_df.mean(axis=1)
                        ret_bench_cart = eq_bench_cart.pct_change().fillna(0.0)
                        ret_bench_cart.iloc[0] = eq_bench_cart.iloc[0] - 1.0

                self.carteira = {"estrategia": ret_est_cart, "bh": ret_bh_cart, "rf": rf_med}
                if ret_bench_cart is not None:
                    self.carteira["benchmark"] = ret_bench_cart

                e = self._metricas(self.carteira["estrategia"], rf_med)
                b = self._metricas(self.carteira["bh"], rf_med)
                mb_cart = self._metricas_benchmark(ret_est_cart, ret_bench_cart)
                linhas["CARTEIRA (peso igual)"] = {
                    "Anos": round(self._anos(ret_est_cart), 1),
                    "CAGR_Estrat_%": e["cagr"] * 100.0,
                    "CAGR_BH_%": b["cagr"] * 100.0,
                    "Sharpe_Estrat": e["sharpe"],
                    "Sharpe_BH": b["sharpe"],
                    "Sortino_Estrat": e["sortino"],
                    "Sortino_BH": b["sortino"],
                    "MaxDD_Estrat_%": e["max_dd"] * 100.0,
                    "MaxDD_BH_%": b["max_dd"] * 100.0,
                    "MaxDD_Duracao_Estrat": e["max_dd_duracao"],
                    "MaxDD_Duracao_BH": b["max_dd_duracao"],
                    "Calmar_Estrat": e["calmar"],
                    "Compras": np.nan,
                    "Stops": np.nan,
                    "Turnover_Anual": turnover_cart,
                    "Win_Rate_%": np.nan,
                    "Payoff": np.nan,
                    "Tempo_Investido_%": np.nan,
                    "IR_Pago": sum(r["ir_pago"] for r in self.resultados.values()),
                    "Excesso_Bench_%": mb_cart["excesso_retorno"] * 100.0,
                    "Info_Ratio": mb_cart["info_ratio"],
                    "Beta_Bench": mb_cart["beta"],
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

    def avaliar_significancia(
        self,
        n_amostras: int = 1000,
        tamanho_bloco: int | None = None,
        seed: int | None = 42,
    ) -> pd.DataFrame:
        """Avalia a significância estatística do Sharpe via Moving Block Bootstrap."""
        if not self.resultados:
            raise ValueError("Rode executar() antes de avaliar_significancia().")

        linhas: dict[str, dict[str, float | int]] = {}
        for t, r in self.resultados.items():
            res_bs = bootstrap_sharpe(
                r["estrategia"],
                rf=r.get("rf", 0.0),
                fator=self.a.fator,
                n_amostras=n_amostras,
                tamanho_bloco=tamanho_bloco,
                seed=seed,
            )
            linhas[t] = {
                "Sharpe_Obs": res_bs["sharpe_obs"],
                "IC_Inf": res_bs["ic_inf"],
                "IC_Sup": res_bs["ic_sup"],
                "P_Valor": res_bs["p_valor"],
                "Tamanho_Bloco": res_bs["tamanho_bloco"],
            }

        if self.carteira is not None:
            rf_cart = self.carteira.get("rf", 0.0)
            res_bs = bootstrap_sharpe(
                self.carteira["estrategia"],
                rf=rf_cart,
                fator=self.a.fator,
                n_amostras=n_amostras,
                tamanho_bloco=tamanho_bloco,
                seed=seed,
            )
            linhas["CARTEIRA (peso igual)"] = {
                "Sharpe_Obs": res_bs["sharpe_obs"],
                "IC_Inf": res_bs["ic_inf"],
                "IC_Sup": res_bs["ic_sup"],
                "P_Valor": res_bs["p_valor"],
                "Tamanho_Bloco": res_bs["tamanho_bloco"],
            }

        return pd.DataFrame.from_dict(linhas, orient="index")

    @classmethod
    def comparar_estrategias(
        cls,
        analista: AnalistaQuantitativo,
        custo: float = 0.001,
        sma_curta: int | None = None,
        sma_longa: int | None = None,
        caixa_rende_rf: bool = True,
        execucao: str = "abertura",
        stop_loss: float | None = None,
        trailing_stop: float | None = None,
        atr_mult: float | None = None,
        atr_janela: int = 14,
        slippage_base: float = 0.0,
        impacto_volume: float = 0.0,
        capital_inicial: float = 100_000.0,
        aliquota_ir: float = 0.0,
        isencao_mensal_ir: float = 0.0,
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
                stop_loss=stop_loss,
                trailing_stop=trailing_stop,
                atr_mult=atr_mult,
                atr_janela=atr_janela,
                slippage_base=slippage_base,
                impacto_volume=impacto_volume,
                capital_inicial=capital_inicial,
                aliquota_ir=aliquota_ir,
                isencao_mensal_ir=isencao_mensal_ir,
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
                        "MaxDD_Duracao_Estrat": row["MaxDD_Duracao_Estrat"],
                        "MaxDD_Duracao_BH": row["MaxDD_Duracao_BH"],
                        "Calmar_Estrat": row["Calmar_Estrat"],
                        "Compras": row["Compras"],
                        "Stops": row["Stops"],
                        "Turnover_Anual": row["Turnover_Anual"],
                        "Win_Rate_%": row["Win_Rate_%"],
                        "Payoff": row["Payoff"],
                        "Tempo_Investido_%": row["Tempo_Investido_%"],
                        "IR_Pago": row["IR_Pago"],
                        "Excesso_Bench_%": row["Excesso_Bench_%"],
                        "Info_Ratio": row["Info_Ratio"],
                        "Beta_Bench": row["Beta_Bench"],
                        "Vencedor_vs_BH": row["Melhor_por_Sharpe"],
                    }
                )
        return pd.DataFrame(linhas_comp), bts
