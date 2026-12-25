# Relatório de Testes e Auditoria — `quant-screener-backtester`

- **Baseline de referência:** `v4.1` (fundida na `main`)
- **Branch de trabalho:** `feat/v4.2-walkforward-cache`
- **Data de referência:** 2026-12-25
- **Estado:** Baseline offline validado; secção *walk-forward* pendente de execução v4.2

## 1. Validação Offline e Lint (Baseline v4.1)

| Verificação | Comando | Resultado | Observações |
| :--- | :--- | :--- | :--- |
| Lint e estilo | `ruff check src tests` | Aprovado (0 erros) | Sem alterações de regra |
| Testes offline | `pytest -v -m "not network"` | 77 aprovados, 1 deselecionado | Exclui chamadas externas de mercado |

## 2. Premissas Metodológicas Consolidadas (v4.1)

- **`p_valor` unilateral:** avalia a hipótese de o Sharpe observado superar o bloco nulo reamostrado; registar explicitamente nos relatórios para não confundir com teste bicaudal.
- **Recorte pareado de calendários:** métricas comparativas contra *benchmark* e carteira usam interseção temporal alinhada (`reindex` / `sort=True`), evitando distorções por feriados distintos entre B3 e EUA.
- **Fallback de taxa livre de risco:** `avaliar_significancia()` utiliza `r.get("rf", 0.0)` para não falhar quando a chave `rf` não está preenchida no dicionário de resultado.
- **Ausência de *look-ahead bias* nos *stops* intrabarra:** níveis de `stop_loss`, `trailing_stop` e `atr_mult` só podem reagir a informação disponível até ao fecho/abertura anterior, nunca a máximos/mínimos futuros.
- **Fiscalidade e fricção:** apuração de IR não tributa prejuízo acumulado, consolida `IR_Pago` e aplica *slippage* condicionado a volume.

## 3. Casos Extremos Cobertos

- Séries curtas (`n < 2`) e séries constantes (`desvio == 0`) no *Moving Block Bootstrap* (`bootstrap_sharpe` / `avaliar_significancia`).
- Consistência entre motores de carteira e métricas de duração de *drawdown* (`MaxDD_Duracao_*`) e `Turnover_Anual`.

## 4. Matriz Walk-Forward *In-Sample* vs. *Out-of-Sample* (v4.2 — Em Aberto)

> Preencher após a implementação e execução do módulo de validação *walk-forward*.

| Janela | Período Treino (IS) | Período Teste (OOS) | Sharpe IS | Sharpe OOS | Razão OOS/IS | MaxDD OOS | Turnover Anual |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| W1 | — | — | — | — | — | — | — |
| W2 | — | — | — | — | — | — | — |