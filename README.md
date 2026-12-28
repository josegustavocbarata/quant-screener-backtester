# Quant-Screener-Backtester 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josegustavocbarata/quant-screener-backtester/blob/main/notebooks/demo.ipynb)
[![CI](https://github.com/josegustavocbarata/quant-screener-backtester/actions/workflows/ci.yml/badge.svg)](https://github.com/josegustavocbarata/quant-screener-backtester/actions/workflows/ci.yml)


Screener quantitativo multi-mercado e motor de backtest em Python para ações brasileiras e internacionais. Calcula métricas de risco/retorno ajustadas por câmbio e taxa livre de risco histórica (CDI, T-Bill e FRED) e compara estratégias técnicas (`SMA`, `RSI`, `SMA+RSI`) contra *Buy & Hold* sem *look-ahead bias*.

> **Aviso:** Material estritamente educacional e de pesquisa quantitativa. Não constitui recomendação de compra ou venda de ativos.

## Instalação e Uso Rápido

```bash
git clone https://github.com/josegustavocbarata/quant-screener-backtester.git
cd quant-screener-backtester
pip install .          # instalação padrão
# ou, para desenvolvimento e testes:
pip install -e ".[dev]"
```

```python
from financas import AnalistaQuantitativo, Backtester, ConfigAnalise, ConfigBacktest, graficos

cfg_a = ConfigAnalise(tickers=["AAPL", "MSFT", "PETR4.SA"], periodo="5y", moeda_base="auto")
analista = AnalistaQuantitativo.de_config(cfg_a)
analista.extrair_dados()
screener = analista.processar_screener()

bt = Backtester.de_config(analista, ConfigBacktest(estrategia="sma_rsi", custo=0.001))
resumo = bt.executar()

graficos.gerar_dashboard(analista, exibir=True)
```

## Estrutura do Repositório

```text
quant-screener-backtester/
├── src/financas/
│   ├── mercados.py     # Tabelas de mercados, sufixos, pares USD e fontes de RF
│   ├── config.py       # Dataclasses validadas (ConfigAnalise, ConfigBacktest, ConfigWalkForward), YAML e logging
│   ├── cache.py        # Cache local persistente em Parquet + JSON com escrita atómica e TTL
│   ├── dados.py        # Wrapper yfinance e sessão HTTP resiliente
│   ├── cambio.py       # Conversão cambial cruzada via USD
│   ├── taxas.py        # CDI (BCB), T-Bill (^IRX), FRED (com disjuntor) e capitalização
│   ├── analista.py     # AnalistaQuantitativo (screener e indicadores)
│   ├── backtester.py   # Backtester (SMA, RSI, SMA+RSI, stops, slippage, IR e carteira 1/N)
│   ├── estatistica.py  # Moving Block Bootstrap (bootstrap_sharpe)
│   ├── walkforward.py  # Validação walk-forward out-of-sample (rolling e anchored)
│   ├── graficos.py     # Visualizações interativas Plotly
│   └── diagnostico.py  # Verificação das fontes externas
├── notebooks/demo.ipynb
├── tests/
├── docs/LIMITATIONS.md
├── docs/relatorio_testes.md
└── pyproject.toml
```

## Mercados e Moedas Suportados

Suporte nativo a 24 mercados (EUA, Brasil, Reino Unido, Zona do Euro, Suíça, Japão, Hong Kong, China, Índia, Canadá, Austrália, Coreia do Sul, Taiwan, Singapura, México, países nórdicos e Arábia Saudita) com normalização automática de subunidades (`GBp` → `GBP`). Execute `financas.listar_mercados()` para visualizar a tabela completa de sufixos, benchmarks e fontes de taxa livre de risco.

## Estratégias e Premissas do Backtest

- **`sma`:** comprado quando `SMA curta > SMA longa`; caso contrário, em caixa.
- **`rsi`:** compra quando `RSI < 30` e vende quando `RSI > 55`.
- **`sma_rsi`:** compra em recuos (`RSI < 45`) apenas dentro de tendência de alta (`SMA curta > SMA longa`); sai quando `RSI > 65` ou quando perde a tendência.
- **Execução realista:** sinais gerados no fechamento da barra $t$ são executados na **abertura** da barra $t+1$ (sem *look-ahead*), com custos compostos por operação e remuneração do caixa pela taxa livre de risco histórica do período exato da barra.
- **Fiscalidade consolidada em BRL:** quando `aliquota_ir > 0`, a linha `CARTEIRA (peso igual)` simula cada ativo com `capital_inicial / N` (entrada zerada em `inicio_comum`) sob livro fiscal mensal consolidado em BRL, com compensação cruzada de prejuízos entre ativos e isenção mensal (`isencao_mensal_ir`, em BRL) restrita exclusivamente a tickers brasileiros (`.SA`), mantendo a mesma restrição de isenção nas linhas individuais.

## Validação Walk-Forward Out-of-Sample

O módulo `financas.walkforward` (`ValidadorWalkForward`, `ConfigWalkForward`, `ResultadoWalkForward`, `JanelaWalkForward`, `gerar_janelas_walkforward`) executa validação temporal fora da amostra sem *look-ahead bias*:

- **Modos:** janelas deslizantes (`modo="rolling"`) ou expansivas (`modo="anchored"`), com `janela_treino`, `janela_teste` e `passo` (padrão igual a `janela_teste`), garantindo estritamente `fim_treino < inicio_teste` em cada fold.
- **Otimização e isolamento causal:** em cada fold `k`, a grade de parâmetros (`grade_parametros`, como combinações de `sma_curta`/`sma_longa` ou `rsi_entrada`/`rsi_saida`) é otimizada exclusivamente sobre `[inicio_treino, fim_treino]` (subjanela IS comum exigindo `janela_treino - max_warmup >= 20`) segundo `criterio_selecao` (`"sharpe"`, `"retorno_total"`, `"calmar"` ou `"sortino"`), respeitando `min_trades_treino` com desempate determinístico. Os sinais OOS de cada fold usam contexto estritamente causal desde `idx[0]` até `fim_teste` (preservando EWM/estado no modo `rolling`, sem acesso a barras futuras) e são avaliados em **passagem única contínua** sobre a série encadeada — com estado inicial zerado apenas no fold 1, preservando posição aberta, *gaps*, patrimônio e livro fiscal entre folds consecutivos; folds sem combinações elegíveis ficam em caixa com aviso explícito.
- **Métricas consolidadas OOS:** constrói a curva de patrimônio out-of-sample contínua de todos os folds, eficiência walk-forward (`WFE` de retorno e Sharpe anualizados OOS vs. IS) calculada exclusivamente sobre folds elegíveis com pisos materiais no denominador (`0.01` para retorno anualizado IS e `0.1` para Sharpe IS, sinalizando `wfe_indefinido` abaixo do piso), estabilidade/rotatividade dos parâmetros por fold e significância estatística via `bootstrap_sharpe`.

```python
from financas import ConfigBacktest, ConfigWalkForward, ValidadorWalkForward

cfg_bt = ConfigBacktest(estrategia="sma", custo=0.001)
cfg_wf = ConfigWalkForward(
    modo="rolling",
    janela_treino=60,
    janela_teste=13,
    grade_parametros={"sma_curta": [5, 10, 15], "sma_longa": [20, 30, 40]},
    criterio_selecao="sharpe",
    min_trades_treino=2,
)
wf = ValidadorWalkForward.de_config(analista, cfg_bt, cfg_wf)
resumo_oos = wf.executar()
res_aapl = wf.resultados["AAPL"]  # folds, curva_patrimonio_oos, wfe, estabilidade_parametros, significancia_oos
```

## Testes

```bash
ruff check src tests
pytest -v -m "not network"
```

## Limitações

Consulte [docs/LIMITATIONS.md](docs/LIMITATIONS.md) para detalhes sobre viés de sobrevivência, limites do Yahoo Finance, aproximação cambial, premissas simplificadas de custos/slippage/IR e escopo *long-only*.
