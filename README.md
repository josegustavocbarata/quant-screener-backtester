# Quant-Screener-Backtester 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josegustavocbarata/quant-screener-backtester/blob/main/notebooks/demo.ipynb)
![CI](https://github.com/josegustavocbarata/quant-screener-backtester/actions/workflows/ci.yml/badge.svg)


Screener quantitativo multi-mercado e motor de backtest em Python para ações brasileiras e internacionais. Calcula métricas de risco/retorno ajustadas por câmbio e taxa livre de risco histórica (CDI, T-Bill e FRED) e compara estratégias técnicas (`SMA`, `RSI`, `SMA+RSI`) contra *Buy & Hold* sem *look-ahead bias*.

> **Aviso:** Material estritamente educacional e de pesquisa quantitativa. Não constitui recomendação de compra ou venda de ativos.

## Instalação e Uso Rápido

```bash
git clone https://github.com/josegustavocbarata/quant-screener-backtester.git
cd quant-screener-backtester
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
projeto_financas/
├── src/financas/
│   ├── mercados.py     # Tabelas de mercados, sufixos, pares USD e fontes de RF
│   ├── config.py       # Dataclasses validadas, YAML opcional e logging
│   ├── dados.py        # Wrapper yfinance e sessão HTTP resiliente
│   ├── cambio.py       # Conversão cambial cruzada via USD
│   ├── taxas.py        # CDI (BCB), T-Bill (^IRX), FRED (com disjuntor) e capitalização
│   ├── analista.py     # AnalistaQuantitativo (screener e indicadores)
│   ├── backtester.py   # Backtester (SMA, RSI, SMA+RSI e carteira 1/N)
│   ├── graficos.py     # Visualizações interativas Plotly
│   └── diagnostico.py  # Verificação das fontes externas
├── notebooks/demo.ipynb
├── tests/
├── docs/LIMITATIONS.md
└── pyproject.toml
```

## Mercados e Moedas Suportados

Suporte nativo a 24 mercados (EUA, Brasil, Reino Unido, Zona do Euro, Suíça, Japão, Hong Kong, China, Índia, Canadá, Austrália, Coreia do Sul, Taiwan, Singapura, México, países nórdicos e Arábia Saudita) com normalização automática de subunidades (`GBp` → `GBP`). Execute `financas.listar_mercados()` para visualizar a tabela completa de sufixos, benchmarks e fontes de taxa livre de risco.

## Estratégias e Premissas do Backtest

- **`sma`:** comprado quando `SMA curta > SMA longa`; caso contrário, em caixa.
- **`rsi`:** compra quando `RSI < 30` e vende quando `RSI > 55`.
- **`sma_rsi`:** compra em recuos (`RSI < 45`) apenas dentro de tendência de alta (`SMA curta > SMA longa`); sai quando `RSI > 65` ou quando perde a tendência.
- **Execução realista:** sinais gerados no fechamento da barra $t$ são executados na **abertura** da barra $t+1$ (sem *look-ahead*), com custos compostos por operação e remuneração do caixa pela taxa livre de risco histórica do período exato da barra.

## Testes

```bash
pytest -m "not network"
```

## Limitações

Consulte [docs/LIMITATIONS.md](docs/LIMITATIONS.md) para detalhes sobre viés de sobrevivência, limites do Yahoo Finance, aproximação cambial, ausência de impostos/slippage e escopo *long-only*.
