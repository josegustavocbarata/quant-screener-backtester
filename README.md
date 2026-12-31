# Quant-Screener-Backtester

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://quant-screener-backtester.streamlit.app)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/josegustavocbarata/quant-screener-backtester/blob/main/notebooks/demo.ipynb)
[![CI](https://github.com/josegustavocbarata/quant-screener-backtester/actions/workflows/ci.yml/badge.svg)](https://github.com/josegustavocbarata/quant-screener-backtester/actions/workflows/ci.yml)

Screener quantitativo multi-mercado e motor de backtest em Python para ações brasileiras e internacionais. Calcula métricas de risco/retorno ajustadas por câmbio e taxa livre de risco histórica (CDI, T-Bill e FRED) e compara estratégias técnicas (`SMA`, `RSI`, `SMA+RSI`) contra *Buy & Hold* sem *look-ahead bias*.

- **Multi-mercado e câmbio:** suporte a 24 bolsas com conversão cruzada via USD e normalização de subunidades (`GBp` → `GBP`).
- **Realismo operacional:** execução em $t+1$, corretagem, *slippage* proporcional ao volume, stop ATR causal (`shift(1)`) e livro fiscal mensal em BRL (compensação de prejuízos e isenção de R$ 20 mil para `.SA`).
- **Validação estatística:** *Walk-Forward* (*rolling* e *anchored*) e *Moving Block Bootstrap* para testar significância do Sharpe fora da amostra.
- **Engenharia e qualidade:** cache persistente em Parquet com escrita atômica (`pyarrow`), interface interativa em Streamlit, lint com Ruff e suíte automatizada com Pytest no GitHub Actions.

> Aviso: material educacional e de pesquisa quantitativa; não constitui recomendação de compra ou venda de ativos.

## Instalação e uso rápido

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

## Interface web (Streamlit Community Cloud)

A aplicação web interativa (`app.py`) expõe Screener, Backtest e Validação Walk-Forward em tempo real:

- **Demo ao vivo:** [https://quant-screener-backtester.streamlit.app](https://quant-screener-backtester.streamlit.app)

Para executar localmente (porta padrão `8501`, conforme `.streamlit/config.toml`):

```bash
pip install -r requirements.txt
streamlit run app.py
```

Para publicar ou reimplantar no **Streamlit Community Cloud**:

1. Conecte o repositório `josegustavocbarata/quant-screener-backtester` no [share.streamlit.io](https://share.streamlit.io/), selecionando a branch `main`, o arquivo principal `app.py` e Python `3.11` ou `3.12`.
2. O arquivo `requirements.txt` já inclui `.` ao final para que o instalador (`uv`/`pip`) instale automaticamente o pacote `financas` a partir de `pyproject.toml`, e `.streamlit/config.toml` configura `port = 8501`, `headless = true` e `address = "0.0.0.0"`.
3. **(Opcional) Keep-alive automático:** o workflow `.github/workflows/keep-alive-streamlit.yml` envia requisições HTTP periódicas ao app; basta definir a variável ou secret `STREAMLIT_APP_URL` em **Settings → Secrets and variables → Actions** com a URL exata `https://<seu-subdominio>.streamlit.app` (se não estiver configurada, o job encerra sem falhar).

## Estrutura do repositório

```text
quant-screener-backtester/
├── .github/workflows/
│   ├── ci.yml                  # Lint (Ruff) e testes offline (Pytest)
│   └── keep-alive-streamlit.yml # Ping periódico opcional para o app no Streamlit Cloud
├── .streamlit/
│   └── config.toml             # Tema e servidor Streamlit (porta 8501)
├── src/financas/
│   ├── mercados.py     # Tabelas de mercados, sufixos, pares USD e fontes de RF
│   ├── config.py       # Dataclasses validadas (ConfigAnalise, ConfigBacktest, ConfigWalkForward), YAML e logging
│   ├── cache.py        # Cache local persistente em Parquet + JSON com escrita atômica e TTL
│   ├── dados.py        # Wrapper yfinance e sessão HTTP com retentativas
│   ├── cambio.py       # Conversão cambial cruzada via USD
│   ├── taxas.py        # CDI (BCB), T-Bill (^IRX), FRED (com disjuntor) e capitalização
│   ├── analista.py     # AnalistaQuantitativo (screener e indicadores)
│   ├── backtester.py   # Backtester (SMA, RSI, SMA+RSI, stops, slippage, IR e carteira 1/N)
│   ├── estatistica.py  # Moving Block Bootstrap (bootstrap_sharpe)
│   ├── walkforward.py  # Validação walk-forward out-of-sample (rolling e anchored)
│   ├── graficos.py     # Visualizações interativas Plotly
│   └── diagnostico.py  # Verificação das fontes externas
├── notebooks/
│   ├── demo.ipynb
│   └── estudo_walkforward.ipynb
├── docs/
│   ├── LIMITATIONS.md
│   ├── relatorio_testes.md
│   └── imagens/
├── tests/
├── app.py              # Interface web Streamlit
├── requirements.txt    # Dependências de deploy (inclui `.` para instalar `financas`)
└── pyproject.toml
```

## Mercados, estratégias e premissas

O pacote suporta 24 mercados (EUA, Brasil, Reino Unido, Zona do Euro, Suíça, Japão, Hong Kong, China, Índia, Canadá, Austrália, Coreia do Sul, Taiwan, Singapura, México, países nórdicos e Arábia Saudita) com normalização automática de subunidades (`GBp` → `GBP`). A função `financas.listar_mercados()` exibe a tabela de sufixos, benchmarks e fontes de taxa livre de risco.

| Estratégia | Regra de entrada | Regra de saída |
| --- | --- | --- |
| `sma` | Comprado enquanto `SMA curta > SMA longa` | Permanece em caixa quando `SMA curta <= SMA longa` |
| `rsi` | Compra quando `RSI < 30` (parametrizável) | Vende quando `RSI > 55` (parametrizável) |
| `sma_rsi` | Compra em recuos (`RSI < 45`) com `SMA curta > SMA longa` | Vende quando `RSI > 65` ou quando perde a tendência |

Os sinais calculados no fechamento da barra $t$ são executados na abertura da barra $t+1$ (sem *look-ahead*), com custos compostos por operação, *slippage* proporcional ao volume (`impacto_volume`), paradas intrabarra por ATR deslocado (`shift(1)`) e remuneração do caixa pela taxa livre de risco histórica da barra. Quando `aliquota_ir > 0`, a linha `CARTEIRA (peso igual)` simula cada ativo com `capital_inicial / N` (entrada zerada em `inicio_comum`) sob livro fiscal mensal consolidado em BRL, com compensação de prejuízos acumulados e isenção mensal (`isencao_mensal_ir`, em BRL) restrita a tickers brasileiros (`.SA`).

## Validação walk-forward out-of-sample

O módulo `financas.walkforward` (`ValidadorWalkForward`, `ConfigWalkForward`, `ResultadoWalkForward`, `JanelaWalkForward`, `gerar_janelas_walkforward`) executa validação temporal nos modos deslizante (`modo="rolling"`) ou expansivo (`modo="anchored"`), com `janela_treino`, `janela_teste` e `passo` (padrão igual a `janela_teste`), garantindo `fim_treino < inicio_teste` em cada fold.

Em cada fold, `grade_parametros` é otimizada sobre `[inicio_treino, fim_treino]` (exigindo `janela_treino - max_warmup >= 20`) segundo `criterio_selecao` (`"sharpe"`, `"retorno_total"`, `"calmar"` ou `"sortino"`) e `min_trades_treino`, com desempate determinístico. Os sinais OOS usam histórico causal desde `idx[0]` até `fim_teste` e são avaliados em passagem única contínua, preservando posição aberta, *gaps*, patrimônio e livro fiscal entre folds; folds sem combinações elegíveis permanecem em caixa. O resultado consolida a curva patrimonial OOS, a *Walk-Forward Efficiency* (`WFE` de retorno e Sharpe com pisos de `0,01` e `0,1` no denominador IS), a estabilidade/rotatividade de parâmetros e o teste via `bootstrap_sharpe`.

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
res_aapl = wf.resultados["AAPL"]
```

## Estudo empírico: B3 × EUA (walk-forward)

O estudo em [notebooks/estudo_walkforward.ipynb](notebooks/estudo_walkforward.ipynb) avalia 10 ativos líquidos — cinco da B3 (`PETR4.SA`, `VALE3.SA`, `ITUB4.SA`, `BBDC4.SA`, `BOVA11.SA`) e cinco dos EUA (`SPY`, `QQQ`, `AAPL`, `MSFT`, `NVDA`) — entre `2021-12-28` e `2026-12-28` (1.289 datas diárias na união dos calendários), convertidos para `BRL` via `USDBRL=X` e descontados pelo CDI histórico (`12,62% a.a.` médios). A janela *out-of-sample* (OOS) da carteira `1/N` cobre `2022-12-29` a `2026-10-06` (970 datas) nos modos *rolling* (treino fixo de 252 pregões) e *anchored* (treino expansivo a partir de 252 pregões), com blocos OOS de 63 pregões, passo 63 e otimização por Sharpe (`min_trades_treino=2`). Foram avaliadas duas estratégias *long-only* com execução na abertura seguinte, caixa remunerado pelo CDI e stop ATR causal (`atr_mult=2.5`, janela 14): cruzamento de médias (`sma_curta` em `[10, 20, 50]` × `sma_longa` em `[50, 100, 150]`) e reversão à média por RSI (`rsi_entrada` em `[25, 30, 35]` × `rsi_saida` em `[55, 65, 75]`). As fricções incluem corretagem de `0,10%`, *slippage* base de `0,05%`, impacto de volume (`impacto_volume=0.05` sobre R$ 10 milhões por ativo) e IR mensal de `15%` em BRL com compensação de prejuízo e isenção mensal de R$ 20.000 restrita a ativos `.SA`.

Resultados consolidados da carteira de pesos iguais (`1/N`, em BRL) no período OOS:

| Cenário | Retorno Líquido OOS | CAGR OOS | Sharpe OOS | Max Drawdown OOS | WFE (Ret. / Sharpe) | p-valor (Block Bootstrap) | Impacto de custos + IR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| SMA (rolling) | +69,53% | 14,70% | 0,47 | -3,23% | 0,97 / 1,20 | 0,24 | -6,40 p.p. (-0,98 custos; -5,42 IR; R$ 4,36 mi) |
| SMA (anchored) | +67,83% | 14,40% | 0,43 | -3,23% | 0,77 / 0,25 | 0,36 | IR pago: R$ 3,50 mi |
| RSI (rolling) | +64,37% | 13,78% | 0,38 | -2,68% | 0,87 / -0,44 | 0,10 | -7,24 p.p. (-3,85 custos; -3,39 IR; R$ 2,62 mi) |
| RSI (anchored) | +59,74% | 12,94% | 0,13 | -2,68% | 0,94 / 0,48 | 0,27 | IR pago: R$ 2,20 mi |
| Buy & Hold (1/N) | +273,84% | 40,86% | 1,07 | -26,01% | — | 0,00 | Referência sem giro |

Os p-valores dos quatro cenários ativos provêm do *Moving Block Bootstrap* do validador (1.000 amostras); na chamada direta a `bootstrap_sharpe` com 2.000 amostras e bloco de 10 dias (base também do *Buy & Hold*), os p-valores ativos ficam entre `0,10` e `0,35`, com intervalos de confiança de 95% cruzando zero em todos os cenários ativos, frente a `[0,28; 1,92]` no *Buy & Hold*. A decomposição de fricções no modo *rolling* mostra que, em `SMA`, o retorno OOS recua de `+75,93%` bruto (Sharpe `0,72`) para `+74,95%` (`0,67`) após custos e impacto e para `+69,53%` (`0,47`) após IR; em `RSI`, cai de `+71,61%` bruto (`0,78`) para `+67,76%` (`0,56`) após custos e impacto e para `+64,37%` (`0,38`) após IR.

![Matriz de correlação entre ativos da B3 e dos EUA](docs/imagens/estudo_correlacao_mercados.png)

![Curva patrimonial out-of-sample da carteira híbrida](docs/imagens/estudo_curva_patrimonio_oos.png)

![Walk-Forward Efficiency e intervalo de confiança do Sharpe via block bootstrap](docs/imagens/estudo_wfe_bootstrap_sharpe.png)

A correlação média diária em BRL entre B3 e EUA foi de `0,13` (mínima de `0,00` e máxima de `0,29`), abaixo das médias intra-B3 (`0,42`) e intra-EUA (`0,72`). A diversificação em pesos iguais reduziu o drawdown máximo OOS da carteira para `-3,23%` em `SMA` e `-2,68%` em `RSI`, abaixo das perdas individuais de cada papel (como `-20,37%` em `NVDA` no `SMA rolling` e `-12,25%` em `AAPL` no `RSI rolling`). Por outro lado, todas as estratégias ativas ficaram abaixo do *Buy & Hold* em retorno (`+59,74%` a `+69,53%` vs. `+273,84%`) e Sharpe (`0,13` a `0,47` vs. `1,07`), pois a permanência em caixa e os acionamentos do stop ATR (`37` a `80` paradas somadas nos ativos) limitaram a captura de altas prolongadas em `NVDA` (`108,75%` de CAGR OOS) e `PETR4.SA` (`47,28%` de CAGR OOS).

O modo *rolling* superou o *anchored* em retorno e Sharpe OOS nas duas estratégias (`+69,53%` e `0,47` contra `+67,83%` e `0,43` em `SMA`; `+64,37%` e `0,38` contra `+59,74%` e `0,13` em `RSI`), mesmo com maior rotatividade de parâmetros entre folds (`22,2%` a `90,9%` nos ativos em *rolling*, frente a `0,0%` a `38,5%` em *anchored*). Apesar de responder mais rápido às mudanças de regime do período 2022–2026, nenhuma configuração ativa manteve significância estatística ao nível de 5% no *block bootstrap* após custos e IR (individualmente, apenas `QQQ` atingiu `p = 0,04` em `RSI anchored` e `0,05` em `RSI rolling`).

Os custos operacionais, o impacto de liquidez e o IR reduziram o Sharpe OOS de `0,72` para `0,47` em `SMA (rolling)` e de `0,78` para `0,38` em `RSI (rolling)`. Ao elevar `impacto_volume` de `0,00` para `0,15` (mandato de R$ 10 milhões por ativo), o CAGR médio OOS dos ativos da B3 caiu de `15,29%` para `13,78%` em `SMA` (Sharpe médio de `0,19` para `0,04`) e de `11,92%` para `11,18%` em `RSI`, enquanto a média dos ativos dos EUA variou menos de `0,02 p.p.` devido ao maior volume financeiro diário.

O experimento possui limitações práticas: a amostra cobre apenas 10 ativos líquidos selecionados *ex post* (sujeita a viés de sobrevivência), o backtest é exclusivamente *long-only* sem custo de aluguel para operações vendidas, a simulação não modela livro de ofertas intradiário nem taxas de custódia/remessa cambial e o retorno líquido apresenta sensibilidade direta aos parâmetros de impacto de volume em papéis de menor liquidez relativa.

## Testes e reprodução

Para validar o estilo de código e executar a suíte offline de testes:

```bash
ruff check src tests app.py
pytest -v -m "not network"
```

Para reproduzir integralmente o estudo walk-forward e regerar os gráficos em `docs/imagens/`:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/estudo_walkforward.ipynb
```

## Limitações

Consulte [docs/LIMITATIONS.md](docs/LIMITATIONS.md) para detalhes sobre viés de sobrevivência, limites do Yahoo Finance, aproximação cambial, premissas simplificadas de custos/slippage/IR e escopo *long-only*.
