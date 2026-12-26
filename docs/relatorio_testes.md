# Relatório de Testes e Auditoria — `quant-screener-backtester`

- **Baseline de referência:** `v4.1` (fundida na `main`)
- **Branch de trabalho:** `feat/v4.2-walkforward-cache`
- **Data de referência:** 2026-12-26
- **Estado:** Cache local persistente (Passo 2 v4.2) implementado e validado; secção *walk-forward* pendente de execução v4.2

## 1. Validação Offline e Lint (v4.2 — Passo 2)

| Verificação | Comando | Resultado | Observações |
| :--- | :--- | :--- | :--- |
| Lint e estilo | `ruff check src tests` | Aprovado (0 erros) | Sem alterações de regra |
| Testes offline | `pytest -v -m "not network"` | 89 aprovados, 1 deselecionado | +12 testes de cache; exclui chamadas externas de mercado |

## 2. Premissas Metodológicas Consolidadas (v4.1)

- **`p_valor` unilateral:** avalia a hipótese de o Sharpe observado superar o bloco nulo reamostrado; registar explicitamente nos relatórios para não confundir com teste bicaudal.
- **Recorte pareado de calendários:** métricas comparativas contra *benchmark* e carteira usam interseção temporal alinhada (`reindex` / `sort=True`), evitando distorções por feriados distintos entre B3 e EUA.
- **Fallback de taxa livre de risco:** `avaliar_significancia()` utiliza `r.get("rf", 0.0)` para não falhar quando a chave `rf` não está preenchida no dicionário de resultado.
- **Ausência de *look-ahead bias* nos *stops* intrabarra:** níveis de `stop_loss`, `trailing_stop` e `atr_mult` só podem reagir a informação disponível até ao fecho/abertura anterior, nunca a máximos/mínimos futuros.
- **Fiscalidade e fricção:** apuração de IR não tributa prejuízo acumulado, consolida `IR_Pago` e aplica *slippage* condicionado a volume.

## 3. Casos Extremos Cobertos

- Séries curtas (`n < 2`) e séries constantes (`desvio == 0`) no *Moving Block Bootstrap* (`bootstrap_sharpe` / `avaliar_significancia`).
- Consistência entre motores de carteira e métricas de duração de *drawdown* (`MaxDD_Duracao_*`) e `Turnover_Anual`.
- Cache local persistente: hit sem nova coleta, expiração por TTL, sobrescrita via `forcar_atualizacao=True`, isolamento por `moeda_base`, normalização/preservação de `DatetimeIndex` (*tz-aware* -> UTC *naive*, nome e ordenação), recuperação limpa de `.parquet`/`.meta.json` corrompidos ou `versao_schema` incompatível e fallback seguro sem `pyarrow`.

## 4. Cache Local Persistente de Dados Brutos (v4.2 — Passo 2)

- **Escopo estrito:** cache aplicado exclusivamente aos dados brutos coletados em `AnalistaQuantitativo.extrair_dados()` (`precos` OHLCV, `fx` cambial e `rf` taxa livre de risco). Indicadores, screener, custos, stops e backtest nunca são cacheados.
- **Diretório padrão e isolamento:** caminho relativo `.cache/financas` (ignorado via `.gitignore`), sobrescrevível por `ConfigAnalise.cache_dir` ou pela variável de ambiente `FINANCAS_CACHE_DIR`. A fixture `autouse=True` em `tests/conftest.py` redireciona `FINANCAS_CACHE_DIR` para `tmp_path / "cache_test"` em todos os testes.
- **Chave canónica (SHA-256, 16 hex):** gerada sobre payload JSON ordenado contendo `tickers` (normalizados e ordenados), `periodo`, `intervalo`, `moeda_base` (normalizada em minúsculas para isolar `"USD"`, `"BRL"` e `"auto"`), `tipo_serie` e `versao_schema=1`.
- **Escrita atómica e integridade:** cada entrada grava `<chave>.parquet` (via `pyarrow`) e `<chave>.meta.json` (`criado_em` em UTC, `parametros` e `versao_schema`) usando `tempfile.NamedTemporaryFile(dir=..., delete=False)` seguido de `os.replace()`. Antes de gravar e após ler, o índice temporal é normalizado para `DatetimeIndex` UTC *naive*, com `index.name` preservado e ordenado com `sort_index()`.
- **TTL e recuperação de falhas:** TTL padrão de **24,0 horas** (`cache_ttl_horas`), com bypass por `usar_cache=False` ou renovação forçada por `forcar_atualizacao=True`. Arquivos `.parquet`/`.meta.json` corrompidos, incompletos ou com `versao_schema` incompatível geram `logger.warning(...)`, são removidos automaticamente e retornam *cache miss* (`None`) para recoleta transparente.

## 5. Matriz Walk-Forward *In-Sample* vs. *Out-of-Sample* (v4.2 — Em Aberto)

> Preencher após a implementação e execução do módulo de validação *walk-forward*.

| Janela | Período Treino (IS) | Período Teste (OOS) | Sharpe IS | Sharpe OOS | Razão OOS/IS | MaxDD OOS | Turnover Anual |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| W1 | — | — | — | — | — | — | — |
| W2 | — | — | — | — | — | — | — |