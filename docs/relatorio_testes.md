# Relatório de Testes e Auditoria — `quant-screener-backtester`

- **Baseline de referência:** `v4.1` (fundida na `main`)
- **Branch de trabalho:** `feat/v4.2-walkforward-cache`
- **Data de referência:** 2026-12-26
- **Estado:** Cache local persistente (Passo 2 v4.2) e Lotes 1, 2 e 3 de correções da auditoria implementados e validados; secção *walk-forward* pendente de execução v4.2

## 1. Validação Offline e Lint (v4.2 — Auditoria Concluída)

| Verificação | Comando | Resultado | Observações |
| :--- | :--- | :--- | :--- |
| Lint e estilo | `ruff check src tests` | Aprovado (0 erros) | PEP 8 e regras do projeto sem exceções |
| Testes offline | `pytest -v -m "not network"` | 140 aprovados, 1 deselecionado | Inclui cache persistente e regressões dos Lotes 1, 2 e 3; exclui chamadas externas de mercado |

## 2. Premissas Metodológicas Consolidadas

- **`p_valor` unilateral e tratamento de caixa no bootstrap:** `bootstrap_sharpe` avalia a fração das reamostras com Sharpe `<= 0`; o tamanho efetivo do bloco é limitado a `n - 1` (retornando `NaN` com aviso quando `tamanho_bloco >= n` ou `n < 3`) e reamostras 100% em caixa (`média == 0` e `std == 0`) entram como Sharpe `0.0` em vez de serem descartadas silenciosamente.
- **Recorte pareado de calendários (B3 x EUA):** séries OHLC preservam `NaN` em feriados sem preenchimento sintético (`ffill`), e a linha `CARTEIRA (peso igual)` combina patrimônios acumulados em calendário unificado ordenado (`sort=True`), preservando retornos reais em feriados cruzados.
- **Fallback de taxa livre de risco:** `avaliar_significancia()` utiliza `r.get("rf", 0.0)` e `bootstrap_sharpe()` substitui valores `None` ou não finitos de `rf` por `0.0` sem descartar observações válidas de retornos.
- **Ausência de *look-ahead bias* nos *stops*, slippage e câmbio:** níveis de `stop_loss`, `trailing_stop` e `atr_mult`, bem como a liquidez do slippage por volume e o câmbio em saídas por *stop* intrabarra (`fx_open`/`fx_prev`), utilizam exclusivamente informação causal disponível antes do evento.
- **Fiscalidade e premissa de IR na `CARTEIRA`:** a apuração mensal de IR por ativo consolida o resultado líquido do mês sem tributar prejuízo acumulado e sem gerar crédito fiscal falso. Em carteiras multiativo com `aliquota_ir > 0`, a coluna `IR_Pago` e os retornos líquidos da linha `CARTEIRA (peso igual)` **agregam o imposto simulado individualmente por ativo**, sem compensação cruzada de prejuízos entre ativos distintos e com eventual isenção mensal (`isencao_mensal_ir`) aplicada isoladamente por ativo (documentado também na docstring de `Backtester.executar()` e alertado em `Backtester.avisos()`).

## 3. Correções da Auditoria (Lotes 1, 2 e 3)

### Lote 1 — Dados, Câmbio, Taxas, Cache e Validações
- **Cobertura temporal de RF no cache (#3):** isolamento do horizonte de RF cacheada para impedir vazamento de `bfill` de ativo recente para ativo de histórico longo.
- **Validações de configuração e backtest (#7):** rejeição de tickers malformados, `periodo` inválido, taxas não finitas/complexas, seções YAML nulas e revalidação de `sma_curta < sma_longa` e `rsi_entrada < rsi_saida` após aplicação de defaults.
- **Fuso horário e alinhamento temporal (#8):** unificação de `tornar_naive()` e `normalizar_indice_temporal()` em `DatetimeIndex` UTC *naive*, com suporte a offsets mistos (DST/bolsas), remoção de `NaT`, deduplicação e `acumular_taxa()` imune a deslocamento de 1 dia por timestamps com hora UTC.
- **Integridade do cache e proteção contra falhas parciais (#9, #10, #15):** bloqueio de gravação em cache para falhas parciais de preços/FX e taxa de fallback Plano B; tratamento seguro de `OSError` em remoção, `ttl=NaN`, `agora` *naive* e `ttl=0` sem escrita.
- **Câmbio robusto (#12):** filtro de `Close <= 0` antes da inversão `1/c` em `baixar_cambios()` e limite de `bfill` em `fator_cambio()` com emissão de `logger.warning`.

### Lote 2 — Motor de Backtest, Calendários B3 x EUA e Causalidade
- **Calendários distintos B3 x EUA (#1):** remoção de `ffill` sintético nos OHLC em feriados e composição da `CARTEIRA` sobre curvas de patrimônio acumuladas sem perda de pregões em feriados cruzados.
- **Apuração mensal de IR (#2):** consolidação do resultado líquido mensal de lucros e prejuízos sem gerar crédito falso para meses subsequentes e sem contaminar `ret_trades` individuais (`Win_Rate_%` e `Payoff`).
- **Causalidade em slippage e câmbio intrabarra (#4):** uso de volume causal da barra anterior no cálculo de impacto de liquidez e de câmbio causal (`fx_open` com fallback para `fx_prev`) em saídas por *stop* intrabarra.
- **Volume nulo com impacto de liquidez (#5):** quando `Volume == 0` e `impacto_volume > 0`, aplicação de continuidade causal do último volume válido ou penalidade conservadora com `logger.warning` (sem zerar o slippage).
- **Avisos dinâmicos, Calmar e normalização de chave (#15):** `Backtester.avisos()` passa a refletir dinamicamente IR e spread/slippage ativos; Calmar ignora ruído numérico (`max_dd < -1e-12`); `periodo` e `intervalo` são normalizados em minúsculas na chave de cache.

### Lote 3 — Estatística (`bootstrap_sharpe`) e Documentação de IR na Carteira
- **Saneamento e validação em `bootstrap_sharpe` (#6):** suporte a `rf=None` e escalares não finitos (`NaN`/`inf`) como `0.0`, compatibilidade de `retornos` como `pd.Series` com `rf` em `np.ndarray`/`list`/`tuple`, limpeza de valores não finitos em `rf` via `np.where(np.isfinite(rf_bruto), rf_bruto, 0.0)` sem descartar observações válidas de `retornos`, e validação de `fator` finito positivo e inteiros positivos para `n_amostras` e `tamanho_bloco`.
- **Prevenção de bootstrap degenerado e viés em caixa (#11):** limite efetivo de `tamanho_bloco` a `n - 1`; quando `tamanho_bloco >= n` ou `n < 3`, emissão de `logger.warning` e retorno de `ic_inf=NaN`, `ic_sup=NaN` e `p_valor=NaN`; reamostras 100% em caixa (`média == 0`, `std == 0`) contabilizadas como Sharpe `0.0` no cálculo de IC e `p_valor`, com `logger.warning` quando fração relevante (`>= 5%`) apresenta variância nula.
- **Premissa explícita de IR na `CARTEIRA` (#13):** documentação explícita na docstring de `Backtester.executar()`, aviso dedicado em `Backtester.avisos()` quando `aliquota_ir > 0` em carteira multiativo, validação automatizada em `tests/test_backtester.py` e registro formal neste relatório.

## 4. Casos Extremos Cobertos

- Séries curtas (`n < 2` e `n < 3`), `tamanho_bloco >= n`, séries constantes (`desvio == 0`), reamostras majoritariamente em caixa (`std == 0`, `média == 0`) e entradas `rf`/`fator` inválidas no *Moving Block Bootstrap* (`bootstrap_sharpe` / `avaliar_significancia`).
- Consistência entre motores vetorizado e bar-a-bar, calendários B3 x EUA com feriados distintos, apuração mensal de IR (incluindo premissa por ativo na `CARTEIRA`), métricas de duração de *drawdown* (`MaxDD_Duracao_*`) e `Turnover_Anual`.
- Cache local persistente: hit sem nova coleta, expiração por TTL, sobrescrita via `forcar_atualizacao=True`, isolamento por `moeda_base` e horizonte de RF, normalização/preservação de `DatetimeIndex` (*tz-aware* -> UTC *naive*, nome e ordenação), recuperação limpa de `.parquet`/`.meta.json` corrompidos ou `versao_schema` incompatível e fallback seguro sem `pyarrow`.

## 5. Cache Local Persistente de Dados Brutos (v4.2 — Passo 2)

- **Escopo estrito:** cache aplicado exclusivamente aos dados brutos coletados em `AnalistaQuantitativo.extrair_dados()` (`precos` OHLCV, `fx` cambial e `rf` taxa livre de risco). Indicadores, screener, custos, stops e backtest nunca são cacheados.
- **Diretório padrão e isolamento:** caminho relativo `.cache/financas` (ignorado via `.gitignore`), sobrescrevível por `ConfigAnalise.cache_dir` ou pela variável de ambiente `FINANCAS_CACHE_DIR`. A fixture `autouse=True` em `tests/conftest.py` redireciona `FINANCAS_CACHE_DIR` para `tmp_path / "cache_test"` em todos os testes.
- **Chave canónica (SHA-256, 16 hex):** gerada sobre payload JSON ordenado contendo `tickers` (normalizados e ordenados), `periodo` e `intervalo` (em minúsculas), `moeda_base` (normalizada em minúsculas para isolar `"USD"`, `"BRL"` e `"auto"`), `tipo_serie` e `versao_schema=1`.
- **Escrita atómica e integridade:** cada entrada grava `<chave>.parquet` (via `pyarrow`) e `<chave>.meta.json` (`criado_em` em UTC, `parametros` e `versao_schema`) usando `tempfile.NamedTemporaryFile(dir=..., delete=False)` seguido de `os.replace()`. Antes de gravar e após ler, o índice temporal é normalizado para `DatetimeIndex` UTC *naive*, com `index.name` preservado e ordenado com `sort_index()`.
- **TTL e recuperação de falhas:** TTL padrão de **24,0 horas** (`cache_ttl_horas`), com bypass por `usar_cache=False` ou renovação forçada por `forcar_atualizacao=True`. Arquivos `.parquet`/`.meta.json` corrompidos, incompletos ou com `versao_schema` incompatível geram `logger.warning(...)`, são removidos automaticamente e retornam *cache miss* (`None`) para recoleta transparente.

## 6. Matriz Walk-Forward *In-Sample* vs. *Out-of-Sample* (v4.2 — Em Aberto)

> Preencher após a implementação e execução do módulo de validação *walk-forward*.

| Janela | Período Treino (IS) | Período Teste (OOS) | Sharpe IS | Sharpe OOS | Razão OOS/IS | MaxDD OOS | Turnover Anual |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| W1 | — | — | — | — | — | — | — |
| W2 | — | — | — | — | — | — | — |
