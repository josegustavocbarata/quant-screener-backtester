# Relatório de Testes e Auditoria — `quant-screener-backtester`

- **Baseline de referência:** `v4.1` (fundida na `main`)
- **Branch de trabalho:** `main`
- **Data de referência:** 2026-12-28
- **Estado:** Versão `4.2.0` — Cache local persistente (Passo 2 v4.2), motor de validação *walk-forward* out-of-sample (Passo 3 v4.2), Lotes A–C e ajustes finais de revisão (M1, B1–B3) concluídos e validados

## 1. Validação Offline e Lint (v4.2.0 — Fechamento da Revisão Final)

| Verificação | Comando | Resultado | Observações |
| :--- | :--- | :--- | :--- |
| Lint e estilo | `ruff check src tests` | Aprovado (0 erros) | PEP 8 e regras do projeto sem exceções |
| Testes offline | `pytest -v -m "not network"` | 240 aprovados, 1 deselecionado | Inclui cache persistente (concorrência/Windows e idade negativa), estatística (`rf.index` duplicado), livro fiscal em BRL (`.SA`), regressões dos Lotes A–C e suíte completa de *walk-forward* (incluindo defaults); exclui chamadas externas de mercado |

## 2. Premissas Metodológicas Consolidadas

- **`p_valor` unilateral e tratamento de caixa no bootstrap:** `bootstrap_sharpe` avalia a fração das reamostras com Sharpe `<= 0`; o tamanho efetivo do bloco é limitado a `n - 1` (retornando `NaN` com aviso quando `tamanho_bloco >= n` ou `n < 3`), índices duplicados em `rf` são deduplicados (`keep="last"`) antes do `reindex`, e reamostras 100% em caixa (`média == 0` e `std == 0`) entram como Sharpe `0.0` em vez de serem descartadas silenciosamente.
- **Recorte pareado de calendários (B3 x EUA):** séries OHLC preservam `NaN` em feriados sem preenchimento sintético (`ffill`), e a linha `CARTEIRA (peso igual)` combina patrimônios acumulados em calendário unificado ordenado (`sort=True`), preservando retornos reais em feriados cruzados.
- **Fallback de taxa livre de risco:** `avaliar_significancia()` utiliza `r.get("rf", 0.0)` e `bootstrap_sharpe()` substitui valores `None` ou não finitos de `rf` por `0.0` sem descartar observações válidas de retornos.
- **Ausência de *look-ahead bias* nos *stops*, slippage e câmbio:** níveis de `stop_loss`, `trailing_stop` e `atr_mult`, bem como a liquidez do slippage por volume e o câmbio em saídas por *stop* intrabarra (`fx_open`/`fx_prev`), utilizam exclusivamente informação causal disponível antes do evento.
- **Fiscalidade consolidada em BRL e premissa de IR na `CARTEIRA`:** quando `aliquota_ir > 0`, a apuração mensal de IR consolida o resultado líquido do mês em BRL sem tributar prejuízo acumulado e sem gerar crédito fiscal falso. Na linha `CARTEIRA (peso igual)`, cada um dos N ativos opera com alocação inicial `capital_inicial / N` (seguindo a convenção de entrada zerada em `inicio_comum`) sob **livro fiscal mensal consolidado em BRL**, com **compensação cruzada de prejuízos** entre ativos e isenção mensal global única (`isencao_mensal_ir`, em BRL) restrita exclusivamente a ativos brasileiros (`.SA`) — mesma restrição de isenção a `.SA` (em BRL) aplicada às linhas individuais em `_rodar_ativo_eventos` para manter consistência (documentado nas docstrings de `Backtester.executar()` e `_simular_carteira_consolidada()`, e alertado em `Backtester.avisos()`).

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
- **Premissa explícita de IR na `CARTEIRA` (#13 e evolução na v4.2.0):** documentação explícita nas docstrings de `Backtester.executar()` e `_simular_carteira_consolidada()` (incluindo entrada zerada em `inicio_comum`), aviso dedicado em `Backtester.avisos()` refletindo o livro fiscal consolidado em BRL com compensação cruzada de prejuízos e isenção mensal restrita a `.SA` (alinhada também às linhas individuais), validação automatizada em `tests/test_backtester.py` e registro formal neste relatório.

## 4. Casos Extremos Cobertos

- Séries curtas (`n < 2` e `n < 3`), `tamanho_bloco >= n`, séries constantes (`desvio == 0`), reamostras majoritariamente em caixa (`std == 0`, `média == 0`), `rf.index` com rótulos duplicados (`keep="last"`) e entradas `rf`/`fator` inválidas no *Moving Block Bootstrap* (`bootstrap_sharpe` / `avaliar_significancia`).
- Consistência entre motores vetorizado e bar-a-bar, calendários B3 x EUA com feriados distintos, apuração mensal de IR em BRL (livro fiscal consolidado com compensação cruzada na `CARTEIRA` e isenção mensal restrita a `.SA` tanto na `CARTEIRA` quanto nas linhas individuais), métricas de duração de *drawdown* (`MaxDD_Duracao_*`) e `Turnover_Anual`.
- Cache local persistente: hit sem nova coleta, expiração por TTL, sobrescrita via `forcar_atualizacao=True`, isolamento por `moeda_base` e horizonte de RF, normalização/preservação de `DatetimeIndex` (*tz-aware* -> UTC *naive*, nome e ordenação), recuperação limpa de `.parquet`/`.meta.json` corrompidos ou `versao_schema` incompatível e fallback seguro sem `pyarrow`.
- Validação *walk-forward* (`src/financas/walkforward.py`): modos `rolling` e `anchored`, defaults executáveis (`janela_treino=60`, `janela_teste=13`), não-sobreposição temporal estrita (`fim_treino < inicio_teste`), invariância causal sob perturbação de preços futuros em `sma`/`rsi`/`sma_rsi`, passagem única contínua OOS (estado zerado apenas na entrada do fold 1 e contexto causal desde `idx[0]` preservando posição, *gaps*, patrimônio e livro fiscal entre folds), seleção determinística com desempate canónico para os 4 critérios (`sharpe`, `retorno_total`, `calmar`, `sortino`), fallback para caixa quando `min_trades_treino` não é atingido, WFE exclusivamente sobre folds elegíveis com pisos materiais no denominador (`0.01` retorno / `0.1` Sharpe e flag `wfe_indefinido`), sobreposição controlada quando `passo < janela_teste`, encadeamento multiplicativo da curva OOS e composição de carteira multiativo com calendários B3 x EUA distintos.

## 5. Cache Local Persistente de Dados Brutos (v4.2 — Passo 2)

- **Escopo estrito:** cache aplicado exclusivamente aos dados brutos coletados em `AnalistaQuantitativo.extrair_dados()` (`precos` OHLCV, `fx` cambial e `rf` taxa livre de risco). Indicadores, screener, custos, stops e backtest nunca são cacheados.
- **Diretório padrão e isolamento:** caminho relativo `.cache/financas` (ignorado via `.gitignore`), sobrescrevível por `ConfigAnalise.cache_dir` ou pela variável de ambiente `FINANCAS_CACHE_DIR`. A fixture `autouse=True` em `tests/conftest.py` redireciona `FINANCAS_CACHE_DIR` para `tmp_path / "cache_test"` em todos os testes.
- **Chave canónica (SHA-256, 16 hex):** gerada sobre payload JSON ordenado contendo `tickers` (normalizados e ordenados), `periodo` e `intervalo` (em minúsculas), `moeda_base` (normalizada em minúsculas para isolar `"USD"`, `"BRL"` e `"auto"`), `tipo_serie` e `versao_schema=1`.
- **Escrita atómica e integridade:** cada entrada grava `<chave>.parquet` (via `pyarrow`) e `<chave>.meta.json` (`criado_em` em UTC, `parametros` e `versao_schema`) usando `tempfile.NamedTemporaryFile(dir=..., delete=False)` seguido de `os.replace()`. Antes de gravar e após ler, o índice temporal é normalizado para `DatetimeIndex` UTC *naive*, com `index.name` preservado e ordenado com `sort_index()`.
- **TTL, concorrência no Windows e recuperação de falhas:** TTL padrão de **24,0 horas** (`cache_ttl_horas`), com bypass por `usar_cache=False` ou renovação forçada por `forcar_atualizacao=True`. Entradas com idade negativa (`criado_em` no futuro) são tratadas como expiradas com aviso. Falhas transitórias de `os.replace()` no Windows aplicam retentativas curtas sem remover entradas válidas existentes, e erros transitórios de E/S (`PermissionError`/`OSError`) ou leituras durante atualização concorrente não removem arquivos íntegros. Arquivos `.parquet`/`.meta.json` genuinamente corrompidos ou com `versao_schema` incompatível geram `logger.warning(...)`, são removidos automaticamente e retornam *cache miss* (`None`) para recoleta transparente.

## 6. Validação Walk-Forward *In-Sample* vs. *Out-of-Sample* (v4.2 — Passo 3)

### 6.1 Especificação Arquitetural e Garantias Causais

- **Módulo e contrato público:** implementado em `src/financas/walkforward.py` (`ValidadorWalkForward`, `ResultadoWalkForward`, `JanelaWalkForward`, `gerar_janelas_walkforward`) com dataclass validada `ConfigWalkForward` em `src/financas/config.py`, todos exportados na API pública de `src/financas/__init__.py` preservando retrocompatibilidade total.
- **Modos de janela:** `rolling` (janela de treino fixa deslizante de `janela_treino` barras avançando `passo` barras por fold; default `janela_treino=60`, `janela_teste=13`) e `anchored` (janela expansiva ancorada em `idx[0]` até `janela_treino + k * passo`). O default de `passo` é `janela_teste` (exige-se `passo <= janela_teste` e `janela_treino - max_warmup >= 20`).
- **Zero *look-ahead bias* e passagem única contínua OOS:**
  - Em cada fold `k`, o recorte de treino (`_fatiar_analista_ativo`) contém exclusivamente barras de `[inicio_treino, fim_treino]` (`fim_treino < inicio_teste`), avaliando todos os candidatos da grade sobre a mesma subjanela IS comum (`[max_warmup : janela_treino]`) e tornando fisicamente impossível o acesso a qualquer barra de teste ou futura durante a otimização.
  - Para os sinais OOS de cada fold `[inicio_teste, fim_teste]`, os indicadores utilizam contexto estritamente causal desde `idx[0]` até `fim_teste` (`idx[:pos_fim_teste]`, preservando EWM e máquina de estados no modo `rolling`, sem barras `> fim_teste`).
  - A simulação OOS executa em **passagem única contínua** no motor de backtest sobre a série encadeada: o portfólio inicia com estado zerado **apenas na entrada do fold 1** (`inicio_corte = janelas[0].fim_treino`, sem absorver *gap* de treino para teste), preservando posição aberta, *gaps* noturnos, patrimônio, custo de aquisição e apuração mensal de IR nas fronteiras entre folds consecutivos.
- **Seleção determinística e fallback:** suporta `criterio_selecao` em `{"sharpe", "retorno_total", "calmar", "sortino"}`, com desempate determinístico por Sharpe, retorno total e ordem canónica dos parâmetros (independente da ordem de entrada da grade e segura para `None`). Folds em que nenhuma combinação atinge `min_trades_treino` ou produz métrica finita registam `elegivel=False`, emitem `logger.warning(...)` e permanecem 100% em caixa (rendendo RF se `caixa_rende_rf=True`) no OOS.
- **Curva OOS, WFE, estabilidade e significância:** concatena os sinais OOS em ordem cronológica (mantendo o fold causal mais recente com aviso caso `passo < janela_teste`), constrói `curva_patrimonio_oos = (1 + retornos_oos).cumprod()`, calcula WFE (`wfe_retorno`, `wfe_sharpe` e flag `wfe_indefinido`) **exclusivamente sobre folds elegíveis** (`elegivel=True`, ponderado por `n_barras_is`) com pisos materiais no denominador (`retorno_anualizado_is >= 0.01` para `wfe_retorno` e `sharpe_is_medio >= 0.1` para `wfe_sharpe`; abaixo do piso retorna `NaN` com `wfe_indefinido=True`), mede frequência da combinação moda e taxa de troca entre folds, e avalia significância estatística via `bootstrap_sharpe`.

### 6.2 Matriz Walk-Forward Reprodutível (Fixture Offline `tests/fixtures/sample_prices.csv`)

Execução offline determinística sobre `tests/fixtures/sample_prices.csv` (`intervalo="1wk"`, `rsi_janela=7`, estratégia `sma`, `custo=0.001`, `caixa_rende_rf=False`, `janela_treino=44`, `janela_teste=12`, `passo=12`, grade `sma_curta in [3, 5, 8]` x `sma_longa in [12, 18, 24]`, `criterio_selecao="sharpe"`, `min_trades_treino=1`, `n_amostras_bootstrap=1000`, `seed_bootstrap=42`):

#### Modo `rolling`

| Ativo | Janela | Período Treino (IS) | Período Teste (OOS) | Parâmetros IS | Sharpe IS | Sharpe OOS | Razão OOS/IS | MaxDD OOS | Turnover Anual |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| AAPL | W1 | 2023-01-02 a 2023-10-30 | 2023-11-06 a 2024-01-22 | `sma_curta=3, sma_longa=12` | 3.08 | 1.50 | 0.49 | -5.52% | 4.33 |
| AAPL | W2 | 2023-03-27 a 2024-01-22 | 2024-01-29 a 2024-04-15 | `sma_curta=3, sma_longa=12` | 1.68 | 0.85 | 0.50 | -2.21% | 17.33 |
| AAPL | W3 | 2023-06-19 a 2024-04-15 | 2024-04-22 a 2024-07-08 | `sma_curta=5, sma_longa=12` | 1.56 | -0.73 | -0.47 | -7.03% | 8.67 |
| PETR4.SA | W1 | 2023-01-02 a 2023-10-30 | 2023-11-06 a 2024-01-22 | `sma_curta=3, sma_longa=12` | 2.41 | -3.38 | -1.40 | -8.79% | 8.67 |
| PETR4.SA | W2 | 2023-03-27 a 2024-01-22 | 2024-01-29 a 2024-04-15 | `sma_curta=5, sma_longa=24` | -0.25 | 2.88 | NaN | -3.30% | 4.33 |
| PETR4.SA | W3 | 2023-06-19 a 2024-04-15 | 2024-04-22 a 2024-07-08 | `sma_curta=8, sma_longa=12` | 2.60 | -2.92 | -1.13 | -13.82% | 4.33 |

#### Modo `anchored`

| Ativo | Janela | Período Treino (IS) | Período Teste (OOS) | Parâmetros IS | Sharpe IS | Sharpe OOS | Razão OOS/IS | MaxDD OOS | Turnover Anual |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| AAPL | W1 | 2023-01-02 a 2023-10-30 | 2023-11-06 a 2024-01-22 | `sma_curta=3, sma_longa=12` | 3.08 | 1.50 | 0.49 | -5.52% | 4.33 |
| AAPL | W2 | 2023-01-02 a 2024-01-22 | 2024-01-29 a 2024-04-15 | `sma_curta=3, sma_longa=12` | 2.72 | 0.85 | 0.31 | -2.21% | 17.33 |
| AAPL | W3 | 2023-01-02 a 2024-04-15 | 2024-04-22 a 2024-07-08 | `sma_curta=5, sma_longa=12` | 2.90 | -0.73 | -0.25 | -7.03% | 8.67 |
| PETR4.SA | W1 | 2023-01-02 a 2023-10-30 | 2023-11-06 a 2024-01-22 | `sma_curta=3, sma_longa=12` | 2.41 | -3.38 | -1.40 | -8.79% | 8.67 |
| PETR4.SA | W2 | 2023-01-02 a 2024-01-22 | 2024-01-29 a 2024-04-15 | `sma_curta=5, sma_longa=24` | 0.73 | 2.88 | 3.93 | -3.30% | 4.33 |
| PETR4.SA | W3 | 2023-01-02 a 2024-04-15 | 2024-04-22 a 2024-07-08 | `sma_curta=8, sma_longa=12` | 1.37 | -2.92 | -2.13 | -13.82% | 4.33 |

#### Consolidação OOS, WFE, Estabilidade e Bootstrap (36 semanas OOS encadeadas)

| Modo | Ativo | CAGR OOS | Sharpe OOS | WFE Retorno | WFE Sharpe | Estab. Moda | Taxa Troca Params | Bootstrap IC 95% | Bootstrap p-valor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rolling` | AAPL | 5.6% | 0.56 | 0.229 | 0.265 | 66.7% | 50.0% | [-2.42, 3.18] | 0.357 |
| `rolling` | PETR4.SA | -10.1% | -0.41 | -0.240 | -0.258 | 33.3% | 100.0% | [-3.88, 2.04] | 0.651 |
| `anchored` | AAPL | 5.6% | 0.56 | 0.165 | 0.193 | 66.7% | 50.0% | [-2.42, 3.18] | 0.357 |
| `anchored` | PETR4.SA | -10.1% | -0.41 | -0.258 | -0.297 | 33.3% | 100.0% | [-3.88, 2.04] | 0.651 |
