# Relatório de Testes e Auditoria — `quant-screener-backtester`

- **Baseline de referência:** `v4.1` (fundida na `main`)
- **Branch de trabalho:** `feat/v4.2-walkforward-cache`
- **Data de referência:** 2026-12-28
- **Estado:** Versão `4.2.0` — Cache local persistente (Passo 2 v4.2), motor de validação *walk-forward* out-of-sample (Passo 3 v4.2) e Lotes A, B e C de revisão técnica concluídos e validados

## 1. Validação Offline e Lint (v4.2.0 — Fechamento da Revisão Técnica)

| Verificação | Comando | Resultado | Observações |
| :--- | :--- | :--- | :--- |
| Lint e estilo | `ruff check src tests` | Aprovado (0 erros) | PEP 8 e regras do projeto sem exceções |
| Testes offline | `pytest -v -m "not network"` | 237 aprovados, 1 deselecionado | Inclui cache persistente (concorrência/Windows e idade negativa), estatística, regressões dos Lotes A–C e suíte completa de *walk-forward*; exclui chamadas externas de mercado |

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
- Validação *walk-forward* (`src/financas/walkforward.py`): modos `rolling` e `anchored`, não-sobreposição temporal estrita (`fim_treino < inicio_teste`), invariância causal sob perturbação de preços futuros em `sma`/`rsi`/`sma_rsi`, entrada OOS com estado zerado (sem absorver gap de treino para teste nos motores vetorizado e bar-a-bar), seleção determinística com desempate canónico para os 4 critérios (`sharpe`, `retorno_total`, `calmar`, `sortino`), fallback para caixa quando `min_trades_treino` não é atingido, proteção contra divisão por zero/inversão de sinal no WFE (`IS <= 0 -> NaN`), sobreposição controlada quando `passo < janela_teste`, encadeamento multiplicativo da curva OOS e composição de carteira multiativo com calendários B3 x EUA distintos.

## 5. Cache Local Persistente de Dados Brutos (v4.2 — Passo 2)

- **Escopo estrito:** cache aplicado exclusivamente aos dados brutos coletados em `AnalistaQuantitativo.extrair_dados()` (`precos` OHLCV, `fx` cambial e `rf` taxa livre de risco). Indicadores, screener, custos, stops e backtest nunca são cacheados.
- **Diretório padrão e isolamento:** caminho relativo `.cache/financas` (ignorado via `.gitignore`), sobrescrevível por `ConfigAnalise.cache_dir` ou pela variável de ambiente `FINANCAS_CACHE_DIR`. A fixture `autouse=True` em `tests/conftest.py` redireciona `FINANCAS_CACHE_DIR` para `tmp_path / "cache_test"` em todos os testes.
- **Chave canónica (SHA-256, 16 hex):** gerada sobre payload JSON ordenado contendo `tickers` (normalizados e ordenados), `periodo` e `intervalo` (em minúsculas), `moeda_base` (normalizada em minúsculas para isolar `"USD"`, `"BRL"` e `"auto"`), `tipo_serie` e `versao_schema=1`.
- **Escrita atómica e integridade:** cada entrada grava `<chave>.parquet` (via `pyarrow`) e `<chave>.meta.json` (`criado_em` em UTC, `parametros` e `versao_schema`) usando `tempfile.NamedTemporaryFile(dir=..., delete=False)` seguido de `os.replace()`. Antes de gravar e após ler, o índice temporal é normalizado para `DatetimeIndex` UTC *naive*, com `index.name` preservado e ordenado com `sort_index()`.
- **TTL, concorrência no Windows e recuperação de falhas:** TTL padrão de **24,0 horas** (`cache_ttl_horas`), com bypass por `usar_cache=False` ou renovação forçada por `forcar_atualizacao=True`. Entradas com idade negativa (`criado_em` no futuro) são tratadas como expiradas com aviso. Falhas transitórias de `os.replace()` no Windows aplicam retentativas curtas sem remover entradas válidas existentes, e erros transitórios de E/S (`PermissionError`/`OSError`) ou leituras durante atualização concorrente não removem arquivos íntegros. Arquivos `.parquet`/`.meta.json` genuinamente corrompidos ou com `versao_schema` incompatível geram `logger.warning(...)`, são removidos automaticamente e retornam *cache miss* (`None`) para recoleta transparente.

## 6. Validação Walk-Forward *In-Sample* vs. *Out-of-Sample* (v4.2 — Passo 3)

### 6.1 Especificação Arquitetural e Garantias Causais

- **Módulo e contrato público:** implementado em `src/financas/walkforward.py` (`ValidadorWalkForward`, `ResultadoWalkForward`, `JanelaWalkForward`, `gerar_janelas_walkforward`) com dataclass validada `ConfigWalkForward` em `src/financas/config.py`, todos exportados na API pública de `src/financas/__init__.py` preservando retrocompatibilidade total.
- **Modos de janela:** `rolling` (janela de treino fixa deslizante de `janela_treino` barras avançando `passo` barras por fold) e `anchored` (janela expansiva ancorada em `idx[0]` até `janela_treino + k * passo`). O default de `passo` é `janela_teste`.
- **Zero *look-ahead bias*:**
  - Em cada fold `k`, o recorte de treino (`_fatiar_analista_ativo`) contém exclusivamente barras de `[inicio_treino, fim_treino]` (`fim_treino < inicio_teste`), tornando fisicamente impossível o acesso a qualquer barra de teste ou futura durante a otimização da grade.
  - Na avaliação OOS `[inicio_teste, fim_teste]`, os indicadores utilizam apenas o histórico causal de `[inicio_treino, fim_teste]` (sem barras `> fim_teste`) e o portfólio inicia em `inicio_teste` com estado zerado (`inicio_corte = fim_treino`), sem absorver *gaps* de treino para teste.
- **Seleção determinística e fallback:** suporta `criterio_selecao` em `{"sharpe", "retorno_total", "calmar", "sortino"}`, com desempate determinístico por Sharpe, retorno total e ordem canónica dos parâmetros (independente da ordem de entrada da grade). Folds em que nenhuma combinação atinge `min_trades_treino` ou produz métrica finita registam `elegivel=False`, emitem `logger.warning(...)` e permanecem 100% em caixa (rendendo RF se `caixa_rende_rf=True`) no OOS.
- **Curva OOS, WFE, estabilidade e significância:** concatena os retornos OOS em ordem cronológica (mantendo o fold causal mais recente com aviso caso `passo < janela_teste`), constrói `curva_patrimonio_oos = (1 + retornos_oos).cumprod()`, calcula WFE anualizado de retorno e Sharpe (`OOS / IS` ponderado por barras de treino quando `IS > 1e-12`, caso contrário `NaN`), mede frequência da combinação moda e taxa de troca entre folds, e avalia significância estatística via `bootstrap_sharpe`.

### 6.2 Matriz Walk-Forward Reprodutível (Fixture Offline `tests/fixtures/sample_prices.csv`)

Execução offline determinística sobre `tests/fixtures/sample_prices.csv` (`intervalo="1wk"`, `rsi_janela=7`, estratégia `sma`, `custo=0.001`, `caixa_rende_rf=False`, `janela_treino=36`, `janela_teste=14`, `passo=14`, grade `sma_curta in [3, 5, 8]` x `sma_longa in [12, 18, 24]`, `criterio_selecao="sharpe"`, `min_trades_treino=1`, `n_amostras_bootstrap=1000`, `seed_bootstrap=42`):

#### Modo `rolling`

| Ativo | Janela | Período Treino (IS) | Período Teste (OOS) | Parâmetros IS | Sharpe IS | Sharpe OOS | Razão OOS/IS | MaxDD OOS | Turnover Anual |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| AAPL | W1 | 2023-01-02 a 2023-09-04 | 2023-09-11 a 2023-12-11 | `sma_curta=3, sma_longa=24` | 4.05 | 3.58 | 0.88 | -3.54% | 3.71 |
| AAPL | W2 | 2023-04-10 a 2023-12-11 | 2023-12-18 a 2024-03-18 | `sma_curta=3, sma_longa=24` | 6.36 | -0.05 | -0.01 | -5.79% | 3.71 |
| AAPL | W3 | 2023-07-17 a 2024-03-18 | 2024-03-25 a 2024-06-24 | `sma_curta=5, sma_longa=12` | 2.81 | -0.30 | -0.11 | -7.03% | 7.43 |
| PETR4.SA | W1 | 2023-01-02 a 2023-09-04 | 2023-09-11 a 2023-12-11 | `sma_curta=3, sma_longa=18` | 2.61 | -0.85 | -0.32 | -14.60% | 7.43 |
| PETR4.SA | W2 | 2023-04-10 a 2023-12-11 | 2023-12-18 a 2024-03-18 | `sma_curta=3, sma_longa=12` | 0.06 | -0.90 | -14.40 | -3.30% | 3.71 |
| PETR4.SA | W3 | 2023-07-17 a 2024-03-18 | 2024-03-25 a 2024-06-24 | `sma_curta=8, sma_longa=24` | 2.08 | 0.45 | 0.22 | -13.37% | 3.71 |

#### Modo `anchored`

| Ativo | Janela | Período Treino (IS) | Período Teste (OOS) | Parâmetros IS | Sharpe IS | Sharpe OOS | Razão OOS/IS | MaxDD OOS | Turnover Anual |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| AAPL | W1 | 2023-01-02 a 2023-09-04 | 2023-09-11 a 2023-12-11 | `sma_curta=3, sma_longa=24` | 4.05 | 3.58 | 0.88 | -3.54% | 3.71 |
| AAPL | W2 | 2023-01-02 a 2023-12-11 | 2023-12-18 a 2024-03-18 | `sma_curta=3, sma_longa=24` | 3.91 | -0.05 | -0.01 | -5.79% | 3.71 |
| AAPL | W3 | 2023-01-02 a 2024-03-18 | 2024-03-25 a 2024-06-24 | `sma_curta=5, sma_longa=12` | 2.50 | -0.30 | -0.12 | -7.03% | 7.43 |
| PETR4.SA | W1 | 2023-01-02 a 2023-09-04 | 2023-09-11 a 2023-12-11 | `sma_curta=3, sma_longa=18` | 2.61 | -0.85 | -0.32 | -14.60% | 7.43 |
| PETR4.SA | W2 | 2023-01-02 a 2023-12-11 | 2023-12-18 a 2024-03-18 | `sma_curta=3, sma_longa=18` | 1.40 | -0.70 | -0.50 | -3.30% | 3.71 |
| PETR4.SA | W3 | 2023-01-02 a 2024-03-18 | 2024-03-25 a 2024-06-24 | `sma_curta=3, sma_longa=18` | 1.06 | 0.45 | 0.42 | -13.37% | 3.71 |

#### Consolidação OOS, WFE, Estabilidade e Bootstrap (42 semanas OOS encadeadas)

| Modo | Ativo | CAGR OOS | Sharpe OOS | WFE Retorno | WFE Sharpe | Estab. Moda | Taxa Troca Params | Bootstrap IC 95% | Bootstrap p-valor |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rolling` | AAPL | 10.7% | 0.86 | 0.173 | 0.195 | 66.7% | 50.0% | [-1.12, 3.39] | 0.176 |
| `rolling` | PETR4.SA | -6.0% | -0.17 | -0.200 | -0.109 | 33.3% | 100.0% | [-2.92, 2.35] | 0.514 |
| `anchored` | AAPL | 10.7% | 0.86 | 0.200 | 0.257 | 66.7% | 50.0% | [-1.12, 3.39] | 0.176 |
| `anchored` | PETR4.SA | -5.2% | -0.14 | -0.118 | -0.088 | 100.0% | 0.0% | [-2.91, 2.42] | 0.499 |
