# Instruções e Regras de Auditoria — quant-screener-backtester

## Padrões de Engenharia
- Python 3.11+ com type hints explícitos, PEP 8 (`ruff check src tests`) e operações vetorizadas em `pandas`/`numpy`.
- Mantenha retrocompatibilidade em `ConfigAnalise`, `ConfigBacktest` e na API pública de `src/financas/__init__.py`.
- Nunca grave caminhos absolutos do sistema operacional em código, metadados ou documentação.
- Garanta isolamento completo de `.cache/` nos testes usando `tmp_path` / `FINANCAS_CACHE_DIR`.

## Regras de Auditoria
- Nunca altere arquivos durante uma rodada marcada como "auditoria somente-leitura".
- Todo achado deve citar `arquivo:linha`, impacto financeiro ou técnico, cenário mínimo de reprodução e severidade (Alta, Média, Baixa).
- Verifique obrigatoriamente:
  1. Ausência de look-ahead bias em sinais (`SMA`, `RSI`), stops intrabarra (`stop_loss`, `trailing_stop`, `atr_mult`) e cálculos de volatilidade/ATR.
  2. Alinhamento pareado de calendários entre B3 e EUA (`reindex` / `sort=True`) sem distorção por feriados ou `NaN`.
  3. Apuração de IR sem tributar prejuízo acumulado e proteção contra divisão por zero (`Volume == 0` no slippage ou `std == 0` no bootstrap).
  4. Isolamento da chave de cache (tickers normalizados/ordenados, `periodo`, `intervalo`, `moeda_base`), escrita atômica (`os.replace`) e preservação de `DatetimeIndex`.
