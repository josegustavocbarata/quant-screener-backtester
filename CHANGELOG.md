# Changelog

## [4.0.0] - 2026-12-01
- Refatoração completa do notebook monolítico para pacote Python modular (`src/financas/`).
- Desacoplamento entre cálculo (`analista.py`, `backtester.py`), dados/macro (`dados.py`, `cambio.py`, `taxas.py`, `mercados.py`) e visualização Plotly (`graficos.py`).
- Configuração validada por `@dataclass` (`ConfigAnalise`, `ConfigBacktest`) e suporte opcional a YAML; remoção de `input()`.
- Substituição de `print()` por `logging` e remoção do `warnings.filterwarnings("ignore")` global.
- Suíte de testes `pytest` offline com dados sintéticos e fixture CSV (incluindo teste de ausência de *look-ahead* e execução com gap na abertura).
- Adição de `pyproject.toml`, `LICENSE` (MIT), `docs/LIMITATIONS.md`, `.pre-commit-config.yaml` (`nbstripout` + `ruff`) e CI no GitHub Actions.

## [3.4.0] - 2026-11-30
- Disjuntor (*circuit breaker*) e timeout curto para séries do FRED com *fallback* automático por moeda.
- Correção da exibição de gráficos técnicos para todos os ativos do screener.

## [3.3.0] - 2026-11-28
- Estratégia combinada `sma_rsi` e gráfico unificado (`SMA` vs `RSI` vs `SMA+RSI` vs `Buy & Hold`).
- Execução composta na abertura com tratamento de gap e warm-up unificado.
