# Limitações Metodológicas e Operacionais

Este projeto tem finalidade **estritamente educacional e analítica**. Os resultados simulados não constituem recomendação de investimento nem garantia de rentabilidade futura.

1. **Viés de sobrevivência (*Survivorship Bias*):** O screener avalia apenas tickers escolhidos manualmente que existem hoje; empresas falidas, deslistadas ou incorporadas não entram na amostra histórica.
2. **Dados do Yahoo Finance (`yfinance`):** Fonte não oficial, sujeita a falhas pontuais, bloqueios temporários de IP e ajustes retroativos de proventos/desdobramentos. Use `diagnosticar_fontes()` para verificar a saúde das fontes.
3. **Conversão cambial aproximada:** Utiliza séries de abertura e fechamento de pares contra o USD no Yahoo Finance (`PARES_USD`), o que aproxima — mas não replica com exatidão — o câmbio comercial, o *spread* bancário ou o IOF praticados na corretora.
4. **Custos simplificados:** O `Backtester` aplica uma taxa fixa por troca de posição (`custo`, padrão 0,1%). Não modela Imposto de Renda sobre ganho de capital, retenção de impostos sobre dividendos internacionais, corretagem escalonada, *spread* de oferta/demanda ou *slippage* em aberturas ilíquidas.
5. **Risco de sobreajuste (*Overfitting*):** Parâmetros padrão de médias móveis e RSI foram definidos sobre comportamento histórico típico. Otimizá-los exaustivamente até melhorar o gráfico passado tende a degradar o desempenho fora da amostra.
6. **Escopo do backtest:** Opera apenas comprado (*long-only*), em lógica binária (`100%` investido ou `100%` em caixa) por ativo, com carteira de peso igual (`1/N`) alocada no início da janela comum sem rebalanceamento periódico nem aportes mensais.
7. **Taxas livres de risco:** Moedas sem fonte automática configurada (`CNY`, `INR`, `TWD`, `SGD`, `NZD`, `ZAR`, `ILS`) assumem taxa `0%` caso o usuário não informe `taxas_livres_manuais`. Se o servidor do FRED estiver inacessível, o disjuntor ativa uma taxa de *fallback* constante para moedas europeias/asiáticas.
