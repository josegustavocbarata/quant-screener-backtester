"""Testes unitários de mercados, normalização de moeda, câmbio e taxas livres de risco."""

import numpy as np
import pandas as pd
import pytest

from financas.cambio import converter_moeda, fator_cambio
from financas.mercados import mercado_por_simbolo, normalizar_moeda
from financas.taxas import acumular_taxa, converter_taxa


@pytest.mark.parametrize(
    "ticker,esperado",
    [
        ("PETR4.SA", "BR"),
        ("AAPL", "US"),
        ("SAP.DE", "DE"),
        ("^GDAXI", "DE"),
        ("^BVSP", "BR"),
        ("^GSPC", "US"),
        ("SHEL.L", "GB"),
        ("7203.T", "JP"),
    ],
)
def test_mercado_por_simbolo(ticker, esperado):
    assert mercado_por_simbolo(ticker) == esperado


@pytest.mark.parametrize(
    "codigo,esperado",
    [
        ("GBp", ("GBP", 0.01)),
        ("GBX", ("GBP", 0.01)),
        ("ILA", ("ILS", 0.01)),
        ("usd", ("USD", 1.0)),
        ("BRL", ("BRL", 1.0)),
    ],
)
def test_normalizar_moeda(codigo, esperado):
    assert normalizar_moeda(codigo) == esperado


def test_converter_taxa_composta_mensal():
    taxa_mensal = converter_taxa(0.12, 12)
    anual_reconstruida = (1.0 + taxa_mensal) ** 12 - 1.0
    assert np.isclose(anual_reconstruida, 0.12, atol=1e-12)


def test_acumular_taxa_alinhamento():
    dias = pd.bdate_range("2025-01-01", "2025-01-31")
    diaria = pd.Series(0.0005, index=dias)
    semanas = pd.DatetimeIndex(["2025-01-13", "2025-01-20", "2025-01-27"])
    acum = acumular_taxa(diaria, semanas)
    assert len(acum) == 3
    # Entre 2025-01-13 e 2025-01-20 há 5 dias úteis
    assert np.isclose(acum.iloc[1], (1.0 + 0.0005) ** 5 - 1.0, atol=1e-12)


def test_conversao_cambial_preserva_nan_feriado():
    idx = pd.date_range("2025-01-06", periods=4, freq="W-MON")
    df = pd.DataFrame({"AAPL": [100.0, np.nan, 110.0, 120.0]}, index=idx)
    usd_por = {"BRL": pd.Series([0.20, 0.20, 0.20, 0.20], index=idx)}  # 1 BRL = 0.20 USD -> 1 USD = 5 BRL
    fator = fator_cambio("USD", "BRL", usd_por, idx)
    assert np.allclose(fator.values, 5.0)

    conv = converter_moeda(df, {"AAPL": "USD"}, usd_por, "BRL")
    assert np.isnan(conv["AAPL"].iloc[1])
    assert np.isclose(conv["AAPL"].iloc[0], 500.0)
