"""Tabelas de configuração de mercados, sufixos, pares cambiais e fontes de taxa livre de risco."""

from __future__ import annotations

import pandas as pd

# mercado -> (moeda padrão, benchmark do mercado, nome)
MERCADOS: dict[str, tuple[str, str, str]] = {
    "US": ("USD", "^GSPC", "Estados Unidos"),
    "BR": ("BRL", "^BVSP", "Brasil"),
    "GB": ("GBP", "^FTSE", "Reino Unido"),
    "DE": ("EUR", "^GDAXI", "Alemanha"),
    "FR": ("EUR", "^FCHI", "França"),
    "NL": ("EUR", "^AEX", "Holanda"),
    "IT": ("EUR", "FTSEMIB.MI", "Itália"),
    "ES": ("EUR", "^IBEX", "Espanha"),
    "EU": ("EUR", "^STOXX50E", "Zona do euro (outros países)"),
    "CH": ("CHF", "^SSMI", "Suíça"),
    "JP": ("JPY", "^N225", "Japão"),
    "HK": ("HKD", "^HSI", "Hong Kong"),
    "CN": ("CNY", "000001.SS", "China continental"),
    "IN": ("INR", "^NSEI", "Índia"),
    "CA": ("CAD", "^GSPTSE", "Canadá"),
    "AU": ("AUD", "^AXJO", "Austrália"),
    "KR": ("KRW", "^KS11", "Coreia do Sul"),
    "TW": ("TWD", "^TWII", "Taiwan"),
    "SG": ("SGD", "^STI", "Singapura"),
    "MX": ("MXN", "^MXX", "México"),
    "SE": ("SEK", "^OMX", "Suécia"),
    "DK": ("DKK", "^OMXC25", "Dinamarca"),
    "NO": ("NOK", "OSEBX.OL", "Noruega"),
    "SA": ("SAR", "KSA", "Arábia Saudita"),
}

# sufixo do ticker no Yahoo -> mercado (sem sufixo = EUA)
SUFIXOS: dict[str, str] = {
    ".SA": "BR",
    ".L": "GB",
    ".DE": "DE",
    ".F": "DE",
    ".PA": "FR",
    ".AS": "NL",
    ".MI": "IT",
    ".MC": "ES",
    ".BR": "EU",
    ".LS": "EU",
    ".HE": "EU",
    ".VI": "EU",
    ".IR": "EU",
    ".AT": "EU",
    ".SW": "CH",
    ".T": "JP",
    ".HK": "HK",
    ".SS": "CN",
    ".SZ": "CN",
    ".NS": "IN",
    ".BO": "IN",
    ".TO": "CA",
    ".V": "CA",
    ".CN": "CA",
    ".AX": "AU",
    ".KS": "KR",
    ".KQ": "KR",
    ".TW": "TW",
    ".TWO": "TW",
    ".SI": "SG",
    ".MX": "MX",
    ".ST": "SE",
    ".CO": "DK",
    ".OL": "NO",
    ".SR": "SA",
}

INDICES_EUA: set[str] = {"^IXIC", "^DJI", "^RUT", "^NDX", "^VIX"}
MOEDA_BENCHMARK: dict[str, str] = {"KSA": "USD"}

# moeda -> (símbolo do Yahoo, True se o par é cotado como "moeda por 1 USD" e precisa ser invertido)
PARES_USD: dict[str, tuple[str, bool]] = {
    "EUR": ("EURUSD=X", False),
    "GBP": ("GBPUSD=X", False),
    "AUD": ("AUDUSD=X", False),
    "NZD": ("NZDUSD=X", False),
    "BRL": ("USDBRL=X", True),
    "JPY": ("USDJPY=X", True),
    "CHF": ("USDCHF=X", True),
    "CAD": ("USDCAD=X", True),
    "CNY": ("USDCNY=X", True),
    "HKD": ("USDHKD=X", True),
    "INR": ("USDINR=X", True),
    "KRW": ("USDKRW=X", True),
    "SGD": ("USDSGD=X", True),
    "TWD": ("USDTWD=X", True),
    "MXN": ("USDMXN=X", True),
    "SEK": ("USDSEK=X", True),
    "NOK": ("USDNOK=X", True),
    "DKK": ("USDDKK=X", True),
    "SAR": ("USDSAR=X", True),
    "ZAR": ("USDZAR=X", True),
    "ILS": ("USDILS=X", True),
}

MOEDAS_SUPORTADAS: frozenset[str] = frozenset(PARES_USD) | {"USD"}

# Taxa livre de risco por moeda. Séries do FRED: a 1ª tem prioridade e as seguintes preenchem lacunas.
RF_FONTES: dict[str, dict] = {
    "BRL": {"tipo": "bcb", "nome": "CDI (Banco Central, SGS 12)"},
    "USD": {"tipo": "yahoo", "nome": "T-Bill 13 semanas (^IRX)"},
    "EUR": {
        "tipo": "fred",
        "series": ["ECBESTRVOLWGTTRMDMNRT", "IR3TIB01EZM156N"],
        "nome": "€STR / juros 3m (FRED)",
        "fallback": 2.50,
    },
    "GBP": {
        "tipo": "fred",
        "series": ["IUDSOIA", "IR3TIB01GBM156N"],
        "nome": "SONIA / juros 3m (FRED)",
        "fallback": 4.25,
    },
    "JPY": {
        "tipo": "fred",
        "series": ["IRSTCI01JPM156N", "IR3TIB01JPM156N"],
        "nome": "juros curtos JPY (FRED)",
        "fallback": 0.50,
    },
    "CHF": {
        "tipo": "fred",
        "series": ["IR3TIB01CHM156N"],
        "nome": "juros 3m CHF (FRED)",
        "fallback": 0.75,
    },
    "CAD": {
        "tipo": "fred",
        "series": ["IR3TIB01CAM156N"],
        "nome": "juros 3m CAD (FRED)",
        "fallback": 3.00,
    },
    "AUD": {
        "tipo": "fred",
        "series": ["IR3TIB01AUM156N"],
        "nome": "juros 3m AUD (FRED)",
        "fallback": 4.10,
    },
    "KRW": {
        "tipo": "fred",
        "series": ["IR3TIB01KRM156N"],
        "nome": "juros 3m KRW (FRED)",
        "fallback": 3.00,
    },
    "MXN": {
        "tipo": "fred",
        "series": ["IR3TIB01MXM156N"],
        "nome": "juros 3m MXN (FRED)",
        "fallback": 9.50,
    },
    "SEK": {
        "tipo": "fred",
        "series": ["IR3TIB01SEM156N"],
        "nome": "juros 3m SEK (FRED)",
        "fallback": 2.50,
    },
    "DKK": {
        "tipo": "fred",
        "series": ["IR3TIB01DKM156N"],
        "nome": "juros 3m DKK (FRED)",
        "fallback": 2.35,
    },
    "NOK": {
        "tipo": "fred",
        "series": ["IR3TIB01NOM156N"],
        "nome": "juros 3m NOK (FRED)",
        "fallback": 4.50,
    },
    "HKD": {"tipo": "proxy", "moeda": "USD", "nome": "HKD atrelado ao USD"},
    "SAR": {"tipo": "proxy", "moeda": "USD", "nome": "SAR atrelado ao USD"},
}

FATORES: dict[str, int] = {"1d": 252, "1wk": 52, "1mo": 12}
SMAS: dict[str, tuple[int, int]] = {"1d": (50, 200), "1wk": (10, 40), "1mo": (3, 10)}
JANELAS_CORR: dict[str, int] = {"1d": 60, "1wk": 12, "1mo": 12}

SUBUNIDADES: dict[str, tuple[str, float]] = {
    "GBp": ("GBP", 0.01),
    "GBX": ("GBP", 0.01),
    "GBx": ("GBP", 0.01),
    "ILA": ("ILS", 0.01),
    "ZAc": ("ZAR", 0.01),
    "ZAC": ("ZAR", 0.01),
}


def listar_mercados() -> pd.DataFrame:
    """Retorna tabela com mercados suportados: sufixos, moeda, benchmark e taxa livre de risco."""
    linhas = []
    for mk, (moeda, bench, nome) in MERCADOS.items():
        sufixos = ", ".join(s for s, m in SUFIXOS.items() if m == mk) or "(sem sufixo)"
        fonte = RF_FONTES.get(moeda, {}).get("nome", "manual (taxas_livres_manuais)")
        linhas.append(
            {
                "Mercado": nome,
                "Sufixos": sufixos,
                "Moeda": moeda,
                "Benchmark": bench,
                "Taxa livre de risco": fonte,
            }
        )
    return pd.DataFrame(linhas)


def mercado_por_simbolo(ticker: str) -> str | None:
    """Identifica o código de mercado ('US', 'BR', 'DE'...) pelo símbolo; None se desconhecido."""
    t = ticker.strip().upper()
    for mk, (_, bench, _) in MERCADOS.items():
        if t == bench.upper() and bench not in MOEDA_BENCHMARK:
            return mk
    if t in INDICES_EUA:
        return "US"
    if t.startswith("^"):
        return None
    for suf in sorted(SUFIXOS, key=len, reverse=True):
        if t.endswith(suf):
            return SUFIXOS[suf]
    return "US" if "." not in t else None


def mercado_da_moeda(moeda: str) -> str:
    """Mercado de referência de uma moeda (usado quando o sufixo é desconhecido)."""
    m_up = moeda.strip().upper()
    if m_up == "EUR":
        return "EU"
    for mk, (m, _, _) in MERCADOS.items():
        if m == m_up:
            return mk
    return "US"


def normalizar_moeda(codigo: str) -> tuple[str, float]:
    """Devolve (moeda principal, escala). Subunidades como pence: 'GBp' -> ('GBP', 0.01)."""
    cod = str(codigo).strip()
    return SUBUNIDADES.get(cod, (cod.upper(), 1.0))
