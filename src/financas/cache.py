"""Cache local persistente em Parquet + metadados JSON com escrita atómica e TTL."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_DIR_PADRAO = Path(".cache/financas")
ENV_CACHE_DIR = "FINANCAS_CACHE_DIR"
TTL_PADRAO_HORAS = 24.0
VERSAO_SCHEMA = 1


def resolver_diretorio_cache(cache_dir: str | Path | None = None) -> Path:
    """Resolve o diretório de cache priorizando parâmetro explícito, variável de ambiente e padrão relativo."""
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir)
    env_dir = os.environ.get(ENV_CACHE_DIR, "").strip()
    if env_dir:
        return Path(env_dir)
    return CACHE_DIR_PADRAO


def normalizar_payload_chave(
    *,
    tickers: Iterable[str],
    periodo: str,
    intervalo: str,
    moeda_base: str,
    tipo_serie: str,
    versao_schema: int = VERSAO_SCHEMA,
) -> dict[str, Any]:
    """Monta payload canónico e ordenado usado na geração da chave de cache."""
    if isinstance(tickers, (str, bytes)):
        raise ValueError("`tickers` deve ser uma coleção de strings, não uma string única.")
    tickers_limpos: list[str] = []
    for t in tickers:
        if t is None or not isinstance(t, str):
            raise ValueError("Todos os elementos de `tickers` devem ser strings válidas.")
        norm = t.strip().upper()
        if norm:
            tickers_limpos.append(norm)
    tickers_norm = sorted(set(tickers_limpos))
    if not tickers_norm:
        raise ValueError("`tickers` não pode ficar vazio na geração da chave de cache.")
    return {
        "intervalo": str(intervalo).strip().lower(),
        "moeda_base": str(moeda_base).strip().lower(),
        "periodo": str(periodo).strip().lower(),
        "tickers": tickers_norm,
        "tipo_serie": str(tipo_serie).strip().lower(),
        "versao_schema": int(versao_schema),
    }


def gerar_chave_cache(
    *,
    tickers: Iterable[str],
    periodo: str,
    intervalo: str,
    moeda_base: str,
    tipo_serie: str,
    versao_schema: int = VERSAO_SCHEMA,
) -> str:
    """Gera chave SHA-256 canónica de 16 caracteres hexadecimais."""
    payload = normalizar_payload_chave(
        tickers=tickers,
        periodo=periodo,
        intervalo=intervalo,
        moeda_base=moeda_base,
        tipo_serie=tipo_serie,
        versao_schema=versao_schema,
    )
    serializado = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(serializado).hexdigest()[:16]


def normalizar_indice_temporal(df: pd.DataFrame) -> pd.DataFrame:
    """Garante DatetimeIndex naive em UTC, remove NaT/duplicatas, preserva `index.name` e ordena."""
    copia = df.copy()
    nome_indice = copia.index.name

    if not isinstance(copia.index, pd.DatetimeIndex):
        if isinstance(copia.index, pd.RangeIndex) or pd.api.types.is_numeric_dtype(copia.index):
            raise TypeError("O DataFrame do cache deve possuir um DatetimeIndex.")
        try:
            convertido = pd.to_datetime(copia.index)
            if not isinstance(convertido, pd.DatetimeIndex):
                convertido = pd.to_datetime(copia.index, utc=True)
            copia.index = pd.DatetimeIndex(convertido)
        except Exception:
            try:
                copia.index = pd.DatetimeIndex(pd.to_datetime(copia.index, utc=True))
            except Exception as exc:
                raise TypeError("Não foi possível converter o índice para DatetimeIndex.") from exc

    if copia.index.tz is not None:
        copia.index = copia.index.tz_convert("UTC").tz_localize(None)

    if copia.index.isna().any():
        copia = copia.loc[~copia.index.isna()]

    copia = copia.sort_index(kind="mergesort")
    if copia.index.has_duplicates:
        copia = copia.loc[~copia.index.duplicated(keep="last")]

    copia.index.name = nome_indice
    return copia


def _substituir_atomico(
    tmp_path: Path,
    destino: Path,
    *,
    tentativas: int = 3,
    espera_base_s: float = 0.01,
) -> None:
    """Promove arquivo temporário com `os.replace()`, com retentativas curtas para bloqueios no Windows."""
    for tentativa in range(tentativas):
        try:
            os.replace(tmp_path, destino)
            return
        except PermissionError:
            if tentativa + 1 >= tentativas:
                raise
            time.sleep(espera_base_s * (tentativa + 1))


def _escrever_parquet_atomico(df: pd.DataFrame, destino: Path) -> None:
    """Grava DataFrame em arquivo temporário na mesma pasta e promove com `os.replace()`."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destino.parent,
            prefix=f".{destino.stem}.",
            suffix=".parquet.tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
        df.to_parquet(tmp_path, index=True)
        _substituir_atomico(tmp_path, destino)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _escrever_json_atomico(payload: dict[str, Any], destino: Path) -> None:
    """Grava JSON em arquivo temporário na mesma pasta e promove com `os.replace()`."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destino.parent,
            prefix=f".{destino.stem}.",
            suffix=".json.tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            json.dump(payload, tmp, ensure_ascii=False, indent=2, sort_keys=True)
            tmp.flush()
            os.fsync(tmp.fileno())
        _substituir_atomico(tmp_path, destino)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


class CacheDados:
    """Gerenciador de cache local persistente (`<chave>.parquet` + `<chave>.meta.json`)."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        ttl_horas: float = TTL_PADRAO_HORAS,
        versao_schema: int = VERSAO_SCHEMA,
    ) -> None:
        if isinstance(ttl_horas, bool):
            raise ValueError("`ttl_horas` deve ser um número finito >= 0.")
        ttl_val = float(ttl_horas)
        if not math.isfinite(ttl_val) or ttl_val < 0.0:
            raise ValueError("`ttl_horas` deve ser finito e >= 0.")
        self._cache_dir = cache_dir
        self.ttl_horas = ttl_val
        self.versao_schema = int(versao_schema)

    @property
    def diretorio(self) -> Path:
        """Retorna o diretório efetivo de cache (respeitando `FINANCAS_CACHE_DIR` em runtime)."""
        return resolver_diretorio_cache(self._cache_dir)

    def caminhos(self, chave: str) -> tuple[Path, Path]:
        """Retorna os caminhos `(parquet_path, meta_path)` para uma chave."""
        base = self.diretorio
        return base / f"{chave}.parquet", base / f"{chave}.meta.json"

    def remover(self, chave: str) -> None:
        """Remove os arquivos `.parquet` e `.meta.json` associados à chave, se existirem."""
        parquet_path, meta_path = self.caminhos(chave)
        for caminho in (parquet_path, meta_path):
            try:
                caminho.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Falha ao remover arquivo de cache %s: %s", caminho.name, exc)

    def salvar(
        self,
        chave: str,
        df: pd.DataFrame,
        *,
        parametros: dict[str, Any] | None = None,
        metadados_extra: dict[str, Any] | None = None,
        criado_em: datetime | None = None,
    ) -> bool:
        """Persiste DataFrame em Parquet + metadados JSON de forma atómica.

        Retorna `True` em caso de sucesso ou `False` em fallback seguro (ex.: ausência de `pyarrow`
        ou `ttl_horas <= 0`).
        """
        if self.ttl_horas <= 0.0:
            return False

        df_norm = normalizar_indice_temporal(df)
        parquet_path, meta_path = self.caminhos(chave)

        if criado_em is None:
            criado_em_utc = datetime.now(timezone.utc)
        elif criado_em.tzinfo is None:
            criado_em_utc = criado_em.replace(tzinfo=timezone.utc)
        else:
            criado_em_utc = criado_em.astimezone(timezone.utc)

        meta: dict[str, Any] = {
            "criado_em": criado_em_utc.isoformat(),
            "parametros": dict(parametros or {}),
            "versao_schema": self.versao_schema,
        }
        if metadados_extra:
            meta["extras"] = dict(metadados_extra)

        tinha_entrada_anterior = parquet_path.exists() and meta_path.exists()
        parquet_gravado = False
        try:
            _escrever_parquet_atomico(df_norm, parquet_path)
            parquet_gravado = True
            _escrever_json_atomico(meta, meta_path)
        except ImportError as exc:
            logger.warning(
                "Motor Parquet indisponível (%s). Instale `pyarrow` para habilitar o cache local.",
                exc,
            )
            return False
        except OSError as exc:
            logger.warning("Falha de E/S ao gravar cache local para chave %s: %s", chave, exc)
            if not tinha_entrada_anterior and parquet_gravado and not meta_path.exists():
                try:
                    parquet_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return False
        except Exception as exc:
            logger.warning("Falha ao gravar cache local para chave %s: %s", chave, exc)
            if not tinha_entrada_anterior:
                self.remover(chave)
            return False

        return True

    def carregar_com_meta(
        self,
        chave: str,
        *,
        ttl_horas: float | None = None,
        agora: datetime | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]] | None:
        """Lê `(DataFrame, metadados)` do cache se existir, for íntegro e estiver dentro do TTL."""
        if ttl_horas is None:
            ttl_efetivo = self.ttl_horas
        else:
            if isinstance(ttl_horas, bool):
                raise ValueError("`ttl_horas` deve ser um número finito.")
            ttl_efetivo = float(ttl_horas)
            if not math.isfinite(ttl_efetivo):
                raise ValueError("`ttl_horas` deve ser finito (não NaN/Inf).")

        if ttl_efetivo <= 0.0:
            return None

        parquet_path, meta_path = self.caminhos(chave)
        existe_parquet = parquet_path.exists()
        existe_meta = meta_path.exists()

        if not existe_parquet and not existe_meta:
            return None

        if existe_parquet != existe_meta:
            logger.warning(
                "Entrada de cache incompleta ou em atualização concorrente para chave %s "
                "(parquet=%s, meta=%s). Ignorando leitura sem remover arquivos.",
                chave,
                existe_parquet,
                existe_meta,
            )
            return None

        try:
            conteudo_meta = meta_path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning(
                "Falha transitória de leitura nos metadados do cache para chave %s (%s). "
                "Ignorando leitura sem remover entrada.",
                chave,
                exc,
            )
            return None

        try:
            meta = json.loads(conteudo_meta)
            if not isinstance(meta, dict):
                raise ValueError("Metadados JSON não formam um objeto válido.")
            versao = meta.get("versao_schema")
            if isinstance(versao, bool) or versao != self.versao_schema:
                raise ValueError(
                    f"versao_schema incompatível: esperado {self.versao_schema}, encontrado {versao!r}."
                )
            if not isinstance(meta.get("parametros"), dict):
                raise ValueError("Campo `parametros` ausente ou inválido no metadado.")
            criado_em_raw = meta.get("criado_em")
            if not isinstance(criado_em_raw, str):
                raise ValueError("Campo `criado_em` ausente ou inválido no metadado.")
            criado_em = datetime.fromisoformat(criado_em_raw.replace("Z", "+00:00"))
            if criado_em.tzinfo is None:
                criado_em = criado_em.replace(tzinfo=timezone.utc)
            else:
                criado_em = criado_em.astimezone(timezone.utc)
        except Exception as exc:
            logger.warning(
                "Metadados de cache corrompidos ou incompatíveis para chave %s (%s). Removendo entrada.",
                chave,
                exc,
            )
            self.remover(chave)
            return None

        if agora is None:
            agora_utc = datetime.now(timezone.utc)
        elif agora.tzinfo is None:
            agora_utc = agora.replace(tzinfo=timezone.utc)
        else:
            agora_utc = agora.astimezone(timezone.utc)

        idade_segundos = (agora_utc - criado_em).total_seconds()
        if idade_segundos < 0.0:
            logger.warning(
                "Cache com timestamp no futuro (idade negativa=%.1fs) para chave %s; tratando como expirado.",
                idade_segundos,
                chave,
            )
            return None
        if idade_segundos > ttl_efetivo * 3600.0:
            logger.debug(
                "Cache expirado para chave %s (idade=%.1fs, ttl=%.2fh).",
                chave,
                idade_segundos,
                ttl_efetivo,
            )
            return None

        try:
            df = pd.read_parquet(parquet_path)
            df = normalizar_indice_temporal(df)
        except ImportError as exc:
            logger.warning(
                "Motor Parquet indisponível (%s). Instale `pyarrow` para ler o cache local.",
                exc,
            )
            return None
        except OSError as exc:
            logger.warning(
                "Falha transitória de leitura no arquivo Parquet do cache para chave %s (%s). "
                "Ignorando leitura sem remover entrada.",
                chave,
                exc,
            )
            return None
        except Exception as exc:
            logger.warning(
                "Arquivo Parquet corrompido ou ilegível para chave %s (%s). Removendo entrada.",
                chave,
                exc,
            )
            self.remover(chave)
            return None

        return df, meta

    def carregar(
        self,
        chave: str,
        *,
        ttl_horas: float | None = None,
        agora: datetime | None = None,
    ) -> pd.DataFrame | None:
        """Lê o DataFrame do cache se existir, for íntegro e estiver dentro do TTL."""
        resultado = self.carregar_com_meta(chave, ttl_horas=ttl_horas, agora=agora)
        if resultado is None:
            return None
        return resultado[0]
