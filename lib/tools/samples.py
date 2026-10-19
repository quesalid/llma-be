"""
    Database d'esempio degli strumenti query_sql (piano, B1): l'utente può
    caricare una copia (file SQLite, o script SQL con lo schema ed
    eventuali dati); senza, i dati li genera il teacher dallo schema
    durante l'addestramento (lib.tools.sim.sql).

    Il file sta in tools_dir()/<id strumento>/ e si controlla subito: deve
    girare su SQLite e contenere le tabelle consentite dello strumento.
"""
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

from lib.tools.sim.sql import SqlError, prepare_database

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_SAMPLE_BYTES = 50_000_000
SQLITE_SUFFIXES = (".sqlite", ".sqlite3", ".db")


class SampleError(ValueError):
    """File rifiutato (messaggio per l'utente)."""


def tools_dir() -> Path:
    return Path(os.environ.get("LLMA_TOOLS_DIR", PROJECT_ROOT / "data" / "tools"))


def sample_path(tool_id: str, filename: str | None) -> Path | None:
    return tools_dir() / tool_id / filename if filename else None


def save_sample(tool_id: str, executor: dict, filename: str, content: bytes) -> tuple[str, list[str]]:
    """Salva il file e ritorna (nome salvato, tabelle con i dati vuote, che
    genererà il teacher)."""
    if (executor or {}).get("catalogId") != "query_sql":
        raise SampleError("Il database d'esempio si carica solo per gli strumenti query_sql.")
    if len(content) > MAX_SAMPLE_BYTES:
        raise SampleError(f"File troppo grande (massimo {MAX_SAMPLE_BYTES // 1_000_000} MB).")
    is_sqlite = content[:16] == b"SQLite format 3\x00"
    if not is_sqlite:
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SampleError("Serve un file SQLite oppure uno script SQL in testo (UTF-8).") from exc
    name = "sample.sqlite" if is_sqlite else "sample.sql"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / name
        source.write_bytes(content)
        try:
            database = prepare_database(source, None, Path(tmp) / "check.sqlite")
        except SqlError as exc:
            raise SampleError(str(exc)) from exc
        tables, empty = _tables(database)
        allowed = (executor.get("config") or {}).get("allowed_tables") or []
        missing = [t for t in allowed if t.lower() not in tables]
        if missing:
            raise SampleError(f"Nel database mancano le tabelle consentite dallo strumento: {', '.join(missing)}.")
        target = tools_dir() / tool_id
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        shutil.copyfile(source, target / name)
    return name, sorted(t for t in empty if t in {a.lower() for a in allowed})


def delete_samples(tool_id: str) -> None:
    shutil.rmtree(tools_dir() / tool_id, ignore_errors=True)


def _tables(path: Path) -> tuple[set[str], set[str]]:
    connection = sqlite3.connect(path)
    try:
        names = [r[0] for r in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        empty = {n.lower() for n in names if connection.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] == 0}
        return {n.lower() for n in names}, empty
    finally:
        connection.close()
