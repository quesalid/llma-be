"""
    Database di prova per lo strumento query_sql (piano, B1).

    - Fonte: la copia d'esempio dell'utente (file SQLite, o script SQL con
      CREATE TABLE ed eventuali INSERT); se le tabelle restano vuote, il
      teacher genera righe plausibili e coerenti con lo schema e le chiavi
      (fill_with_teacher). Il risultato si salva come file SQLite nella
      cartella del run, per riusarlo (e non ripagare il teacher).
    - Esecuzione (SqlDatabase.query): una sola istruzione SELECT (o WITH),
      in sola lettura; un authorizer di SQLite rifiuta letture fuori dalle
      tabelle consentite e qualunque scrittura; al massimo max_rows righe.
      Le query sono quelle del dialetto configurato, eseguite su SQLite: la
      sintassi comune (SELECT, JOIN, WHERE, GROUP BY, funzioni aggregate) è
      la stessa.
"""
import json
import re
from datetime import date
import shutil
import sqlite3
from pathlib import Path

ROWS_PER_TABLE = 15
MAX_SCRIPT_BYTES = 20_000_000


class SqlError(ValueError):
    """Query rifiutata o fallita (messaggio restituito al modello)."""


class SqlDatabase:
    def __init__(self, path: Path, allowed_tables: list[str], max_rows: int = 100):
        self.path = Path(path)
        self.allowed = {t.lower() for t in allowed_tables}
        self.max_rows = max_rows

    def query(self, statement: str) -> dict:
        text = str(statement).strip().rstrip(";").strip()
        if not re.match(r"^(select|with)\b", text, re.IGNORECASE):
            raise SqlError("Sono ammesse solo query SELECT.")
        if ";" in text and sqlite3.complete_statement(text.split(";", 1)[0] + ";"):
            raise SqlError("Una sola istruzione per volta.")
        connection = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)
        try:
            connection.set_authorizer(self._authorize)
            cursor = connection.execute(text)
            columns = [d[0] for d in cursor.description or []]
            rows = cursor.fetchmany(self.max_rows + 1)
        except sqlite3.DatabaseError as exc:
            raise SqlError(f"Errore SQL: {exc}") from exc
        finally:
            connection.close()
        truncated = len(rows) > self.max_rows
        return {"colonne": columns, "righe": [list(r) for r in rows[: self.max_rows]],
                **({"troncato": True} if truncated else {})}

    def _authorize(self, action, arg1, arg2, database, trigger):
        if action == sqlite3.SQLITE_READ:
            return sqlite3.SQLITE_OK if (arg1 or "").lower() in self.allowed else sqlite3.SQLITE_DENY
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY


def prepare_database(sample: Path | None, schema_sql: str | None, output: Path) -> Path:
    """Il file SQLite di prova in output: copia del file d'esempio, oppure
    lo script SQL (schema ed eventuali dati) eseguito su un database nuovo."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    if sample is not None and _is_sqlite(sample):
        shutil.copyfile(sample, output)
        return output
    script = schema_sql if schema_sql is not None else Path(sample).read_text(encoding="utf-8") if sample else ""
    if not script.strip():
        raise SqlError("Serve un database d'esempio (SQLite) o lo schema SQL delle tabelle.")
    if len(script.encode()) > MAX_SCRIPT_BYTES:
        raise SqlError("Lo script SQL è troppo grande.")
    connection = sqlite3.connect(output)
    try:
        connection.executescript(_sqlite_compatible(script))
        connection.commit()
    except sqlite3.DatabaseError as exc:
        raise SqlError(f"Lo script SQL non si esegue su SQLite: {exc}") from exc
    finally:
        connection.close()
    return output


def empty_tables(path: Path) -> list[str]:
    connection = sqlite3.connect(path)
    try:
        tables = [r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        return [t for t in tables if connection.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] == 0]
    finally:
        connection.close()


def schema_of(path: Path) -> str:
    connection = sqlite3.connect(path)
    try:
        return "\n".join(r[0] + ";" for r in connection.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name") if r[0])
    finally:
        connection.close()


def fill_with_teacher(path: Path, teacher, context: str = "", rows_per_table: int = ROWS_PER_TABLE) -> int:
    """Genera con il teacher le righe delle tabelle vuote, nell'ordine dello
    schema (le tabelle referenziate prima). Ritorna le righe inserite."""
    from lib.runners.judge import parse_verdict

    tables = empty_tables(path)
    if not tables:
        return 0
    prompt = (
        (f"{context}\n\n" if context else "")
        + f"Schema di un database:\n{schema_of(path)}\n\n"
        f"Genera dati di prova realistici e coerenti per le tabelle vuote: {', '.join(tables)}. Circa "
        f"{rows_per_table} righe per tabella, nomi e valori plausibili per il contesto, chiavi esterne che puntano "
        f"a righe esistenti, date in formato YYYY-MM-DD intorno a oggi ({date.today().isoformat()}). Rispondi con un JSON: "
        '{"tabelle": {"nome_tabella": [{"colonna": valore, ...}]}}, con le tabelle referenziate prima.'
    )
    reply = teacher.chat([{"role": "user", "content": prompt}], max_tokens=8000, json_mode=True,
                         system="Generi dati di prova per database. Rispondi solo con un oggetto JSON.")
    data = (parse_verdict(reply) or {}).get("tabelle") or {}
    inserted = 0
    connection = sqlite3.connect(path)
    try:
        columns_of = {t: [r[1] for r in connection.execute(f'PRAGMA table_info("{t}")')] for t in tables}
        for table in tables:
            for row in data.get(table) or []:
                if not isinstance(row, dict):
                    continue
                values = {k: v for k, v in row.items() if k in columns_of[table]}
                if not values:
                    continue
                try:
                    connection.execute(
                        f'INSERT INTO "{table}" ({", ".join(f"{chr(34)}{c}{chr(34)}" for c in values)}) '
                        f'VALUES ({", ".join("?" for _ in values)})',
                        [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in values.values()],
                    )
                    inserted += 1
                except sqlite3.DatabaseError:
                    continue  # una riga che viola un vincolo si scarta
        connection.commit()
    finally:
        connection.close()
    return inserted


def _is_sqlite(path: Path) -> bool:
    with open(path, "rb") as file:
        return file.read(16) == b"SQLite format 3\x00"


def _sqlite_compatible(script: str) -> str:
    """Le differenze più comuni dei dump PostgreSQL/MySQL che SQLite non
    accetta: tipi SERIAL, AUTO_INCREMENT, ENGINE=..., apici inversi."""
    script = re.sub(r"\bBIGSERIAL\b|\bSERIAL\b", "INTEGER", script, flags=re.IGNORECASE)
    script = re.sub(r"\bAUTO_INCREMENT\b", "", script, flags=re.IGNORECASE)
    script = re.sub(r"\)\s*ENGINE\s*=\s*\w+[^;]*;", ");", script, flags=re.IGNORECASE)
    return script.replace("`", '"')
