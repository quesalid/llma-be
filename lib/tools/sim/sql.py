"""
    Database di prova per lo strumento query_sql (piano, B1).

    - Fonte: la copia d'esempio dell'utente (file SQLite, o script SQL con
      CREATE TABLE ed eventuali INSERT); se le tabelle restano vuote, il
      teacher genera righe plausibili e coerenti con lo schema e le chiavi
      (fill_with_teacher). Il risultato si salva come file SQLite nella
      cartella del run, per riusarlo (e non ripagare il teacher).
    - Esecuzione (SqlDatabase.query): una sola query di lettura nel dialetto
      configurato, eseguita su DuckDB con le sole tabelle consentite (vedi
      la classe); al massimo max_rows righe.
    - Schema (SqlDatabase.schema): tabelle, colonne e tipi, che la
      descrizione dello strumento riporta perché il modello non debba
      indovinarli; in esercizio lo si legge dal database vero.
"""
import json
import re
import shutil
import sqlite3
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import sqlglot
from sqlglot import exp

ROWS_PER_TABLE = 15
MAX_SCRIPT_BYTES = 20_000_000


class SqlError(ValueError):
    """Query rifiutata o fallita (messaggio restituito al modello)."""


class SqlDatabase:
    """Il database di prova interrogabile dal modello. Le query si eseguono su
    DuckDB, che accetta la sintassi PostgreSQL (INTERVAL, EXTRACT, DATE_TRUNC,
    ILIKE, ...); quelle MySQL e SQLite si traducono con sqlglot. Tre difese:
    il DuckDB in memoria contiene solo le tabelle consentite; sqlglot rifiuta
    tutto ciò che non è una sola query di lettura su quelle tabelle; DuckDB
    non può accedere ai file."""

    def __init__(self, path: Path, allowed_tables: list[str], max_rows: int = 100, dialect: str = "postgresql"):
        self.path = Path(path)
        self.allowed = {t.lower() for t in allowed_tables}
        self.max_rows = max_rows
        self.dialect = DIALECTS.get(dialect, "postgres")
        self._duck = None

    def query(self, statement: str) -> dict:
        sql = self._checked(str(statement))
        try:
            cursor = self._connection().execute(sql)
            columns = [d[0] for d in cursor.description or []]
            rows = cursor.fetchmany(self.max_rows + 1)
        except duckdb.Error as exc:
            raise SqlError(f"Errore SQL: {str(exc).splitlines()[0]}") from exc
        truncated = len(rows) > self.max_rows
        return {"colonne": columns, "righe": [[_plain(v) for v in r] for r in rows[: self.max_rows]],
                **({"troncato": True} if truncated else {})}

    def schema(self) -> str:
        """Le tabelle consentite con colonne e tipi, per la descrizione dello
        strumento: "ordini(id INTEGER, data DATE, ...)"."""
        connection = sqlite3.connect(self.path)
        try:
            lines = []
            for table in self._tables(connection):
                columns = ", ".join(f"{c[1]} {c[2] or 'TEXT'}".strip() for c in connection.execute(f'PRAGMA table_info("{table}")'))
                lines.append(f"{table}({columns})")
            return "; ".join(lines)
        finally:
            connection.close()

    def _checked(self, statement: str) -> str:
        text = statement.strip().rstrip(";").strip()
        try:
            trees = [t for t in sqlglot.parse(text, read=self.dialect) if t is not None]
        except sqlglot.errors.ParseError as exc:
            raise SqlError(f"Errore SQL: {str(exc).splitlines()[0]}") from exc
        if len(trees) != 1:
            raise SqlError("Una sola istruzione per volta.")
        tree = trees[0]
        if not isinstance(tree, exp.Query) or any(tree.find(kind) for kind in FORBIDDEN):
            raise SqlError("Sono ammesse solo query SELECT.")
        ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
        for table in tree.find_all(exp.Table):
            name = table.name.lower()
            if not name or not isinstance(table.this, exp.Identifier):
                raise SqlError("Funzioni di tabella non ammesse: interroga solo le tabelle del database.")
            if name in ctes and not table.db:
                continue
            if table.db or name not in self.allowed:
                raise SqlError(f"Tabella non consultabile: {table.sql()}. Tabelle consentite: {', '.join(sorted(self.allowed))}.")
        return text if self.dialect == "postgres" else tree.sql(dialect="duckdb")

    def _connection(self):
        if self._duck is None:
            duck = duckdb.connect(":memory:")
            source = sqlite3.connect(self.path)
            try:
                for table in self._tables(source):
                    columns = list(source.execute(f'PRAGMA table_info("{table}")'))
                    definition = ", ".join(f'"{c[1]}" {_duck_type(c[2])}' for c in columns)
                    duck.execute(f'CREATE TABLE "{table}" ({definition})')
                    rows = source.execute(f'SELECT * FROM "{table}"').fetchall()
                    marks = ", ".join("?" for _ in columns)
                    for row in rows:
                        try:
                            duck.execute(f'INSERT INTO "{table}" VALUES ({marks})', list(row))
                        except duckdb.Error:
                            continue  # un valore non convertibile (es. data malformata): riga scartata
            finally:
                source.close()
            duck.execute("SET enable_external_access = false")
            duck.execute("SET lock_configuration = true")
            self._duck = duck
        return self._duck

    def _tables(self, connection) -> list[str]:
        names = [r[0] for r in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        return [n for n in names if n.lower() in self.allowed]


DIALECTS = {"postgresql": "postgres", "mysql": "mysql", "sqlite": "sqlite"}
FORBIDDEN = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command, exp.Into, exp.Merge)


def _duck_type(declared: str | None) -> str:
    kind = (declared or "").upper()
    if "INT" in kind:
        return "BIGINT"
    if "TIMESTAMP" in kind or "DATETIME" in kind:
        return "TIMESTAMP"
    if "DATE" in kind:
        return "DATE"
    if any(k in kind for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
        return "DOUBLE"
    if "BOOL" in kind:
        return "BOOLEAN"
    return "VARCHAR"


def _plain(value):
    """Valori JSON: date e decimali come testo e numeri."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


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


def invent_schema(teacher, tables: list[str], dialect: str, context: str = "") -> str:
    """Senza database d'esempio, lo schema delle tabelle consentite lo propone
    il teacher (il database vero non è raggiungibile dall'addestramento):
    CREATE TABLE eseguibili su SQLite, con chiavi e colonne plausibili."""
    from lib.runners.judge import parse_verdict

    prompt = (
        (f"{context}\n\n" if context else "")
        + f"Un database {dialect} ha le tabelle: {', '.join(tables)}. Proponi uno schema plausibile per queste tabelle "
        "(e solo queste): colonne con nomi e tipi realistici, chiave primaria, chiavi esterne tra le tabelle dove ha "
        "senso. Istruzioni CREATE TABLE compatibili con SQLite (tipi INTEGER, TEXT, REAL, NUMERIC, DATE), le tabelle "
        'referenziate prima. Rispondi con un JSON: {"sql": "CREATE TABLE ...; CREATE TABLE ...;"}'
    )
    reply = teacher.chat([{"role": "user", "content": prompt}], max_tokens=2000, json_mode=True,
                         system="Progetti schemi di database. Rispondi solo con un oggetto JSON.")
    script = str((parse_verdict(reply) or {}).get("sql") or "")
    if "create table" not in script.lower():
        raise SqlError("Il teacher non ha proposto uno schema per il database di prova.")
    return script
