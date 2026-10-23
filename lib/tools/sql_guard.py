"""
    Controllo delle query di query_sql, uguale per il database di prova
    (lib.tools.sim.sql) e per il database vero nel pacchetto: il Deployment
    copia questo modulo accanto a server.py, quindi dipende solo da sqlglot.

    check_read_query accetta una sola istruzione di lettura (SELECT, anche
    con CTE) sulle tabelle consentite e restituisce l'albero sintattico;
    rifiuta scritture, più istruzioni, funzioni di tabella (lettura di file)
    e tabelle di altri schemi.
"""
import sqlglot
from sqlglot import exp

DIALECTS = {"postgresql": "postgres", "mysql": "mysql", "sqlite": "sqlite"}
FORBIDDEN = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command, exp.Into, exp.Merge)


class SqlError(ValueError):
    """Query rifiutata o fallita (messaggio restituito al modello)."""


def check_read_query(statement: str, allowed: set[str], dialect: str) -> tuple[str, exp.Expression]:
    """(testo senza ; finale, albero) di una query ammessa. dialect è quello
    di sqlglot ("postgres", "mysql", "sqlite"); allowed in minuscolo."""
    text = str(statement).strip().rstrip(";").strip()
    try:
        trees = [t for t in sqlglot.parse(text, read=dialect) if t is not None]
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
        if table.db or name not in allowed:
            raise SqlError(f"Tabella non consultabile: {table.sql()}. Tabelle consentite: {', '.join(sorted(allowed))}.")
    return text, tree
