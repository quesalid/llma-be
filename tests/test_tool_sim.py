import json
import sqlite3

import pytest

from lib.tools.catalog import build_from_catalog
from lib.tools.openapi import tools_from_openapi
from lib.tools.samples import SampleError, save_sample
from lib.tools.sim.calculator import CalculationError, calculate
from lib.tools.sim.environment import Environment
from lib.tools.sim.sql import SqlDatabase, SqlError, empty_tables, fill_with_teacher, prepare_database

SCHEMA = """
CREATE TABLE clienti (id SERIAL PRIMARY KEY, nome TEXT NOT NULL, citta TEXT);
CREATE TABLE ordini (id SERIAL PRIMARY KEY, cliente_id INTEGER REFERENCES clienti(id), totale NUMERIC);
CREATE TABLE stipendi (persona TEXT, importo NUMERIC);
"""


class FakeTeacher:
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def chat(self, messages, system=None, max_tokens=4096, temperature=None, json_mode=False):
        self.prompts.append(messages[-1]["content"])
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


# --- calcolo -----------------------------------------------------------------

def test_calculator_computes_and_refuses_anything_else():
    assert calculate("(1200 - 150) * 1.22") == pytest.approx(1281.0)
    assert calculate("round(10 / 3, 2)") == 3.33 and calculate("max(2, 7) ** 2") == 49
    for bad in ("__import__('os').system('dir')", "10 / 0", "9 ** 999999", "a + 1", ""):
        with pytest.raises(CalculationError):
            calculate(bad)


# --- SQL ---------------------------------------------------------------------

@pytest.fixture
def database(tmp_path):
    path = prepare_database(None, SCHEMA + "INSERT INTO clienti (nome, citta) VALUES ('Rossi', 'Bologna'), ('Bianchi', 'Milano');"
                            "INSERT INTO ordini (cliente_id, totale) VALUES (1, 120), (1, 80), (2, 50);"
                            "INSERT INTO stipendi VALUES ('Rossi', 3000);", tmp_path / "db.sqlite")
    return SqlDatabase(path, ["clienti", "ORDINI"], max_rows=2)


def test_sql_reads_only_the_allowed_tables(database):
    result = database.query("SELECT c.nome, SUM(o.totale) AS totale FROM clienti c JOIN ordini o ON o.cliente_id = c.id "
                            "GROUP BY c.nome ORDER BY totale DESC")

    assert result == {"colonne": ["nome", "totale"], "righe": [["Rossi", 200.0], ["Bianchi", 50.0]]}
    assert database.query("SELECT * FROM ordini")["troncato"] is True  # più di max_rows righe
    for statement, message in [("SELECT * FROM stipendi", "Tabella non consultabile: stipendi"),
                               ("SELECT name FROM sqlite_master", "Tabella non consultabile"),
                               ("SELECT column_name FROM information_schema.columns", "Tabella non consultabile"),
                               ("SELECT * FROM read_csv('/etc/passwd')", "Funzioni di tabella"),
                               ("DELETE FROM clienti", "solo query SELECT"),
                               ("SELECT 1; DROP TABLE clienti", "Una sola istruzione"),
                               ("WITH x AS (SELECT * FROM stipendi) SELECT * FROM x", "stipendi"),
                               ("SELECT nome FROM clienti WHERE", "Errore SQL")]:
        with pytest.raises(SqlError) as error:
            database.query(statement)
        assert message in str(error.value), statement
    assert database.query("WITH x AS (SELECT * FROM clienti) SELECT COUNT(*) FROM x")["righe"] == [[2]]


def test_sql_speaks_the_configured_dialect_and_describes_its_schema(tmp_path):
    path = prepare_database(None, "CREATE TABLE ordini (id INTEGER, data DATE, stato TEXT);"
                            "INSERT INTO ordini VALUES (1, date('now', '-10 days'), 'aperto'), (2, '2020-01-01', 'chiuso');",
                            tmp_path / "d.sqlite")
    postgres = SqlDatabase(path, ["ordini"], dialect="postgresql")
    mysql = SqlDatabase(path, ["ordini"], dialect="mysql")

    recent = postgres.query("SELECT id, data FROM ordini WHERE data >= CURRENT_DATE - INTERVAL '3 months' AND stato ILIKE 'APER%'")
    by_year = postgres.query("SELECT EXTRACT(YEAR FROM data) AS anno, COUNT(*) FROM ordini GROUP BY 1 ORDER BY 1")
    mysql_recent = mysql.query("SELECT `id` FROM ordini WHERE data >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)")

    assert recent["righe"][0][0] == 1 and len(recent["righe"]) == 1 and isinstance(recent["righe"][0][1], str)
    assert by_year["righe"][0] == [2020, 1] and mysql_recent["righe"] == [[1]]
    assert postgres.schema() == "ordini(id INTEGER, data DATE, stato TEXT)"


def test_empty_tables_are_filled_by_the_teacher(tmp_path):
    path = prepare_database(None, SCHEMA, tmp_path / "db.sqlite")
    teacher = FakeTeacher([json.dumps({"tabelle": {
        "clienti": [{"id": 1, "nome": "Verdi", "citta": "Imola"}, {"id": 2, "nome": "Neri", "inventata": "x"}],
        "ordini": [{"id": 1, "cliente_id": 1, "totale": 99.5}, {"nome": "riga sbagliata"}],
    }})])

    inserted = fill_with_teacher(path, teacher, context="Gestionale di un'azienda meccanica")

    assert inserted == 3  # la riga senza colonne valide si scarta
    assert "CREATE TABLE clienti" in teacher.prompts[0] and "azienda meccanica" in teacher.prompts[0]
    assert empty_tables(path) == ["stipendi"]  # il teacher non l'ha riempita
    assert sqlite3.connect(path).execute("SELECT nome FROM clienti ORDER BY id").fetchall() == [("Verdi",), ("Neri",)]


# --- ambiente ----------------------------------------------------------------

def tools(*specs):
    return [s.model_dump() for s in specs]


def test_environment_checks_calls_before_executing_them(tmp_path):
    calc = build_from_catalog("calcolo", {})
    env = Environment(tools(calc))

    ok = env.call("calcolo", '{"espressione": "2 + 3"}')
    unknown = env.call("calcola", {"espressione": "2"})
    missing = env.call("calcolo", {})
    not_json = env.call("calcolo", "{espressione")

    assert ok.ok and json.loads(ok.content()) == {"risultato": 5}
    assert [c.error_kind for c in (unknown, missing, not_json)] == ["unknown_tool", "invalid_arguments", "invalid_arguments"]
    assert "espressione" in missing.error and len(env.calls) == 4


def test_errors_are_injected_but_never_on_calculator_and_search():
    calc = build_from_catalog("calcolo", {})
    http = build_from_catalog("richiesta_http", {"allowed_domains": ["api.example.com"]})
    env = Environment(tools(calc, http), teacher=FakeTeacher(['{"risposta": {"stato": 200}}']), error_rate=1.0)

    assert env.call("calcolo", {"espressione": "1+1"}).ok
    failed = env.call("richiesta_http", {"metodo": "GET", "url": "https://api.example.com/x"})
    assert failed.error_kind == "injected" and "errore" in json.loads(failed.content())


def test_email_goes_to_the_fake_mailbox_within_the_allowed_domains():
    mail = build_from_catalog("email", {"mode": "invio", "allowed_domains": ["nordica.it"]})
    env = Environment(tools(mail))

    sent = env.call("invia_email", {"a": ["laura@nordica.it"], "oggetto": "Ordine", "testo": "Confermato."})
    outside = env.call("invia_email", {"a": ["x@gmail.com"], "oggetto": "O", "testo": "T"})

    assert sent.result == {"id": "mail-1", "stato": "inviata"} and env.mailbox[0]["a"] == ["laura@nordica.it"]
    assert outside.error_kind == "execution" and "gmail.com" in outside.error and len(env.mailbox) == 1


def test_simulated_apis_answer_consistently_and_respect_the_result_schema():
    [order, create] = [tools_from_openapi({
        "openapi": "3.0.0", "servers": [{"url": "https://crm.example.com"}],
        "paths": {"/ordini/{id}": {"get": {"operationId": "leggiOrdine", "parameters": [
            {"name": "id", "in": "path", "schema": {"type": "integer"}}], "responses": {"200": {"content": {
                "application/json": {"schema": {"type": "object", "required": ["id", "stato"], "properties": {
                    "id": {"type": "integer"}, "stato": {"type": "string"}}}, "example": {"id": 7, "stato": "spedito"}}}}}}},
                  "/ordini": {"post": {"operationId": "creaOrdine", "responses": {"201": {"description": "ok"}}}}},
    })[i]["tool"] for i in (0, 1)]
    http = build_from_catalog("richiesta_http", {"allowed_domains": ["api.example.com"]})
    teacher = FakeTeacher(['{"risposta": {"creato": 12}}', '{"risposta": {"id": "sbagliato"}}',
                           '{"risposta": {"id": 12, "stato": "in lavorazione"}}'])
    env = Environment([order, create, http.model_dump()], teacher=teacher)

    created = env.call("crea_ordine", {})
    first = env.call("leggi_ordine", {"id": 12})
    again = env.call("leggi_ordine", {"id": 12})
    blocked = env.call("richiesta_http", {"metodo": "GET", "url": "https://evil.example.org/x"})

    assert order["result"]["required"] == ["id", "stato"] and order["executor"]["examples"] == [{"id": 7, "stato": "spedito"}]
    assert created.result == {"creato": 12}  # nessuno schema: qualunque risposta va bene
    assert first.result == {"id": 12, "stato": "in lavorazione"} and again.result == first.result
    # La lettura vede la creazione precedente e gli esempi reali; la risposta non conforme si ritenta.
    assert "crea_ordine" in teacher.prompts[1] and '"stato": "spedito"' in teacher.prompts[1]
    assert len(teacher.prompts) == 3 and blocked.error_kind == "execution" and "evil.example.org" in blocked.error


def test_an_agent_tool_is_answered_by_the_teacher_in_its_role():
    agent = {"name": "chiedi_supporto", "description": "Chiede all'agente «Supporto», specializzato in pompe di calore.",
             "parameters": {"type": "object", "properties": {"richiesta": {"type": "string"}}, "required": ["richiesta"]},
             "executor": {"kind": "agent", "pipelineId": "p", "version": "v"}, "effect": "read"}
    teacher = FakeTeacher(["E05 è l'alta pressione: controlla la portata."])
    env = Environment([agent], teacher=teacher)

    answer = env.call("chiedi_supporto", {"richiesta": "Cosa vuol dire E05?"})

    assert answer.result.startswith("E05") and "pompe di calore" in teacher.prompts[0]


# --- database d'esempio ------------------------------------------------------

def test_sample_databases_are_checked_when_uploaded(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMA_TOOLS_DIR", str(tmp_path / "tools"))
    sql_tool = build_from_catalog("query_sql", {"allowed_tables": ["clienti", "ordini"]}).executor

    name, empty = save_sample("t1", sql_tool, "schema.sql", SCHEMA.encode())
    sqlite_file = prepare_database(None, SCHEMA + "INSERT INTO clienti (nome) VALUES ('Rossi');", tmp_path / "x.sqlite")
    name_db, empty_db = save_sample("t2", sql_tool, "dati.db", sqlite_file.read_bytes())

    assert (name, empty) == ("sample.sql", ["clienti", "ordini"]) and (tmp_path / "tools" / "t1" / "sample.sql").exists()
    assert (name_db, empty_db) == ("sample.sqlite", ["ordini"])
    for executor, content, message in [
        (sql_tool, b"CREATE TABLE altro (x INT);", "clienti, ordini"),
        (sql_tool, b"\xff\xfe\x00binario", "SQLite"),
        (sql_tool, b"CREATE TABLE (", "SQLite"),
        (build_from_catalog("calcolo", {}).executor, SCHEMA.encode(), "query_sql"),
    ]:
        with pytest.raises(SampleError) as error:
            save_sample("t3", executor, "f.sql", content)
        assert message in str(error.value)


def test_the_sample_belongs_to_the_tool_and_goes_away_with_it(tmp_path, monkeypatch):
    import asyncio

    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from lib.db import Base
    from lib.models import User
    from lib.tools import registry

    monkeypatch.setenv("LLMA_TOOLS_DIR", str(tmp_path / "tools"))
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 't.db'}")

    async def scenario():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with async_sessionmaker(engine, expire_on_commit=False)() as db:
            user = User(email="u@x.it", hashed_password="", name="u")
            db.add(user)
            await db.commit()
            tool = await registry.create_from_catalog(db, user, "query_sql", {"allowed_tables": ["clienti"]})
            saved = await registry.save_sample(db, user, tool["id"], "schema.sql", SCHEMA.encode())
            folder_existed = (tmp_path / "tools" / tool["id"]).exists()
            await registry.delete_tool(db, user, tool["id"])
            return saved, folder_existed, (tmp_path / "tools" / tool["id"]).exists()

    saved, existed, exists_after = asyncio.run(scenario())

    assert saved["sample"] == "sample.sql" and saved["emptyTables"] == ["clienti"] and saved["version"] == 2
    assert existed and not exists_after
