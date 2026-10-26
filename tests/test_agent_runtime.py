"""Strumenti eseguiti nel pacchetto (passo E): i moduli si provano copiati in
una cartella come nel pacchetto vero, senza torch."""
import importlib
import json
import sqlite3
import sys
from contextlib import contextmanager

import httpx
import pytest

from lib.deploy_package import RUNTIME_MODULES, copy_runtime
from lib.tools.catalog import build_from_catalog
from lib.tools.spec import ToolSpec

CALC = build_from_catalog("calcolo", {}).model_dump()
SEND = build_from_catalog("email", {"mode": "invio", "allowed_domains": ["nordica.it"], "smtp_env": "SMTP_URL"}).model_dump()
MAIL = {"a": ["laura@nordica.it"], "oggetto": "Ordine", "testo": "Confermato."}


@pytest.fixture
def at(tmp_path):
    copy_runtime(tmp_path)
    names = [n[:-3] for n in RUNTIME_MODULES]
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, str(tmp_path))
    try:
        yield importlib.import_module("agent_tools")
    finally:
        sys.path.remove(str(tmp_path))
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def call(name, **arguments):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": arguments})}\n</tool_call>'


def scripted(*outputs):
    queue, seen = list(outputs), []

    def generate(conversation, tools):
        seen.append((conversation, tools))
        return queue.pop(0)

    generate.seen = seen
    return generate


class Smtp:
    def __init__(self):
        self.sent = []

    @contextmanager
    def __call__(self, url):
        self.url = url
        yield self

    def send_message(self, message):
        self.sent.append(message)


def test_the_instruction_says_when_to_use_tools_and_when_not():
    from lib.runners.tool_prompt import TOOL_INSTRUCTION

    assert "usa sempre gli strumenti" in TOOL_INSTRUCTION and "non rispondere a memoria" in TOOL_INSTRUCTION
    assert "non usarli quando non servono" in TOOL_INSTRUCTION
    assert "prima di chiamare qualsiasi strumento" in TOOL_INSTRUCTION


def test_the_agent_calls_a_tool_and_answers_with_its_result(at):
    generate = scripted(call("calcolo", espressione="120 * 1.22"), "Con l'IVA sono 146,40 euro.")

    result = at.run_agent(generate, at.Runtime([CALC]), [{"role": "user", "content": "120 euro con l'IVA?"}])

    assert result["content"] == "Con l'IVA sono 146,40 euro." and result["finish_reason"] == "stop"
    assert [r["result"] for r in result["trace"]] == [146.4]
    conversation, tools = generate.seen[1]
    assert conversation[0]["content"].startswith("Puoi usare gli strumenti")
    assert conversation[-1] == {"role": "tool", "name": "calcolo", "content": '{"risultato": 146.4}'}
    assert [t["function"]["name"] for t in tools] == ["calcolo"]


def test_an_irreversible_action_waits_for_the_users_confirmation(at):
    smtp = Smtp()
    runtime = at.Runtime([SEND], environ={"SMTP_URL": "smtps://agente:segreto@mail.nordica.it"}, smtp=smtp)
    ask = [{"role": "user", "content": "Scrivi a Laura che l'ordine è confermato"}]

    # Il modello prova a inviare subito: il server non esegue e glielo dice.
    hasty = at.run_agent(scripted(call("invia_email", **MAIL), "Invio a Laura «Ordine». Confermi?"), runtime, ask)
    assert hasty["trace"][0]["blocked"] and "chiedi conferma" in hasty["trace"][0]["error"] and not smtp.sent

    refused = [*ask, {"role": "assistant", "content": hasty["content"]}, {"role": "user", "content": "No, lascia stare."}]
    assert at.run_agent(scripted(call("invia_email", **MAIL), "Va bene."), runtime, refused)["trace"][0]["blocked"]

    confirmed = [*refused[:2], {"role": "user", "content": "Sì, mandala."}]
    sent = at.run_agent(scripted(call("invia_email", **MAIL), "Inviata."), runtime, confirmed)
    assert sent["trace"][0]["result"]["stato"] == "inviata" and len(smtp.sent) == 1
    assert smtp.sent[0]["To"] == "laura@nordica.it" and smtp.sent[0]["From"] == "agente"

    # La stessa conversazione rimandata (o un modello che ripete): non si invia due volte.
    again = at.run_agent(scripted(call("invia_email", **MAIL), "Già inviata."), runtime, confirmed)
    assert "già eseguita" in again["trace"][0]["error"] and len(smtp.sent) == 1


def test_an_identical_call_in_the_same_request_is_not_repeated(at):
    generate = scripted(call("calcolo", espressione="2+2"), call("calcolo", espressione="2+2"), "Fa 4.")

    result = at.run_agent(generate, at.Runtime([CALC]), [{"role": "user", "content": "2+2?"}])

    assert [r["blocked"] for r in result["trace"]] == [False, True] and result["content"] == "Fa 4."


def test_the_request_stops_after_the_step_limit(at):
    generate = scripted(*[call("calcolo", espressione=f"{i}+1") for i in range(at.MAX_STEPS)])

    result = at.run_agent(generate, at.Runtime([CALC]), [{"role": "user", "content": "conta"}])

    assert result["finish_reason"] == "length" and result["content"] == at.LIMIT_MESSAGE
    assert len(result["trace"]) == at.MAX_STEPS


def test_client_tools_go_back_to_the_client(at):
    weather = {"type": "function", "function": {"name": "meteo", "description": "Meteo di una città",
                                                "parameters": {"type": "object", "properties": {"citta": {"type": "string"}}}}}
    clash = {"type": "function", "function": {"name": "calcolo", "description": "altro", "parameters": {"type": "object"}}}
    generate = scripted(call("meteo", citta="Torino"))

    result = at.run_agent(generate, at.Runtime([CALC]), [{"role": "user", "content": "Che tempo fa a Torino?"}],
                          [weather, clash])

    assert result["finish_reason"] == "tool_calls" and not result["trace"]
    assert result["tool_calls"][0]["function"] == {"name": "meteo", "arguments": '{"citta": "Torino"}'}
    assert [t["function"]["description"] for t in generate.seen[0][1]][0].startswith("Calcola")
    # La risposta del client torna nel formato del chat template (argomenti come oggetto).
    history = at.chat_messages([{"role": "assistant", "content": None, "tool_calls": result["tool_calls"]},
                                {"role": "tool", "tool_call_id": "x", "content": "{\"gradi\": 12}"}])
    assert history[0]["tool_calls"][0]["function"]["arguments"] == {"citta": "Torino"} and history[0]["content"] == ""


def test_sql_runs_read_only_on_the_real_database(at, tmp_path):
    path = tmp_path / "azienda.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE ordini (id INTEGER, cliente TEXT, totale REAL)")
        db.execute("CREATE TABLE stipendi (nome TEXT, lordo REAL)")
        db.executemany("INSERT INTO ordini VALUES (?, ?, ?)", [(1, "Rossi", 120.5), (2, "Bianchi", 80.0)])
    tool = build_from_catalog("query_sql", {"dialect": "sqlite", "allowed_tables": ["ordini"],
                                            "connection_env": "DB_URL"}).model_dump()
    runtime = at.Runtime([tool], environ={"DB_URL": f"sqlite:///{path}"})

    description = runtime.functions()[0]["function"]["description"]
    ok = runtime.execute("query_sql", {"query": "SELECT cliente, totale FROM ordini ORDER BY id"}, False, set())
    secret = runtime.execute("query_sql", {"query": "SELECT * FROM stipendi"}, False, set())
    write = runtime.execute("query_sql", {"query": "DELETE FROM ordini"}, False, set())

    assert "Schema: ordini(id INTEGER, cliente TEXT, totale REAL)" in description and "stipendi" not in description
    assert ok["result"] == {"colonne": ["cliente", "totale"], "righe": [["Rossi", 120.5], ["Bianchi", 80.0]]}
    assert "Tabella non consultabile" in secret["error"] and "solo query SELECT" in write["error"]
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM ordini").fetchone() == (2,)


def test_api_and_mcp_tools_call_the_real_services_with_credentials_from_the_environment(at):
    api = ToolSpec(name="stato_ordine", description="Stato di un ordine", effect="read", source="openapi",
                   parameters={"type": "object", "properties": {"id": {"type": "string"}, "dettagli": {"type": "boolean"}},
                               "required": ["id"]},
                   executor={"kind": "http", "method": "GET", "url": "https://erp.nordica.it/ordini/{id}",
                             "parameterLocations": {"id": "path", "dettagli": "query"},
                             "auth": {"type": "bearer", "env": "ERP_TOKEN"}},
                   credentials=["ERP_TOKEN"]).model_dump()
    mcp = ToolSpec(name="crea_ticket", description="Apre un ticket", effect="read", source="mcp",
                   parameters={"type": "object", "properties": {"titolo": {"type": "string"}}},
                   executor={"kind": "mcp", "server": "https://mcp.nordica.it/mcp", "toolName": "createTicket"}).model_dump()
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "erp.nordica.it":
            return httpx.Response(200, json={"stato": "spedito"})
        body = json.loads(request.content)
        if body.get("method") == "tools/call":
            assert body["params"] == {"name": "createTicket", "arguments": {"titolo": "Stampante"}}
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"],
                                             "result": {"content": [{"type": "text", "text": "Ticket T-42 aperto"}]}})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body.get("id"), "result": {}})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    runtime = at.Runtime([api, mcp], environ={"ERP_TOKEN": "tok-123"}, http=http)

    order = runtime.execute("stato_ordine", {"id": "A/7", "dettagli": True}, False, set())
    ticket = runtime.execute("crea_ticket", {"titolo": "Stampante"}, False, set())
    unconfigured = at.Runtime([api], environ={}, http=http).execute("stato_ordine", {"id": "1"}, False, set())

    assert order["result"] == {"stato": "spedito"}
    assert str(requests[0].url) == "https://erp.nordica.it/ordini/A%2F7?dettagli=true"
    assert requests[0].headers["authorization"] == "Bearer tok-123"
    assert ticket["result"] == "Ticket T-42 aperto"
    assert "manca la variabile d'ambiente ERP_TOKEN" in unconfigured["error"]
    assert at.Runtime([api], environ={}).missing_credentials() == {"stato_ordine": ["ERP_TOKEN"]}


def test_every_call_is_traced_without_secrets(at, tmp_path):
    smtp = Smtp()
    runtime = at.Runtime([CALC, SEND], environ={"SMTP_URL": "smtps://agente:segreto@mail.nordica.it"}, smtp=smtp,
                         trace=at.TraceLog(tmp_path / "traces"))
    messages = [{"role": "user", "content": "Manda a Laura il totale"}, {"role": "assistant", "content": "Confermi?"},
                {"role": "user", "content": "Sì"}]

    at.run_agent(scripted(call("calcolo", espressione="1+1"), call("invia_email", **MAIL), "Fatto."), runtime, messages)

    [log] = (tmp_path / "traces").iterdir()
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [(r["tool"], r["ok"]) for r in records] == [("calcolo", True), ("invia_email", True)]
    assert records[0]["request"] == records[1]["request"] and "durationMs" in records[0]
    assert "segreto" not in log.read_text(encoding="utf-8")
