"""Prova manuale di uno strumento: letture vere, scritture solo mostrate."""
import json

import httpx

from lib.tools.catalog import build_from_catalog
from lib.tools.spec import ToolSpec
from lib.tools.trial import try_tool

CALC = build_from_catalog("calcolo", {}).model_dump()
SEND = build_from_catalog("email", {"mode": "invio", "smtp_env": "SMTP_URL"}).model_dump()


def api(method: str, effect: str) -> dict:
    return ToolSpec(name="ordine", description="Ordine", effect=effect, source="openapi",
                    parameters={"type": "object", "properties": {"id": {"type": "string"}, "nota": {"type": "string"}},
                                "required": ["id"]},
                    executor={"kind": "http", "method": method, "url": "https://erp.nordica.it/ordini/{id}",
                              "parameterLocations": {"id": "path", "nota": "body"},
                              "auth": {"type": "bearer", "env": "ERP_TOKEN"}},
                    credentials=["ERP_TOKEN"]).model_dump()


def test_a_read_tool_runs_for_real():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"stato": "spedito"})

    http = httpx.Client(transport=httpx.MockTransport(handler))

    assert try_tool(CALC, {"espressione": "2 * (3 + 4)"})["result"] == 14
    result = try_tool(api("GET", "read"), {"id": "A7"}, environ={"ERP_TOKEN": "segreto"}, http=http)

    assert result["executed"] and result["result"] == {"stato": "spedito"}
    assert calls[0].headers["authorization"] == "Bearer segreto"


def test_a_writing_tool_is_only_shown_never_sent():
    calls = []
    http = httpx.Client(transport=httpx.MockTransport(lambda request: calls.append(request) or httpx.Response(200)))

    post = try_tool(api("POST", "write"), {"id": "A7", "nota": "urgente"}, environ={"ERP_TOKEN": "segreto"}, http=http)
    mail = try_tool(SEND, {"a": ["laura@nordica.it"], "oggetto": "Prova", "testo": "Ciao"},
                    environ={"SMTP_URL": "smtps://u:segreto@mail"})

    assert not calls and not post["executed"] and not mail["executed"]
    assert post["preview"]["url"] == "https://erp.nordica.it/ordini/A7" and post["preview"]["corpo"] == "urgente"
    assert post["preview"]["autenticazione"] == "Bearer dalla variabile ERP_TOKEN"
    assert mail["preview"]["azione"] == "invio e-mail" and mail["preview"]["credenziali"] == "SMTP_URL"
    assert "segreto" not in json.dumps([post, mail])


def test_sql_runs_only_on_the_sample_database(tmp_path):
    tool = build_from_catalog("query_sql", {"dialect": "sqlite", "allowed_tables": ["ordini"]}).model_dump()
    sample = tmp_path / "sample.sql"
    sample.write_text("CREATE TABLE ordini (id INTEGER, totale REAL); INSERT INTO ordini VALUES (1, 9.5);", encoding="utf-8")

    ok = try_tool(tool, {"query": "SELECT totale FROM ordini"}, sample)
    no_sample = try_tool(tool, {"query": "SELECT 1"}, None)

    assert ok["result"]["righe"] == [[9.5]]
    assert not no_sample["executed"] and "copia d'esempio" in no_sample["error"]


def test_invalid_arguments_and_document_search_are_explained():
    search = build_from_catalog("cerca_documenti", {}).model_dump()

    assert "Argomenti non validi" in try_tool(CALC, {})["error"]
    assert "indice RAG di una pipeline" in try_tool(search, {"query": "ferie"})["error"]
    assert "manca la variabile d'ambiente ERP_TOKEN" in try_tool(api("GET", "read"), {"id": "1"}, environ={})["error"]
