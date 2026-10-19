import asyncio
import json

import httpx
import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from lib.db import Base
from lib.models import User
from lib.tools import registry
from lib.tools.mcp import McpError, tools_from_mcp
from lib.tools.openapi import OpenApiError, tools_from_openapi
from lib.tools.spec import ToolSpec, snake_name

SPEC = """
openapi: 3.0.3
info: {title: CRM, version: "1"}
servers: [{url: "https://crm.example.com/api"}]
security: [{bearer: []}]
paths:
  /clienti/{id}:
    parameters:
      - {name: id, in: path, schema: {type: integer}, description: codice del cliente}
    get:
      operationId: getCliente
      summary: Dati di un cliente
      responses: {"200": {description: ok}}
    delete:
      operationId: deleteCliente
      responses: {"204": {description: ok}}
  /ordini:
    get:
      summary: Ordini di un cliente
      parameters:
        - {name: cliente, in: query, required: true, schema: {type: integer}}
        - {name: sessione, in: cookie, schema: {type: string}}
      security: []
      responses: {"200": {description: ok}}
    post:
      operationId: createOrdine
      requestBody:
        required: true
        content:
          application/json:
            schema: {$ref: "#/components/schemas/Ordine"}
      responses: {"201": {description: ok}}
components:
  schemas:
    Ordine:
      type: object
      required: [cliente, righe]
      properties:
        cliente: {type: integer}
        righe: {type: array, items: {$ref: "#/components/schemas/Riga"}}
    Riga:
      type: object
      properties: {codice: {type: string}, quantita: {type: integer}}
"""


def by_name(preview):
    return {item["tool"]["name"]: item["tool"] for item in preview}


def test_openapi_operations_become_http_tools():
    tools = by_name(tools_from_openapi(SPEC, credentials_env="CRM_TOKEN"))

    assert set(tools) == {"get_cliente", "delete_cliente", "get_ordini", "create_ordine"}
    cliente = tools["get_cliente"]
    assert cliente["effect"] == "read" and cliente["parameters"]["required"] == ["id"]
    assert cliente["parameters"]["properties"]["id"]["description"] == "codice del cliente"
    assert cliente["executor"] == {"kind": "http", "method": "GET", "url": "https://crm.example.com/api/clienti/{id}",
                                   "parameterLocations": {"id": "path"},
                                   "auth": {"type": "bearer", "env": "CRM_TOKEN"}}
    assert cliente["credentials"] == ["CRM_TOKEN"] and cliente["source"] == "openapi"
    assert tools["delete_cliente"]["effect"] == "irreversible"
    # security: [] nell'operazione toglie l'autenticazione; i cookie non si passano.
    assert tools["get_ordini"]["credentials"] == [] and set(tools["get_ordini"]["parameters"]["properties"]) == {"cliente"}
    # Il corpo JSON con i $ref annidati risolti.
    body = tools["create_ordine"]["parameters"]["properties"]["body"]
    assert tools["create_ordine"]["effect"] == "write" and body["properties"]["righe"]["items"]["properties"]["quantita"]
    assert all(ToolSpec(**t) for t in tools.values())


def test_openapi_base_url_override_and_errors():
    tools = by_name(tools_from_openapi(json.dumps({"openapi": "3.1.0", "paths": {"/stato": {"get": {}}}}),
                                       base_url="https://interno.example.com/"))

    assert tools["get_stato"]["executor"]["url"] == "https://interno.example.com/stato"
    for document, message in [("swagger: '2.0'", "OpenAPI 3"), ("{non json: [", "JSON né YAML"),
                              (json.dumps({"openapi": "3.0.0", "paths": {"/x": {"get": {}}}}), "URL del servizio")]:
        with pytest.raises(OpenApiError) as error:
            tools_from_openapi(document)
        assert message in str(error.value)


def test_names_are_snake_case_and_unique():
    assert snake_name("getClienteByID") == "get_cliente_by_id"
    assert snake_name("get_/ordini/{id}") == "get_ordini_id"
    assert snake_name("3d-model") == "op_3d_model"
    document = {"openapi": "3.0.0", "servers": [{"url": "https://a.example.com"}],
                "paths": {"/a": {"get": {"operationId": "leggi"}}, "/b": {"get": {"operationId": "leggi"}}}}
    assert sorted(by_name(tools_from_openapi(document))) == ["leggi", "leggi_2"]


class FakeMcpServer:
    """Risponde in SSE a initialize e in JSON a tools/list, con una sessione
    e due pagine di strumenti."""

    def __init__(self, require_token: str | None = None):
        self.require_token = require_token
        self.sessions: list[str | None] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.require_token and request.headers.get("authorization") != f"Bearer {self.require_token}":
            return httpx.Response(401)
        message = json.loads(request.content)
        self.sessions.append(request.headers.get("mcp-session-id"))
        if "id" not in message:
            return httpx.Response(202)
        if message["method"] == "initialize":
            body = json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": {"protocolVersion": "2025-06-18"}})
            return httpx.Response(200, headers={"content-type": "text/event-stream", "mcp-session-id": "s1"},
                                  text=f"event: message\ndata: {body}\n\n")
        if message["params"].get("cursor") is None:
            result = {"tools": [
                {"name": "search-tickets", "description": "Cerca i ticket", "annotations": {"readOnlyHint": True},
                 "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
                {"name": "update.ticket", "description": "Aggiorna un ticket", "annotations": {"destructiveHint": False},
                 "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
            ], "nextCursor": "p2"}
        else:
            result = {"tools": [{"name": "close_ticket", "inputSchema": {"type": "object"}}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result})


def test_mcp_server_tools_become_mcp_tools_with_effects_from_annotations():
    server = FakeMcpServer(require_token="segreto")
    client = httpx.Client(transport=httpx.MockTransport(server))

    tools = by_name(tools_from_mcp("https://mcp.example.com/mcp", "segreto", "HELPDESK_TOKEN", client=client))

    assert {name: t["effect"] for name, t in tools.items()} == {
        "search_tickets": "read", "update_ticket": "write", "close_ticket": "irreversible"}
    assert tools["update_ticket"]["executor"] == {"kind": "mcp", "server": "https://mcp.example.com/mcp",
                                                   "toolName": "update.ticket",
                                                   "auth": {"type": "bearer", "env": "HELPDESK_TOKEN"}}
    assert tools["close_ticket"]["description"] == "close_ticket"
    # Il token della lettura non finisce nello strumento; la sessione si riusa dopo initialize.
    assert "segreto" not in json.dumps(tools) and server.sessions == [None, "s1", "s1", "s1"]


def test_mcp_errors_are_explained():
    unauthorized = httpx.Client(transport=httpx.MockTransport(FakeMcpServer(require_token="giusto")))
    not_mcp = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, text="<html>")))

    for client, message in [(unauthorized, "token valido"), (not_mcp, "server MCP")]:
        with pytest.raises(McpError) as error:
            tools_from_mcp("https://mcp.example.com/mcp", client=client)
        assert message in str(error.value)
    with pytest.raises(McpError):
        tools_from_mcp("ftp://mcp.example.com")


def test_bulk_creation_is_all_or_nothing(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    session = async_sessionmaker(engine, expire_on_commit=False)

    async def scenario():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with session() as db:
            user = User(email="u@x.it", hashed_password="", name="u")
            db.add(user)
            await db.commit()
            specs = [ToolSpec(**t) for t in by_name(tools_from_openapi(SPEC)).values()]
            created = await registry.create_tools(db, user, specs[:2])
            with pytest.raises(registry.ToolNameTakenError):
                await registry.create_tools(db, user, specs)  # i primi due esistono già
            return created, await registry.list_tools(db, user)

    created, listed = asyncio.run(scenario())

    assert len(created) == 2 and len(listed) == 2
