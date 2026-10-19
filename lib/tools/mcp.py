"""
    Strumenti da un server MCP (piano "Agente con strumenti", A3), con il
    trasporto HTTP "streamable" del protocollo: initialize, poi tools/list
    (con paginazione). Ogni strumento del server diventa un ToolSpec con
    esecutore "mcp" (server, toolName), che l'utente sceglie se tenere.

    - Nome: quello del server in snake_case (l'originale resta in toolName).
    - Parametri: inputSchema del server.
    - Effetto dalle annotazioni MCP: readOnlyHint -> lettura;
      destructiveHint falso -> scrittura; altrimenti irreversibile (per il
      protocollo uno strumento non di sola lettura è distruttivo, salvo
      indicazione contraria).
    - Autenticazione: per leggere l'elenco si può passare un token una volta
      sola (mai salvato); nello strumento resta solo il nome della variabile
      d'ambiente (credentials_env) che lo conterrà in esecuzione.
"""
import json

import httpx

from lib.tools.spec import ToolSpec, snake_name, with_unique_name

PROTOCOL_VERSION = "2025-06-18"
TIMEOUT_SECONDS = 20
MAX_PAGES = 20


class McpError(ValueError):
    """Server irraggiungibile o risposta non MCP (messaggio per l'utente)."""


class McpClient:
    def __init__(self, url: str, token: str | None = None, client: httpx.Client | None = None):
        if not url.startswith(("http://", "https://")):
            raise McpError("L'indirizzo del server MCP deve iniziare con http:// o https://.")
        self.url = url
        self._http = client or httpx.Client(timeout=TIMEOUT_SECONDS)
        self._headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        if token:
            self._headers["Authorization"] = f"Bearer {token}"
        self._next_id = 0

    def list_tools(self) -> list[dict]:
        self._request("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                     "clientInfo": {"name": "llm-accademy", "version": "0.1"}})
        self._notify("notifications/initialized")
        tools, cursor = [], None
        for _ in range(MAX_PAGES):
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            tools += [t for t in result.get("tools") or [] if isinstance(t, dict)]
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return tools

    def _request(self, method: str, params: dict) -> dict:
        self._next_id += 1
        response = self._post({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params})
        session = response.headers.get("mcp-session-id")
        if session:
            self._headers["Mcp-Session-Id"] = session
        message = _message(response, self._next_id)
        if "error" in message:
            raise McpError(f"Il server MCP ha risposto con un errore a {method}: {message['error'].get('message')}")
        return message.get("result") or {}

    def _notify(self, method: str) -> None:
        self._post({"jsonrpc": "2.0", "method": method})

    def _post(self, payload: dict) -> httpx.Response:
        try:
            response = self._http.post(self.url, headers=self._headers, json=payload)
        except httpx.HTTPError as exc:
            raise McpError(f"Server MCP non raggiungibile ({self.url}): {exc}") from exc
        if response.status_code in (401, 403):
            raise McpError("Il server MCP ha rifiutato l'accesso: serve un token valido.")
        if response.status_code >= 400:
            raise McpError(f"Il server MCP ha risposto HTTP {response.status_code}.")
        return response


def _message(response: httpx.Response, request_id: int) -> dict:
    """La risposta JSON-RPC alla richiesta, in JSON semplice o in uno stream
    SSE (righe "data: ...")."""
    if "text/event-stream" in response.headers.get("content-type", ""):
        for line in response.text.splitlines():
            if line.startswith("data:"):
                try:
                    message = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if isinstance(message, dict) and message.get("id") == request_id:
                    return message
        raise McpError("Il server MCP non ha risposto alla richiesta.")
    try:
        message = response.json()
    except ValueError as exc:
        raise McpError("La risposta del server non è JSON-RPC: è davvero un server MCP?") from exc
    if isinstance(message, list):
        message = next((m for m in message if isinstance(m, dict) and m.get("id") == request_id), {})
    return message if isinstance(message, dict) else {}


def tools_from_mcp(url: str, token: str | None = None, credentials_env: str | None = None,
                   client: httpx.Client | None = None) -> list[dict]:
    """[{"operation": nome sul server, "tool": ToolSpec come dict}] (o
    "error" per gli strumenti non convertibili)."""
    out, names = [], set()
    for raw in McpClient(url, token, client).list_tools():
        label = str(raw.get("name") or "?")
        try:
            out.append({"operation": label, "tool": with_unique_name(_tool(url, raw, credentials_env), names).model_dump()})
        except ValueError as exc:
            out.append({"operation": label, "error": str(exc)})
    return out


def _tool(url: str, raw: dict, credentials_env: str | None) -> ToolSpec:
    annotations = raw.get("annotations") or {}
    if annotations.get("readOnlyHint"):
        effect = "read"
    elif annotations.get("destructiveHint") is False:
        effect = "write"
    else:
        effect = "irreversible"
    schema = raw.get("inputSchema") or {"type": "object", "properties": {}}
    return ToolSpec(
        name=snake_name(str(raw.get("name") or "")),
        description=(str(raw.get("description") or "").strip() or str(raw.get("title") or raw.get("name")))[:2000],
        parameters=schema,
        result=raw.get("outputSchema"),
        effect=effect,
        executor={"kind": "mcp", "server": url, "toolName": raw.get("name"),
                  **({"auth": {"type": "bearer", "env": credentials_env}} if credentials_env else {})},
        credentials=[credentials_env] if credentials_env else [],
        source="mcp",
    )
