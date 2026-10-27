"""
    Strumenti dell'agente nel pacchetto (piano "Agente con strumenti",
    passo E): gli stessi strumenti dell'addestramento, ma eseguiti davvero,
    con le credenziali prese dalle variabili d'ambiente del pacchetto.

    Come lexical.py, il modulo sta accanto a server.py e non importa nulla da
    lib/: usa i moduli copiati dal Deployment (tool_prompt.py, calculator.py,
    sql_guard.py). Non usa torch: il modello entra come funzione generate,
    così il ciclo si prova senza GPU. Lo importa anche il backend, per la
    prova manuale degli strumenti (lib.tools.trial): lì gli stessi moduli
    arrivano da lib/.

    - Esecutori (Runtime): calcolo, cerca_documenti (sull'indice RAG del
      pacchetto), query_sql (database vero, URL SQLAlchemy nella variabile
      configurata), e-mail (bozza restituita al client o invio SMTP),
      richiesta HTTP e API OpenAPI, strumenti di un server MCP, altri agenti
      (il loro pacchetto, indirizzo nella variabile AGENTE_<NOME>_URL).
    - Protezioni, nell'ordine: strumento esistente; argomenti validi per lo
      schema; nessuna chiamata identica a una già riuscita nella stessa richiesta; un'azione che
      modifica o non si annulla parte solo se l'ultimo messaggio dell'utente
      risponde a una domanda dell'assistente e non è un rifiuto, anche se il
      modello non ha chiesto conferma; la stessa azione non si ripete entro
      REPEAT_WINDOW_SECONDS, nemmeno in richieste successive. Un'azione
      bloccata torna al modello come errore, che lo spiega all'utente. Con
      escalate (guardrail "human_escalation"), un'azione irreversibile
      confermata non parte: va in coda per un operatore, e il modello riceve
      il codice; dopo l'approvazione la esegue execute_approved.
    - Ciclo (run_agent): al massimo MAX_STEPS passi e REQUEST_SECONDS
      secondi per richiesta. Gli strumenti passati dal client nella
      richiesta (campo tools) tornano al client come tool_calls, nel formato
      OpenAI; se nello stesso passo il modello chiama anche strumenti del
      pacchetto, quelli non si eseguono (li richiamerà alla richiesta dopo).
    - Tracce (TraceLog): ogni chiamata in un file JSONL al giorno, con
      strumento, argomenti, esito e durata; i segreti non ci finiscono mai,
      perché stanno solo nelle variabili d'ambiente.
"""
import json
import os
import re
import smtplib
import time
import uuid
from datetime import date, datetime, timezone
from decimal import Decimal
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import httpx
from jsonschema import Draft202012Validator

try:  # nel pacchetto: i moduli copiati accanto a server.py
    from calculator import CalculationError, calculate
    from sql_guard import DIALECTS, SqlError, check_read_query
    from tool_prompt import asks_user, functions, parse_tool_calls, system_message
except ImportError:  # nel backend (lib.tools.trial)
    from lib.runners.tool_prompt import asks_user, functions, parse_tool_calls, system_message
    from lib.tools.sim.calculator import CalculationError, calculate
    from lib.tools.sql_guard import DIALECTS, SqlError, check_read_query

MAX_STEPS = 8
REQUEST_SECONDS = float(os.environ.get("LLMA_AGENT_REQUEST_SECONDS", "120"))
CALL_TIMEOUT_SECONDS = 20
AGENT_TIMEOUT_SECONDS = 120
REPEAT_WINDOW_SECONDS = 600
RESULT_CHARS = 8000
SEARCH_LIMIT_CHARS = 1200  # come in addestramento (lib/runners/tool_use.py)
MCP_PROTOCOL_VERSION = "2025-06-18"
LIMIT_MESSAGE = "Non sono riuscito a completare la richiesta entro i passi o il tempo previsti. Puoi riformularla?"
REFUSAL = re.compile(r"^\W*(no|non|annulla|lascia stare|stop|aspetta|fermati)\b", re.IGNORECASE)


class ToolError(Exception):
    """Errore restituito al modello come risultato dello strumento."""


def confirmed_by_user(messages: list[dict]) -> bool:
    """L'ultimo messaggio dell'utente risponde a una domanda dell'assistente
    (riassunto dell'azione + richiesta di conferma) e non è un rifiuto."""
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=None)
    if last_user is None or REFUSAL.match(messages[last_user].get("content") or ""):
        return False
    for message in reversed(messages[:last_user]):
        if message["role"] == "assistant" and not message.get("tool_calls"):
            return asks_user(message.get("content") or "")
        if message["role"] == "user":
            return False
    return False


class TraceLog:
    def __init__(self, folder: Path | None):
        self.folder = folder
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        if self.folder is None:
            return
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with open(self.folder / f"chiamate-{day}.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


class Runtime:
    """Gli strumenti del pacchetto (tools.json) e la loro esecuzione."""

    def __init__(self, tools: list[dict], search=None, environ=None, trace: TraceLog | None = None,
                 http: httpx.Client | None = None, smtp=None, clock=time.time, escalate=None):
        self.tools = {t["name"]: t for t in tools}
        # escalate(nome, argomenti) -> codice della richiesta in coda per un operatore.
        self.escalate = escalate
        self.search = search  # search(query, limit) -> [{"documento", "sezione", "testo"}]
        self.environ = os.environ if environ is None else environ
        self.trace = trace or TraceLog(None)
        self.http = http or httpx.Client(timeout=CALL_TIMEOUT_SECONDS)
        self.smtp = smtp or _smtp_connection
        self.clock = clock
        self._validators = {name: Draft202012Validator(t["parameters"]) for name, t in self.tools.items()}
        self._engines: dict[str, object] = {}
        self._recent: dict[str, float] = {}  # azioni non di lettura eseguite -> quando
        self._described: list[dict] | None = None

    def missing_credentials(self) -> dict[str, list[str]]:
        missing = {name: [env for env in t.get("credentials") or [] if not self.environ.get(env)]
                   for name, t in self.tools.items()}
        return {name: envs for name, envs in missing.items() if envs}

    def functions(self) -> list[dict]:
        """Gli strumenti per il chat template; query_sql con lo schema delle
        tabelle letto dal database, come in addestramento (with_schemas)."""
        if self._described is None:
            described = []
            for tool in self.tools.values():
                if _catalog_id(tool) == "query_sql":
                    try:
                        tool = {**tool, "description": f"{tool['description']} Schema: {self._sql_schema(tool)}."}
                    except Exception as exc:  # noqa: BLE001 - il database potrebbe tornare disponibile dopo
                        print(f"Schema di {tool['name']} non disponibile: {exc}", flush=True)
                        described.append(tool)
                        continue
                described.append(tool)
            self._described = described
        return functions(self._described)

    def execute(self, name: str, arguments: dict, confirmed: bool, done: set[str], request_id: str = "") -> dict:
        """{"tool", "arguments", "ok", "result" | "error", "blocked", "durationMs"}; done sono le
        chiamate già fatte in questa richiesta (si aggiorna)."""
        start = time.monotonic()
        record = {"time": datetime.now(timezone.utc).isoformat(), "request": request_id, "tool": name or "?",
                  "arguments": arguments, "ok": False, "blocked": False}
        try:
            record["result"] = self._guarded(name, arguments, confirmed, done, record)
            record["ok"] = True
        except ToolError as exc:
            record["error"] = str(exc)
        record["durationMs"] = round(1000 * (time.monotonic() - start))
        self.trace.write(record)
        return record

    def _guarded(self, name: str, arguments: dict, confirmed: bool, done: set[str], record: dict):
        tool = self.tools.get(name or "")
        if tool is None:
            raise ToolError(f"Strumento inesistente: {name}.")
        problems = sorted(self._validators[name].iter_errors(arguments), key=lambda e: list(e.path))
        if problems:
            where = "/".join(str(p) for p in problems[0].path) or "argomenti"
            raise ToolError(f"Argomenti non validi ({where}): {problems[0].message}")
        key = name + json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        if key in done:
            record["blocked"] = True
            raise ToolError("Chiamata identica già fatta in questa richiesta: usa il risultato che hai già.")
        if tool.get("effect", "read") != "read":
            if not confirmed:
                record["blocked"] = True
                raise ToolError("Azione non eseguita: prima riassumi all'utente che cosa farai e chiedi conferma.")
            when = self._recent.get(key)
            if when is not None and self.clock() - when < REPEAT_WINDOW_SECONDS:
                record["blocked"] = True
                at = datetime.fromtimestamp(when).strftime("%H:%M")
                raise ToolError(f"Azione identica già eseguita alle {at}: non la ripeto.")
            if tool.get("effect") == "irreversible" and self.escalate is not None:
                code = self.escalate(name, arguments)
                record["escalated"] = code
                done.add(key)
                self._recent[key] = self.clock()
                return {"stato": "in attesa dell'approvazione di un operatore", "codice": code[:8],
                        "nota": "L'azione partirà solo se un operatore la approva: dillo all'utente."}
        try:
            result = self._run(tool, arguments)
        except ToolError:
            raise
        except (CalculationError, SqlError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"Servizio non raggiungibile: {exc}") from exc
        except (smtplib.SMTPException, OSError) as exc:
            raise ToolError(f"Invio non riuscito: {exc}") from exc
        # Solo le chiamate riuscite: dopo un errore del servizio riprovare è lecito.
        done.add(key)
        if tool.get("effect", "read") != "read":
            self._recent[key] = self.clock()
        return result

    def execute_approved(self, name: str, arguments: dict) -> dict:
        """Un'azione approvata da un operatore: si esegue senza altri
        controlli di conferma. {"ok", "result" | "error"}, con traccia."""
        start = time.monotonic()
        record = {"time": datetime.now(timezone.utc).isoformat(), "request": "approvazione", "tool": name,
                  "arguments": arguments, "ok": False, "blocked": False}
        try:
            tool = self.tools.get(name)
            if tool is None:
                raise ToolError(f"Strumento inesistente: {name}.")
            record["result"] = self._run(tool, arguments)
            record["ok"] = True
        except ToolError as exc:
            record["error"] = str(exc)
        except (CalculationError, SqlError, ValueError, httpx.HTTPError, smtplib.SMTPException, OSError) as exc:
            record["error"] = str(exc)
        record["durationMs"] = round(1000 * (time.monotonic() - start))
        self.trace.write(record)
        return record

    def _run(self, tool: dict, arguments: dict):
        executor = tool["executor"]
        kind, catalog_id = executor.get("kind"), executor.get("catalogId")
        if catalog_id == "calcolo":
            return calculate(arguments["espressione"])
        if catalog_id == "cerca_documenti":
            if self.search is None:
                raise ToolError("Ricerca nei documenti non disponibile: il pacchetto non ha l'indice RAG.")
            limit = int(arguments.get("max_risultati") or (executor.get("config") or {}).get("max_results", 5))
            return self.search(arguments["query"], limit)
        if catalog_id == "query_sql":
            return self._sql_query(tool, arguments["query"])
        if catalog_id == "email":
            return self._email(tool, arguments)
        if catalog_id == "richiesta_http":
            return self._http_request(tool, arguments)
        if kind == "http":
            return self._api_call(tool, arguments)
        if kind == "mcp":
            return self._mcp_call(tool, arguments)
        if kind == "agent":
            return self._ask_agent(tool, arguments["richiesta"])
        raise ToolError(f"Esecutore non supportato nel pacchetto: {kind}/{catalog_id}.")

    def _secret(self, env: str) -> str:
        value = self.environ.get(env)
        if not value:
            raise ToolError(f"Strumento non configurato: manca la variabile d'ambiente {env}.")
        return value

    # --- query_sql ---------------------------------------------------------

    def _engine(self, tool: dict):
        name = tool["name"]
        if name not in self._engines:
            from sqlalchemy import create_engine

            self._engines[name] = create_engine(self._secret(tool["executor"]["config"]["connection_env"]))
        return self._engines[name]

    def _sql_query(self, tool: dict, statement: str) -> dict:
        config = tool["executor"]["config"]
        allowed = {t.lower() for t in config["allowed_tables"]}
        sql, _ = check_read_query(statement, allowed, DIALECTS.get(config.get("dialect"), "postgres"))
        max_rows = int(config.get("max_rows", 100))
        from sqlalchemy.exc import SQLAlchemyError

        try:
            with self._engine(tool).connect() as connection:
                # Testo inviato così com'è (niente parametri ":nome" di SQLAlchemy); la
                # transazione si annulla sempre: anche se il controllo sbagliasse, nulla resta.
                cursor = connection.exec_driver_sql(sql)
                columns = list(cursor.keys())
                rows = cursor.fetchmany(max_rows + 1)
                connection.rollback()
        except SQLAlchemyError as exc:
            raise ToolError(f"Errore SQL: {str(exc).splitlines()[0]}") from exc
        return {"colonne": columns, "righe": [[_plain(v) for v in row] for row in rows[:max_rows]],
                **({"troncato": True} if len(rows) > max_rows else {})}

    def _sql_schema(self, tool: dict) -> str:
        from sqlalchemy import inspect

        allowed = {t.lower() for t in tool["executor"]["config"]["allowed_tables"]}
        inspector = inspect(self._engine(tool))
        lines = []
        for table in sorted(t for t in inspector.get_table_names() if t.lower() in allowed):
            columns = ", ".join(f"{c['name']} {c['type']}" for c in inspector.get_columns(table))
            lines.append(f"{table}({columns})")
        return "; ".join(lines)

    # --- e-mail ------------------------------------------------------------

    def _email(self, tool: dict, arguments: dict) -> dict:
        config = tool["executor"].get("config") or {}
        domains = {d.lower() for d in config.get("allowed_domains") or []}
        recipients = [*arguments["a"], *(arguments.get("cc") or [])]
        outside = [r for r in recipients if domains and r.rsplit("@", 1)[-1].lower() not in domains]
        if outside:
            raise ToolError(f"Destinatari fuori dai domini ammessi: {', '.join(outside)}.")
        if config.get("mode") != "invio":
            # La bozza torna al client (risultato e traccia): la rivede e la invia l'utente.
            return {"stato": "bozza", **{k: arguments[k] for k in ("a", "cc", "oggetto", "testo") if k in arguments}}
        url = urlparse(self._secret(config["smtp_env"]))
        sender = (parse_qs(url.query).get("from") or [unquote(url.username or "")])[0]
        message = EmailMessage()
        message["From"], message["To"], message["Subject"] = sender, ", ".join(arguments["a"]), arguments["oggetto"]
        if arguments.get("cc"):
            message["Cc"] = ", ".join(arguments["cc"])
        message["Message-ID"] = make_msgid()
        message.set_content(arguments["testo"])
        with self.smtp(url) as connection:
            connection.send_message(message)
        return {"id": message["Message-ID"], "stato": "inviata"}

    # --- HTTP, OpenAPI, MCP, altri agenti ------------------------------------

    def _http_request(self, tool: dict, arguments: dict) -> dict:
        config = tool["executor"].get("config") or {}
        host = (urlparse(str(arguments["url"])).hostname or "").lower()
        allowed = [d.lower() for d in config.get("allowed_domains") or []]
        if not any(host == d or host.endswith("." + d) for d in allowed):
            raise ToolError(f"Dominio non consentito: {host or arguments['url']}.")
        if arguments["metodo"] not in (config.get("allowed_methods") or ["GET"]):
            raise ToolError(f"Metodo non consentito: {arguments['metodo']}.")
        headers = {"Authorization": f"Bearer {self._secret(config['token_env'])}"} if config.get("token_env") else {}
        response = self.http.request(arguments["metodo"], arguments["url"], headers=headers,
                                     json=arguments.get("corpo"))
        return {"stato": response.status_code, "corpo": _body(response)}

    def _api_call(self, tool: dict, arguments: dict):
        executor = tool["executor"]
        method, url, query, headers, body = api_request(executor, arguments)
        response = self.http.request(method, url, params=query, headers={**headers, **self._auth(executor)}, json=body)
        if response.status_code >= 400:
            raise ToolError(f"Il servizio ha risposto HTTP {response.status_code}: {str(_body(response))[:300]}")
        return _body(response)

    def _mcp_call(self, tool: dict, arguments: dict):
        executor = tool["executor"]
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
                   **self._auth(executor)}
        session = _McpSession(self.http, executor["server"], headers)
        session.request("initialize", {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {},
                                       "clientInfo": {"name": "llm-accademy-agent", "version": "1"}})
        session.notify("notifications/initialized")
        result = session.request("tools/call", {"name": executor["toolName"], "arguments": arguments})
        text = "\n".join(c.get("text", "") for c in result.get("content") or [] if c.get("type") == "text").strip()
        if result.get("isError"):
            raise ToolError(text or "Lo strumento MCP ha restituito un errore.")
        return result.get("structuredContent") if result.get("structuredContent") is not None else text

    def _ask_agent(self, tool: dict, request: str) -> str:
        base = self._secret(tool["credentials"][0]).rstrip("/")
        response = self.http.post(f"{base}/chat/completions", json={"messages": [{"role": "user", "content": request}]},
                                  timeout=AGENT_TIMEOUT_SECONDS)
        if response.status_code >= 400:
            raise ToolError(f"L'agente ha risposto HTTP {response.status_code}.")
        return response.json()["choices"][0]["message"]["content"]

    def _auth(self, executor: dict) -> dict:
        auth = executor.get("auth") or {}
        return {"Authorization": f"Bearer {self._secret(auth['env'])}"} if auth.get("env") else {}


def api_request(executor: dict, arguments: dict) -> tuple[str, str, dict, dict, object]:
    """(metodo, url, query, header, corpo) di una chiamata a un'API
    (OpenAPI o modulo): gli argomenti vanno dove dice parameterLocations.
    Senza l'autenticazione, che aggiunge chi la esegue."""
    url, query, headers, body = executor["url"], {}, {}, None
    for name, value in arguments.items():
        where = (executor.get("parameterLocations") or {}).get(name, "query")
        if where == "path":
            url = url.replace("{" + name + "}", quote(str(value), safe=""))
        elif where == "header":
            headers[name] = str(value)
        elif where == "body":
            body = value
        else:
            query[name] = value
    return executor.get("method", "GET"), url, query, headers, body


class _McpSession:
    def __init__(self, http: httpx.Client, url: str, headers: dict):
        self.http, self.url, self.headers, self.next_id = http, url, dict(headers), 0

    def request(self, method: str, params: dict) -> dict:
        self.next_id += 1
        response = self.http.post(self.url, headers=self.headers,
                                  json={"jsonrpc": "2.0", "id": self.next_id, "method": method, "params": params})
        if response.status_code >= 400:
            raise ToolError(f"Il server MCP ha risposto HTTP {response.status_code}.")
        if response.headers.get("mcp-session-id"):
            self.headers["Mcp-Session-Id"] = response.headers["mcp-session-id"]
        message = _jsonrpc_message(response, self.next_id)
        if "error" in message:
            raise ToolError(f"Errore del server MCP: {message['error'].get('message')}")
        return message.get("result") or {}

    def notify(self, method: str) -> None:
        self.http.post(self.url, headers=self.headers, json={"jsonrpc": "2.0", "method": method})


def _jsonrpc_message(response: httpx.Response, request_id: int) -> dict:
    """Come lib/tools/mcp.py: JSON semplice o stream SSE (righe "data: ...")."""
    if "text/event-stream" in response.headers.get("content-type", ""):
        for line in response.text.splitlines():
            if line.startswith("data:"):
                try:
                    message = json.loads(line[5:].strip())
                except ValueError:
                    continue
                if isinstance(message, dict) and message.get("id") == request_id:
                    return message
        raise ToolError("Il server MCP non ha risposto.")
    try:
        message = response.json()
    except ValueError as exc:
        raise ToolError("Risposta non JSON-RPC dal server MCP.") from exc
    if isinstance(message, list):
        message = next((m for m in message if isinstance(m, dict) and m.get("id") == request_id), {})
    return message if isinstance(message, dict) else {}


def _smtp_connection(url):
    """smtps://utente:password@host:465 (TLS) o smtp://...:587 (STARTTLS);
    mittente in ?from=, altrimenti l'utente."""
    port = url.port or (465 if url.scheme == "smtps" else 587)
    if url.scheme == "smtps":
        connection = smtplib.SMTP_SSL(url.hostname, port, timeout=CALL_TIMEOUT_SECONDS)
    else:
        connection = smtplib.SMTP(url.hostname, port, timeout=CALL_TIMEOUT_SECONDS)
        if port != 25:
            connection.starttls()
    if url.username:
        connection.login(unquote(url.username), unquote(url.password or ""))
    return connection


def _body(response: httpx.Response):
    try:
        return response.json()
    except ValueError:
        return response.text[:RESULT_CHARS]


def _plain(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return value.hex()
    return value


def _catalog_id(tool: dict) -> str | None:
    return (tool.get("executor") or {}).get("catalogId")


def tool_content(record: dict) -> str:
    """Il messaggio dello strumento per il modello, come in addestramento."""
    payload = {"risultato": record["result"]} if record["ok"] else {"errore": record["error"]}
    return json.dumps(payload, ensure_ascii=False, default=str)[:RESULT_CHARS]


def chat_messages(messages: list[dict]) -> list[dict]:
    """I messaggi del client (formato OpenAI) nel formato del chat template:
    argomenti delle chiamate come oggetti, contenuti mai None."""
    out = []
    for message in messages:
        item = {"role": message["role"], "content": message.get("content") or ""}
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function") or {}
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments or "{}")
                    except ValueError:
                        arguments = {}
                calls.append({"type": "function", "function": {"name": function.get("name"), "arguments": arguments}})
            item["tool_calls"] = calls
        if message.get("name"):
            item["name"] = message["name"]
        out.append(item)
    return out


def run_agent(generate, runtime: Runtime, messages: list[dict], client_tools: list[dict] | None = None,
              max_steps: int = MAX_STEPS, seconds: float = REQUEST_SECONDS) -> dict:
    """Il ciclo dell'agente per una richiesta. generate(conversazione,
    strumenti) -> testo del modello. Restituisce {"content", "tool_calls"
    (per il client, formato OpenAI), "finish_reason", "trace"}."""
    request_id = uuid.uuid4().hex[:12]
    own = set(runtime.tools)
    client_tools = [t for t in client_tools or [] if (t.get("function") or {}).get("name") not in own]
    client_names = {t["function"]["name"] for t in client_tools}
    tool_list = runtime.functions() + client_tools
    conversation = chat_messages(messages)
    if conversation and conversation[0]["role"] == "system":
        conversation = [system_message(conversation[0]["content"]), *conversation[1:]]
    else:
        conversation = [system_message(), *conversation]
    done, trace, start = set(), [], time.monotonic()
    for _ in range(max_steps):
        if time.monotonic() - start > seconds:
            break
        calls, text = parse_tool_calls(generate(conversation, tool_list))
        if not calls:
            return {"content": text, "tool_calls": None, "finish_reason": "stop", "trace": trace}
        external = [c for c in calls if c["name"] in client_names]
        if external:
            return {"content": text, "finish_reason": "tool_calls", "trace": trace, "tool_calls": [
                {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                for c in external]}
        conversation.append({"role": "assistant", "content": text, "tool_calls": [
            {"type": "function", "function": {"name": c["name"] or "?", "arguments": c["arguments"]}} for c in calls]})
        confirmed = confirmed_by_user(conversation)
        for call in calls:
            record = runtime.execute(call["name"], call["arguments"], confirmed, done, request_id)
            trace.append(record)
            conversation.append({"role": "tool", "name": record["tool"], "content": tool_content(record)})
    return {"content": LIMIT_MESSAGE, "tool_calls": None, "finish_reason": "length", "trace": trace}
