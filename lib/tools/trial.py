"""
    Prova manuale di uno strumento dalla pagina Strumenti (POST
    /api/tools/{id}/try): l'utente scrive gli argomenti e vede che cosa
    succede, prima di usarlo in una pipeline.

    - Argomenti controllati contro lo schema dei parametri, come per l'agente.
    - Lettura vera: calcolo; query_sql sul database d'esempio caricato
      (mai sul database vero); API, richiesta HTTP, MCP e altri agenti con gli
      stessi esecutori del pacchetto (lib/deploy_package/agent_tools.py) e
      le credenziali nelle variabili d'ambiente del server.
    - Scrittura simulata: un'azione che modifica o non si annulla non parte;
      si mostra la richiesta che verrebbe inviata (le credenziali solo come
      nome della variabile, mai il valore).
    - cerca_documenti usa l'indice RAG di una pipeline: qui non si prova.
"""
import tempfile
from pathlib import Path

from jsonschema import Draft202012Validator

from lib.deploy_package.agent_tools import Runtime, api_request
from lib.tools.sim.calculator import CalculationError
from lib.tools.sim.sql import SqlDatabase, SqlError, prepare_database


def try_tool(tool: dict, arguments: dict, sample: Path | None = None, environ=None, http=None) -> dict:
    """{"executed", "ok", "result" | "error" | "preview", "durationMs"?}"""
    problems = sorted(Draft202012Validator(tool["parameters"]).iter_errors(arguments), key=lambda e: list(e.path))
    if problems:
        where = "/".join(str(p) for p in problems[0].path) or "argomenti"
        return {"executed": False, "ok": False, "error": f"Argomenti non validi ({where}): {problems[0].message}"}
    executor = tool["executor"]
    if tool.get("effect", "read") != "read":
        return {"executed": False, "ok": True, "preview": request_preview(tool, arguments)}
    catalog_id = executor.get("catalogId")
    if catalog_id == "cerca_documenti":
        return {"executed": False, "ok": False,
                "error": "La ricerca nei documenti usa l'indice RAG di una pipeline: si vede all'opera nella "
                         "Valutazione e nel pacchetto, non qui."}
    if catalog_id == "query_sql":
        return _sql_on_sample(executor.get("config") or {}, arguments["query"], sample)
    record = Runtime([tool], environ=environ, http=http).execute(tool["name"], arguments, False, set())
    return {"executed": True, "ok": record["ok"], "durationMs": record["durationMs"],
            **({"result": record["result"]} if record["ok"] else {"error": record["error"]})}


def _sql_on_sample(config: dict, statement: str, sample: Path | None) -> dict:
    if sample is None or not sample.exists():
        return {"executed": False, "ok": False,
                "error": "Carica una copia d'esempio del database per provare le query: il database vero non si "
                         "interroga da qui."}
    with tempfile.TemporaryDirectory() as folder:
        try:
            database = SqlDatabase(prepare_database(sample, None, Path(folder) / "prova.sqlite"),
                                   config["allowed_tables"], int(config.get("max_rows", 100)),
                                   config.get("dialect", "postgresql"))
            result = database.query(statement)
        except (SqlError, CalculationError, ValueError) as exc:
            return {"executed": True, "ok": False, "error": str(exc)}
    return {"executed": True, "ok": True, "result": result}


def request_preview(tool: dict, arguments: dict) -> dict:
    """Che cosa invierebbe lo strumento, senza inviarlo."""
    executor = tool["executor"]
    config = executor.get("config") or {}
    kind, catalog_id = executor.get("kind"), executor.get("catalogId")
    auth = (executor.get("auth") or {}).get("env")
    if catalog_id == "email":
        return {"azione": "invio e-mail" if config.get("mode") == "invio" else "bozza di e-mail",
                **{k: arguments[k] for k in ("a", "cc", "oggetto", "testo") if k in arguments},
                "credenziali": config.get("smtp_env") if config.get("mode") == "invio" else None}
    if catalog_id == "richiesta_http":
        return {"metodo": arguments["metodo"], "url": arguments["url"], "corpo": arguments.get("corpo"),
                "autenticazione": f"Bearer dalla variabile {config['token_env']}" if config.get("token_env") else None}
    if kind == "http":
        method, url, query, headers, body = api_request(executor, arguments)
        return {"metodo": method, "url": url, "query": query or None, "header": headers or None, "corpo": body,
                "autenticazione": f"Bearer dalla variabile {auth}" if auth else None}
    if kind == "mcp":
        return {"server": executor.get("server"), "strumento": executor.get("toolName"), "argomenti": arguments,
                "autenticazione": f"Bearer dalla variabile {auth}" if auth else None}
    if kind == "agent":
        return {"agente": executor.get("pipelineId"), "indirizzo dalla variabile": (tool.get("credentials") or [None])[0],
                "richiesta": arguments.get("richiesta")}
    return {"argomenti": arguments}
