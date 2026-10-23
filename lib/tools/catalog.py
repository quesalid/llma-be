"""
    Catalogo degli strumenti standard (piano "Agente con strumenti", A2):
    cerca_documenti, query_sql, email, richiesta_http, calcolo. Calendario e
    ticket arriveranno tramite MCP.

    Ogni voce ha uno schema della configurazione (configSchema, JSON Schema)
    e una funzione che, dalla configurazione scelta dall'utente, costruisce
    lo strumento (lib.tools.spec.ToolSpec): descrizione per il modello,
    parametri, effetto e nomi delle credenziali. Le scelte che limitano lo
    strumento (tabelle, domini, invio o bozza) stanno nella configurazione e
    l'esecutore le applica; la descrizione le riporta perché il modello le
    conosca.
"""
from jsonschema import Draft202012Validator

from lib.tools.spec import ToolSpec


class CatalogError(ValueError):
    """Voce inesistente o configurazione non valida (messaggio per l'utente)."""


def _search_documents(config: dict) -> ToolSpec:
    return ToolSpec(
        name="cerca_documenti",
        description="Cerca nella documentazione i brani pertinenti a una domanda e restituisce i più rilevanti con "
                    "documento e sezione. Usalo quando la risposta dipende dai documenti; puoi usarlo più volte con "
                    "ricerche diverse, per esempio per ogni documento citato.",
        parameters={"type": "object", "properties": {
            "query": {"type": "string", "description": "che cosa cercare, con le parole chiave della domanda"},
            "max_risultati": {"type": "integer", "minimum": 1, "maximum": 10, "default": config["max_results"]},
        }, "required": ["query"]},
        result={"type": "array", "items": {"type": "object", "properties": {
            "documento": {"type": "string"}, "sezione": {"type": "string"}, "testo": {"type": "string"}}}},
        effect="read",
        executor={"kind": "catalog", "catalogId": "cerca_documenti", "config": config},
        source="catalog",
    )


def _query_sql(config: dict) -> ToolSpec:
    tables = ", ".join(config["allowed_tables"])
    return ToolSpec(
        name=config.get("name") or "query_sql",
        description=f"Esegue una query SQL di sola lettura (SELECT) sul database {config['dialect']} e restituisce le "
                    f"righe (al massimo {config['max_rows']}). Tabelle consultabili: {tables}.",
        parameters={"type": "object", "properties": {
            "query": {"type": "string", "description": "una sola istruzione SELECT"}}, "required": ["query"]},
        result={"type": "object", "properties": {
            "colonne": {"type": "array", "items": {"type": "string"}}, "righe": {"type": "array"}}},
        effect="read",
        executor={"kind": "catalog", "catalogId": "query_sql", "config": config},
        credentials=[config["connection_env"]],
        source="catalog",
    )


def _email(config: dict) -> ToolSpec:
    send = config["mode"] == "invio"
    domains = config.get("allowed_domains") or []
    limit = f" Destinatari ammessi solo nei domini: {', '.join(domains)}." if domains else ""
    return ToolSpec(
        name="invia_email" if send else "prepara_email",
        description=("Invia un'e-mail. L'invio non si può annullare: chiedi conferma all'utente prima." if send else
                     "Prepara la bozza di un'e-mail, che l'utente rivede e invia.") + limit,
        parameters={"type": "object", "properties": {
            "a": {"type": "array", "items": {"type": "string", "format": "email"}, "minItems": 1},
            "cc": {"type": "array", "items": {"type": "string", "format": "email"}},
            "oggetto": {"type": "string", "minLength": 1},
            "testo": {"type": "string", "minLength": 1},
        }, "required": ["a", "oggetto", "testo"]},
        effect="irreversible" if send else "write",
        executor={"kind": "catalog", "catalogId": "email", "config": config},
        # La bozza torna all'utente: il server di posta serve solo per inviare.
        credentials=[config["smtp_env"]] if send else [],
        source="catalog",
    )


def _http_request(config: dict) -> ToolSpec:
    methods = config["allowed_methods"]
    return ToolSpec(
        name=config.get("name") or "richiesta_http",
        description=f"Esegue una richiesta HTTP ({', '.join(methods)}) verso i domini: "
                    f"{', '.join(config['allowed_domains'])}. Restituisce stato e corpo della risposta.",
        parameters={"type": "object", "properties": {
            "metodo": {"type": "string", "enum": methods},
            "url": {"type": "string", "format": "uri"},
            "corpo": {"type": "object", "description": "corpo JSON, solo per i metodi che lo prevedono"},
        }, "required": ["metodo", "url"]},
        result={"type": "object", "properties": {"stato": {"type": "integer"}, "corpo": {}}},
        effect="read" if set(methods) <= {"GET"} else "write",
        executor={"kind": "catalog", "catalogId": "richiesta_http", "config": config},
        credentials=[config["token_env"]] if config.get("token_env") else [],
        source="catalog",
    )


def _calculator(config: dict) -> ToolSpec:
    return ToolSpec(
        name="calcolo",
        description="Calcola un'espressione aritmetica (+, -, *, /, potenze, parentesi, round, abs, min, max, sqrt; "
                    "decimali con il punto, es. 0.22) e restituisce il risultato. Usalo per i conti invece di farli "
                    "a mente.",
        parameters={"type": "object", "properties": {
            "espressione": {"type": "string", "description": "es. (1200 - 150) * 1.22"}}, "required": ["espressione"]},
        result={"type": "number"},
        effect="read",
        executor={"kind": "catalog", "catalogId": "calcolo", "config": config},
        source="catalog",
    )


ENV = {"type": "string", "pattern": "^[A-Z][A-Z0-9_]{1,127}$"}
NAME = {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,63}$"}
DOMAINS = {"type": "array", "items": {"type": "string", "pattern": "^[a-z0-9.-]+\\.[a-z]{2,}$"}}

CATALOG = {
    "cerca_documenti": {
        "title": "Cerca nei documenti",
        "summary": "La ricerca nel corpus della pipeline (il RAG), usata dall'agente quando serve, anche più volte.",
        "configSchema": {"type": "object", "properties": {
            "max_results": {"type": "integer", "minimum": 1, "maximum": 10}},
            "additionalProperties": False},
        "defaults": {"max_results": 5},
        "build": _search_documents,
    },
    "query_sql": {
        "title": "Database SQL (sola lettura)",
        "summary": "Query SELECT su un database, limitate alle tabelle scelte.",
        "configSchema": {"type": "object", "properties": {
            "name": NAME,
            "dialect": {"type": "string", "enum": ["sqlite", "postgresql", "mysql"]},
            "allowed_tables": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1},
            "max_rows": {"type": "integer", "minimum": 1, "maximum": 1000},
            "connection_env": ENV,
        }, "required": ["dialect", "allowed_tables", "connection_env"], "additionalProperties": False},
        "defaults": {"dialect": "postgresql", "max_rows": 100, "connection_env": "SQL_DATABASE_URL"},
        "build": _query_sql,
    },
    "email": {
        "title": "E-mail",
        "summary": "Bozza da rivedere oppure invio (irreversibile, con conferma), con domini dei destinatari limitabili.",
        "configSchema": {"type": "object", "properties": {
            "mode": {"type": "string", "enum": ["bozza", "invio"]},
            "allowed_domains": DOMAINS,
            "smtp_env": ENV,
        }, "required": ["mode", "smtp_env"], "additionalProperties": False},
        "defaults": {"mode": "bozza", "allowed_domains": [], "smtp_env": "SMTP_URL"},
        "build": _email,
    },
    "richiesta_http": {
        "title": "Richiesta HTTP",
        "summary": "Chiamate a un servizio web, limitate ai domini e ai metodi scelti.",
        "configSchema": {"type": "object", "properties": {
            "name": NAME,
            "allowed_domains": {**DOMAINS, "minItems": 1},
            "allowed_methods": {"type": "array", "items": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH",
                                                                                   "DELETE"]},
                                "minItems": 1, "uniqueItems": True},
            "token_env": ENV,
        }, "required": ["allowed_domains", "allowed_methods"], "additionalProperties": False},
        "defaults": {"allowed_methods": ["GET"]},
        "build": _http_request,
    },
    "calcolo": {
        "title": "Calcolo",
        "summary": "Conti esatti su espressioni aritmetiche.",
        "configSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "defaults": {},
        "build": _calculator,
    },
}


def catalog_entries() -> list[dict]:
    """Le voci del catalogo per l'interfaccia (senza la funzione build)."""
    return [{"id": key, **{k: v for k, v in entry.items() if k != "build"}} for key, entry in CATALOG.items()]


def build_from_catalog(catalog_id: str, config: dict | None) -> ToolSpec:
    entry = CATALOG.get(catalog_id)
    if entry is None:
        raise CatalogError(f"Strumento di catalogo inesistente: {catalog_id!r}")
    merged = {**entry["defaults"], **(config or {})}
    errors = sorted(Draft202012Validator(entry["configSchema"]).iter_errors(merged), key=lambda e: list(e.path))
    if errors:
        where = "/".join(str(p) for p in errors[0].path) or "configurazione"
        raise CatalogError(f"Configurazione di {catalog_id} non valida ({where}): {errors[0].message}")
    return entry["build"](merged)
