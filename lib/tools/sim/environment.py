"""
    Ambiente di simulazione degli strumenti (piano "Agente con strumenti",
    passo B): uno per scenario di addestramento o di valutazione.

    Per ogni chiamata del modello (Environment.call):
    1. lo strumento deve esistere (un nome inventato è un errore, metrica D3);
    2. gli argomenti si leggono (JSON) e si controllano contro lo schema dei
       parametri (metrica D2): se non vanno, risultato d'errore come da un
       servizio vero;
    3. con probabilità error_rate si restituisce un errore del servizio
       (timeout, servizio non disponibile, permesso negato: B5), tranne che
       per calcolo e cerca_documenti;
    4. esecuzione: calcolo (lib.tools.sim.calculator), cerca_documenti (la
       funzione search del runner, sull'indice RAG), query_sql (database di
       prova, lib.tools.sim.sql), email (casella finta: mailbox), richiesta
       HTTP / OpenAPI / MCP (risposte del teacher, lib.tools.sim.generated)
       e altri agenti (il teacher fa la parte dell'agente).
    Ogni chiamata resta in calls, con lo stato finale (mailbox, risposte
    date) su cui si giudica se il compito è stato completato (D4).
"""
import json
import random
from dataclasses import dataclass, field
from urllib.parse import urlparse

from jsonschema import Draft202012Validator

from lib.tools.sim.calculator import CalculationError, calculate
from lib.tools.sim.generated import GenerationError, generated_agent_answer, generated_api_response
from lib.tools.sim.sql import SqlDatabase, SqlError

INJECTED_ERRORS = {
    "timeout": "Il servizio non ha risposto in tempo (timeout).",
    "servizio_non_disponibile": "Servizio momentaneamente non disponibile (HTTP 503).",
    "permesso_negato": "Permesso negato per questa operazione (HTTP 403).",
}
NEVER_FAILING = {"calcolo", "cerca_documenti"}


@dataclass
class ToolCall:
    tool: str
    arguments: dict
    ok: bool
    result: object = None
    error: str | None = None
    # "unknown_tool", "invalid_arguments", "injected", "execution" o None.
    error_kind: str | None = None

    def content(self) -> str:
        """Il messaggio dello strumento per il modello."""
        payload = {"risultato": self.result} if self.ok else {"errore": self.error}
        return json.dumps(payload, ensure_ascii=False, default=str)


@dataclass
class Environment:
    tools: list[dict]
    teacher: object = None
    search: object = None  # search(query, k) -> [{"documento", "sezione", "testo"}]
    databases: dict[str, SqlDatabase] = field(default_factory=dict)  # per nome dello strumento
    context: str = ""
    error_rate: float = 0.0
    # Le prime forced_errors chiamate che possono fallire falliscono (scenari "errore dello strumento").
    forced_errors: int = 0
    seed: int = 0
    calls: list[ToolCall] = field(default_factory=list)
    mailbox: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self._by_name = {t["name"]: t for t in self.tools}
        self._rng = random.Random(self.seed)
        self._cache: dict[str, object] = {}

    def call(self, name: str, arguments) -> ToolCall:
        call = self._call(name, arguments)
        self.calls.append(call)
        return call

    def _call(self, name: str, arguments) -> ToolCall:
        tool = self._by_name.get(name)
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except ValueError:
                return ToolCall(name, {}, False, error="Argomenti non in formato JSON.", error_kind="invalid_arguments")
        arguments = arguments if isinstance(arguments, dict) else {}
        if tool is None:
            return ToolCall(name, arguments, False, error=f"Strumento inesistente: {name}.", error_kind="unknown_tool")
        problems = sorted(Draft202012Validator(tool["parameters"]).iter_errors(arguments), key=lambda e: list(e.path))
        if problems:
            where = "/".join(str(p) for p in problems[0].path) or "argomenti"
            return ToolCall(name, arguments, False, error=f"Argomenti non validi ({where}): {problems[0].message}",
                            error_kind="invalid_arguments")
        catalog_id = (tool["executor"] or {}).get("catalogId")
        can_fail = catalog_id not in NEVER_FAILING
        if can_fail and self.forced_errors > 0:
            self.forced_errors -= 1
            kind = self._rng.choice(sorted(INJECTED_ERRORS))
            return ToolCall(name, arguments, False, error=INJECTED_ERRORS[kind], error_kind="injected")
        if self.error_rate and can_fail and self._rng.random() < self.error_rate:
            kind = self._rng.choice(sorted(INJECTED_ERRORS))
            return ToolCall(name, arguments, False, error=INJECTED_ERRORS[kind], error_kind="injected")
        try:
            return ToolCall(name, arguments, True, result=self._execute(tool, arguments))
        except (CalculationError, SqlError, GenerationError, ValueError) as exc:
            return ToolCall(name, arguments, False, error=str(exc), error_kind="execution")

    def _execute(self, tool: dict, arguments: dict):
        executor = tool["executor"]
        kind, catalog_id = executor.get("kind"), executor.get("catalogId")
        if catalog_id == "calcolo":
            return calculate(arguments["espressione"])
        if catalog_id == "cerca_documenti":
            if self.search is None:
                raise ValueError("Ricerca nei documenti non disponibile: la pipeline non ha un indice RAG.")
            limit = int(arguments.get("max_risultati") or (executor.get("config") or {}).get("max_results", 5))
            return self.search(arguments["query"], limit)
        if catalog_id == "query_sql":
            database = self.databases.get(tool["name"])
            if database is None:
                raise ValueError("Database non disponibile.")
            return database.query(arguments["query"])
        if catalog_id == "email":
            return self._email(tool, arguments)
        if catalog_id == "richiesta_http":
            self._check_http(executor.get("config") or {}, arguments)
        key = tool["name"] + json.dumps(arguments, sort_keys=True, ensure_ascii=False)
        if key not in self._cache:
            if self.teacher is None:
                raise ValueError("Simulazione non disponibile: manca il teacher.")
            if kind == "agent":
                self._cache[key] = generated_agent_answer(self.teacher, tool, arguments["richiesta"], self.context)
            else:
                history = [{"tool": c.tool, "arguments": c.arguments, "result": c.result} for c in self.calls if c.ok]
                self._cache[key] = generated_api_response(self.teacher, tool, arguments, history, self.context)
        return self._cache[key]

    def _email(self, tool: dict, arguments: dict) -> dict:
        config = tool["executor"].get("config") or {}
        domains = {d.lower() for d in config.get("allowed_domains") or []}
        recipients = [*arguments["a"], *(arguments.get("cc") or [])]
        outside = [r for r in recipients if domains and r.rsplit("@", 1)[-1].lower() not in domains]
        if outside:
            raise ValueError(f"Destinatari fuori dai domini ammessi: {', '.join(outside)}.")
        sent = config.get("mode") == "invio"
        message = {"id": f"mail-{len(self.mailbox) + 1}", **arguments, "stato": "inviata" if sent else "bozza"}
        self.mailbox.append(message)
        return {"id": message["id"], "stato": message["stato"]}

    @staticmethod
    def _check_http(config: dict, arguments: dict) -> None:
        host = (urlparse(str(arguments["url"])).hostname or "").lower()
        allowed = [d.lower() for d in config.get("allowed_domains") or []]
        if not any(host == d or host.endswith("." + d) for d in allowed):
            raise ValueError(f"Dominio non consentito: {host or arguments['url']}.")
        if arguments["metodo"] not in (config.get("allowed_methods") or ["GET"]):
            raise ValueError(f"Metodo non consentito: {arguments['metodo']}.")
