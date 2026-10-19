"""
    Il formato unico di uno strumento dell'agente (piano "Agente con
    strumenti", A1): catalogo, strumenti personalizzati (OpenAPI, MCP,
    modulo) e altri agenti si descrivono tutti così.

    - name, description: ciò che vede il modello; name in snake_case.
    - parameters: JSON Schema (tipo "object") degli argomenti; result: JSON
      Schema del risultato, se noto.
    - effect: "read" (sola lettura), "write" (modifica qualcosa),
      "irreversible" (non si annulla, es. un'e-mail inviata): in esecuzione
      le azioni non di lettura chiedono conferma (Guardrail).
    - executor: chi esegue la chiamata, {"kind": ...} più i suoi dati:
      "catalog" (catalogId, config), "http" (method, url), "mcp" (server,
      toolName), "agent" (pipelineId, version).
    - credentials: i NOMI delle variabili d'ambiente con i segreti, mai i
      valori (al deploy diventano variabili del pacchetto).
    - source: da dove viene ("catalog", "openapi", "mcp", "manual", "agent").
"""
import re

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, Field, field_validator, model_validator

EFFECTS = ("read", "write", "irreversible")
EXECUTOR_KINDS = ("catalog", "http", "mcp", "agent")
SOURCES = ("catalog", "openapi", "mcp", "manual", "agent")
NAME = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{1,127}$")
EMPTY_PARAMETERS = {"type": "object", "properties": {}}


class ToolSpec(BaseModel):
    name: str
    description: str = Field(min_length=1, max_length=2000)
    parameters: dict = Field(default_factory=lambda: dict(EMPTY_PARAMETERS))
    result: dict | None = None
    effect: str = "read"
    executor: dict
    credentials: list[str] = Field(default_factory=list)
    source: str = "manual"

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not NAME.match(value):
            raise ValueError("il nome è in snake_case: minuscole, cifre e _, iniziale una lettera, 2-64 caratteri")
        return value

    @field_validator("description")
    @classmethod
    def _description(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("la descrizione non può essere vuota")
        return value.strip()

    @field_validator("parameters")
    @classmethod
    def _parameters(cls, value: dict) -> dict:
        _check_schema(value, "parameters")
        if value.get("type") != "object":
            raise ValueError('parameters deve essere uno schema di tipo "object"')
        return value

    @field_validator("result")
    @classmethod
    def _result(cls, value: dict | None) -> dict | None:
        if value is not None:
            _check_schema(value, "result")
        return value

    @field_validator("effect")
    @classmethod
    def _effect(cls, value: str) -> str:
        if value not in EFFECTS:
            raise ValueError(f"effect ammessi: {', '.join(EFFECTS)}")
        return value

    @field_validator("executor")
    @classmethod
    def _executor(cls, value: dict) -> dict:
        if value.get("kind") not in EXECUTOR_KINDS:
            raise ValueError(f"executor.kind ammessi: {', '.join(EXECUTOR_KINDS)}")
        return value

    @field_validator("credentials")
    @classmethod
    def _credentials(cls, value: list[str]) -> list[str]:
        bad = [name for name in value if not ENV_NAME.match(name)]
        if bad:
            raise ValueError(f"le credenziali sono nomi di variabili d'ambiente (es. CRM_API_KEY), non valori: {bad}")
        return list(dict.fromkeys(value))

    @field_validator("source")
    @classmethod
    def _source(cls, value: str) -> str:
        if value not in SOURCES:
            raise ValueError(f"source ammessi: {', '.join(SOURCES)}")
        return value

    @model_validator(mode="after")
    def _http_has_url(self) -> "ToolSpec":
        if self.executor["kind"] == "http" and not str(self.executor.get("url") or "").startswith(("http://", "https://")):
            raise ValueError("uno strumento http ha bisogno di executor.url (http:// o https://)")
        return self

    def as_function(self) -> dict:
        """Lo strumento nel formato "tools" delle API compatibili OpenAI e dei
        chat template (es. Qwen2.5): ciò che il modello vede."""
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _check_schema(schema: dict, field: str) -> None:
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"{field} non è un JSON Schema valido: {exc.message}") from exc


def snake_name(text: str) -> str:
    """Un nome di strumento valido da un identificativo qualsiasi (operationId,
    nome MCP): camelCase e separatori diventano _."""
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", text)
    snake = "_".join(re.findall(r"[a-z0-9]+", snake.lower()))[:64]
    if not snake or not snake[0].isalpha():
        snake = f"op_{snake}"[:64]
    return snake


def with_unique_name(tool: ToolSpec, names: set[str]) -> ToolSpec:
    """Lo strumento con un nome non ancora in names (aggiunge _2, _3...)."""
    name, number = tool.name, 2
    while name in names:
        name = f"{tool.name[:60]}_{number}"
        number += 1
    names.add(name)
    return tool.model_copy(update={"name": name})
