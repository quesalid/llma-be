"""
    Strumenti da una specifica OpenAPI 3 (piano "Agente con strumenti", A3):
    ogni operazione diventa un ToolSpec con esecutore "http", che l'utente
    sceglie se tenere (anteprima, poi creazione).

    - Nome: operationId in snake_case, altrimenti metodo e percorso.
    - Descrizione: summary e description dell'operazione.
    - Parametri: quelli di percorso, query e header dell'operazione (e del
      percorso), più il corpo JSON (requestBody application/json) come
      proprietà "body"; i $ref locali (#/components/...) si risolvono.
    - Risultato: lo schema JSON della prima risposta di successo (200, 201,
      2XX, default) e i suoi esempi (executor.examples), che il simulatore
      segue per rispondere come il servizio vero (lib.tools.sim.generated).
    - Effetto: GET/HEAD/OPTIONS lettura, DELETE irreversibile, gli altri
      scrittura; l'utente può cambiarlo prima di creare lo strumento.
    - Esecutore: metodo, URL (server della specifica o quello indicato
      dall'utente + percorso con i {segnaposto}) e dove va ogni argomento
      (path, query, header, body).
    - Credenziali: se l'operazione richiede uno schema di sicurezza, il nome
      della variabile d'ambiente indicata dall'utente (credentials_env).
"""
import json

import yaml

from lib.tools.spec import ToolSpec, snake_name, with_unique_name

METHODS = ("get", "post", "put", "patch", "delete", "head", "options")
READ_METHODS = {"get", "head", "options"}
MAX_REF_DEPTH = 12
MAX_OPERATIONS = 200


class OpenApiError(ValueError):
    """Specifica illeggibile o non OpenAPI 3 (messaggio per l'utente)."""


def parse_spec(document: str | dict) -> dict:
    """La specifica da testo JSON o YAML (o già letta)."""
    if isinstance(document, dict):
        spec = document
    else:
        try:
            spec = json.loads(document)
        except ValueError:
            try:
                spec = yaml.safe_load(document)
            except yaml.YAMLError as exc:
                raise OpenApiError(f"La specifica non è JSON né YAML valido: {exc}") from exc
    if not isinstance(spec, dict) or not str(spec.get("openapi", "")).startswith("3"):
        raise OpenApiError("Serve una specifica OpenAPI 3 (campo \"openapi\": \"3.x\").")
    if not isinstance(spec.get("paths"), dict) or not spec["paths"]:
        raise OpenApiError("La specifica non ha operazioni (paths vuoto).")
    return spec


def tools_from_openapi(document: str | dict, base_url: str | None = None,
                       credentials_env: str | None = None) -> list[dict]:
    """[{"operation": "GET /ordini/{id}", "tool": ToolSpec come dict}] per
    ogni operazione; quelle che non diventano uno strumento valido hanno
    "error" al posto di "tool"."""
    spec = parse_spec(document)
    server = (base_url or _first_server(spec) or "").rstrip("/")
    if not server.startswith(("http://", "https://")):
        raise OpenApiError("Indica l'URL del servizio: la specifica non ha un server con URL assoluto.")
    global_security = spec.get("security")
    out, names = [], set()
    for path, item in spec["paths"].items():
        if not isinstance(item, dict):
            continue
        shared = item.get("parameters") or []
        for method in METHODS:
            operation = item.get(method)
            if not isinstance(operation, dict):
                continue
            label = f"{method.upper()} {path}"
            try:
                tool = _tool(spec, server, path, method, operation, shared,
                             credentials_env if operation.get("security", global_security) else None)
                tool = with_unique_name(tool, names)
                out.append({"operation": label, "tool": tool.model_dump()})
            except (ValueError, OpenApiError) as exc:
                out.append({"operation": label, "error": str(exc)})
            if len(out) >= MAX_OPERATIONS:
                return out
    return out


def _tool(spec: dict, server: str, path: str, method: str, operation: dict, shared: list,
          credentials_env: str | None) -> ToolSpec:
    properties, required, locations = {}, [], {}
    for raw in [*shared, *(operation.get("parameters") or [])]:
        parameter = _resolve(spec, raw)
        name, where = parameter.get("name"), parameter.get("in")
        if not name or where not in ("path", "query", "header"):
            continue  # i cookie non si passano
        schema = _resolve(spec, parameter.get("schema") or {"type": "string"})
        if parameter.get("description"):
            schema = {**schema, "description": parameter["description"]}
        properties[name], locations[name] = schema, where
        if parameter.get("required") or where == "path":
            required.append(name)
    body = ((_resolve(spec, operation.get("requestBody") or {}).get("content") or {}).get("application/json") or {})
    if body.get("schema"):
        properties["body"] = _resolve(spec, body["schema"])
        locations["body"] = "body"
        if (_resolve(spec, operation.get("requestBody") or {})).get("required"):
            required.append("body")
    description = " ".join(p.strip() for p in (operation.get("summary"), operation.get("description")) if p) \
        or f"{method.upper()} {path}"
    result, examples = _success_response(spec, operation)
    return ToolSpec(
        name=snake_name(operation.get("operationId") or f"{method}_{path}"),
        description=description[:2000],
        parameters={"type": "object", "properties": properties, **({"required": sorted(set(required))} if required else {})},
        effect="read" if method in READ_METHODS else "irreversible" if method == "delete" else "write",
        result=result,
        executor={"kind": "http", "method": method.upper(), "url": server + path, "parameterLocations": locations,
                  **({"examples": examples} if examples else {}),
                  **({"auth": {"type": "bearer", "env": credentials_env}} if credentials_env else {})},
        credentials=[credentials_env] if credentials_env else [],
        source="openapi",
    )


def _success_response(spec: dict, operation: dict) -> tuple[dict | None, list]:
    """(schema, esempi) del corpo JSON della prima risposta di successo."""
    responses = operation.get("responses") or {}
    for code in ("200", "201", "202", "2XX", "default"):
        # In YAML i codici senza virgolette diventano interi.
        raw = responses.get(code) or (responses.get(int(code)) if code.isdigit() else None)
        response = _resolve(spec, raw or {})
        content = (response or {}).get("content", {}).get("application/json") or {}
        if not content:
            continue
        examples = [content["example"]] if "example" in content else []
        examples += [e.get("value") for e in (content.get("examples") or {}).values() if isinstance(e, dict) and "value" in e]
        schema = content.get("schema")
        if schema and "example" in schema and not examples:
            examples = [schema["example"]]
        return schema, examples[:3]
    return None, []


def _resolve(spec: dict, node, depth: int = 0):
    """Il nodo con i $ref locali sostituiti dal loro contenuto (anche annidati)."""
    if depth > MAX_REF_DEPTH:
        return {}  # riferimenti circolari: si tronca
    if isinstance(node, dict):
        if isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/"):
                raise OpenApiError(f"Riferimento esterno non supportato: {ref}")
            target = spec
            for part in ref[2:].split("/"):
                target = target.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(target, dict) else None
            if target is None:
                raise OpenApiError(f"Riferimento non trovato: {ref}")
            return _resolve(spec, target, depth + 1)
        return {k: _resolve(spec, v, depth + 1) for k, v in node.items()}
    if isinstance(node, list):
        return [_resolve(spec, v, depth + 1) for v in node]
    return node


def _first_server(spec: dict) -> str | None:
    for server in spec.get("servers") or []:
        url = str((server or {}).get("url") or "")
        if url.startswith(("http://", "https://")):
            return url
    return None
