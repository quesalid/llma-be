"""
    Risposte generate dal teacher per gli strumenti che non si possono
    eseguire durante l'addestramento (piano, B3 e B4): API (OpenAPI, MCP,
    HTTP manuali o del catalogo) e altri agenti.

    - API: il teacher fa la parte del servizio, dalla descrizione dello
      strumento, dagli argomenti e dalle chiamate precedenti dello stesso
      scenario (così un ordine creato da una POST si ritrova nella GET
      successiva). Se lo strumento ha esempi reali di risposta
      (executor.examples), il teacher li segue. La risposta deve rispettare
      lo schema del risultato, se c'è: si riprova una volta, poi errore.
    - Agenti: il teacher risponde come l'agente, dal suo scopo, in testo.
    - Le risposte si salvano per (strumento, argomenti): la stessa chiamata
      dà la stessa risposta, e il teacher non si paga due volte.
"""
import json
from datetime import date

from jsonschema import Draft202012Validator

API_SYSTEM = (
    "Simuli un servizio informatico per addestrare un assistente AI. Rispondi solo con un oggetto JSON, senza testo "
    "prima o dopo."
)
AGENT_SYSTEM = "Fai la parte di un assistente AI specializzato, per addestrare un altro assistente che gli delega richieste."
MAX_HISTORY = 8


class GenerationError(RuntimeError):
    pass


def generated_api_response(teacher, tool: dict, arguments: dict, history: list[dict], context: str = "") -> object:
    """Il risultato (già decodificato) della chiamata simulata."""
    from lib.runners.judge import parse_verdict

    schema = tool.get("result")
    examples = (tool.get("executor") or {}).get("examples") or []
    prompt = (
        (f"Contesto: {context}\n\n" if context else "")
        + f"Servizio: {tool['name']} – {tool['description']}\n"
        + f"Chiamata: {json.dumps(arguments, ensure_ascii=False)}\n"
        + (f"Chiamate precedenti in questa sessione (la risposta deve essere coerente con queste):\n"
           + "\n".join(f"- {h['tool']}({json.dumps(h['arguments'], ensure_ascii=False)}) -> "
                       f"{json.dumps(h['result'], ensure_ascii=False)[:600]}" for h in history[-MAX_HISTORY:]) + "\n"
           if history else "")
        + (f"Esempi reali di risposta di questo servizio:\n"
           + "\n".join(json.dumps(e, ensure_ascii=False)[:1500] for e in examples[:3]) + "\n" if examples else "")
        + (f"Schema della risposta: {json.dumps(schema, ensure_ascii=False)}\n" if schema else "")
        + f"Data di oggi: {date.today().isoformat()}.\n"
        + "Scrivi la risposta che il servizio darebbe, con dati realistici; se la richiesta non ha risultati, una "
        "risposta vuota coerente. Rispondi con un JSON: {\"risposta\": ...}"
    )
    for _ in range(2):
        reply = teacher.chat([{"role": "user", "content": prompt}], system=API_SYSTEM, max_tokens=1500, json_mode=True)
        parsed = parse_verdict(reply) or {}
        if "risposta" not in parsed:
            continue
        result = parsed["risposta"]
        if schema is None or not list(Draft202012Validator(schema).iter_errors(result)):
            return result
    raise GenerationError("il servizio simulato non ha dato una risposta valida")


def generated_agent_answer(teacher, tool: dict, request: str, context: str = "") -> str:
    prompt = (
        (f"Contesto: {context}\n\n" if context else "")
        + f"Sei l'agente descritto così: {tool['description']}\n\nRichiesta ricevuta: {request}\n\n"
        "Rispondi come risponderebbe l'agente: concisa ma completa, con dati plausibili per il suo ambito. Se la "
        "richiesta non è del tuo ambito o mancano dati, dillo."
    )
    reply = teacher.chat([{"role": "user", "content": prompt}], system=AGENT_SYSTEM, max_tokens=800)
    if not str(reply or "").strip():
        raise GenerationError("l'agente simulato non ha risposto")
    return str(reply).strip()
