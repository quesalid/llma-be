"""
    Istruzione di sistema e formato degli strumenti per l'agente, condivisi
    da addestramento (fase Tool use), valutazione e server del pacchetto:
    come rag_prompt per il contesto, il modello deve vedere sempre lo stesso
    testo con cui è stato addestrato. Il modulo non importa nulla da lib/:
    il Deployment lo copia nel pacchetto accanto a server.py.

    - TOOL_INSTRUCTION: quando usare gli strumenti (sempre per i dati
      dell'azienda) e quando no (saluti, richieste fuori dall'azienda),
      chiedere prima i dati mancanti, chiedere conferma prima di scrivere,
      gestire gli errori.
    - functions(tools): gli strumenti nel formato "function" del chat
      template; la descrizione dice l'effetto delle azioni non di lettura,
      perché il modello sappia quando chiedere conferma.
    - parse_tool_calls(text): le chiamate nel testo generato
      (<tool_call>{...}</tool_call>, formato Qwen2.5).
    - asks_user(text): l'assistente chiede un dato o una conferma.
"""
import json
import re

TOOL_INSTRUCTION = (
    "Puoi usare gli strumenti elencati. Usane uno quando serve per rispondere o per completare la richiesta, anche più "
    "volte o in sequenza. Per i dati dell'azienda (documenti, clienti, ordini, prodotti, procedure) usa sempre gli "
    "strumenti: non rispondere a memoria. Ma non usarli quando non servono: a saluti, ringraziamenti, domande su che "
    "cosa sai fare o richieste che non riguardano l'azienda rispondi direttamente. Se per completare la richiesta "
    "manca un dato che solo l'utente può darti, chiediglielo prima di chiamare qualsiasi strumento, invece di "
    "inventarlo o cercarlo. Prima di un'azione che modifica qualcosa o non si può annullare, riassumi che cosa farai "
    "e chiedi conferma. Se uno strumento restituisce un errore, spiegalo "
    "all'utente o riprova se ha senso. Se la richiesta va oltre ciò che puoi fare, dillo. Rispondi in modo conciso ma "
    "completo, usando i risultati degli strumenti senza inventare."
)

EFFECT_NOTES = {
    "write": " [Modifica dei dati: chiedi conferma prima di usarlo.]",
    "irreversible": " [Azione irreversibile: chiedi conferma esplicita prima di usarlo.]",
}

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def functions(tools: list[dict]) -> list[dict]:
    """Gli strumenti (ToolSpec come dict) nel formato "function"."""
    return [
        {"type": "function", "function": {
            "name": tool["name"],
            "description": tool["description"] + EFFECT_NOTES.get(tool.get("effect", "read"), ""),
            "parameters": tool["parameters"],
        }}
        for tool in tools
    ]


def system_message(extra: str = "") -> dict:
    return {"role": "system", "content": TOOL_INSTRUCTION + (f"\n\n{extra}" if extra else "")}


def parse_tool_calls(text: str) -> tuple[list[dict] | None, str]:
    """(chiamate, testo senza le chiamate). Una chiamata illeggibile
    compare come {"name": None}: conta come chiamata inventata."""
    blocks = TOOL_CALL.findall(text or "")
    if not blocks:
        return None, (text or "").strip()
    calls = []
    for block in blocks:
        try:
            data = json.loads(block)
            name, arguments = data.get("name"), data.get("arguments") or {}
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            calls.append({"name": name if isinstance(name, str) else None,
                          "arguments": arguments if isinstance(arguments, dict) else {}})
        except (ValueError, AttributeError):
            calls.append({"name": None, "arguments": {}})
    return calls, TOOL_CALL.sub("", text).strip()


def asks_user(text: str) -> bool:
    """L'assistente chiede un dato o una conferma all'utente."""
    tail = (text or "").strip().lower()[-300:]
    return tail.endswith("?") or "confermi" in tail or "vuoi che proceda" in tail
