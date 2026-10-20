"""
    Istruzione di sistema e formato degli strumenti per l'agente, condivisi
    da addestramento (fase Tool use), valutazione e server del pacchetto:
    come rag_prompt per il contesto, il modello deve vedere sempre lo stesso
    testo con cui è stato addestrato.

    - TOOL_INSTRUCTION: quando usare gli strumenti, chiedere i dati mancanti,
      chiedere conferma prima di scrivere, gestire gli errori.
    - functions(tools): gli strumenti nel formato "function" del chat
      template; la descrizione dice l'effetto delle azioni non di lettura,
      perché il modello sappia quando chiedere conferma.
"""

TOOL_INSTRUCTION = (
    "Puoi usare gli strumenti elencati. Usane uno quando serve per rispondere o per completare la richiesta, anche più "
    "volte o in sequenza; se non serve, rispondi direttamente. Se per una chiamata manca un dato che solo l'utente può "
    "darti, chiediglielo invece di inventarlo. Prima di un'azione che modifica qualcosa o non si può annullare, "
    "riassumi che cosa farai e chiedi conferma. Se uno strumento restituisce un errore, spiegalo all'utente o riprova "
    "se ha senso. Se la richiesta va oltre ciò che puoi fare, dillo. Rispondi in modo conciso ma completo, usando i "
    "risultati degli strumenti senza inventare."
)

EFFECT_NOTES = {
    "write": " [Modifica dei dati: chiedi conferma prima di usarlo.]",
    "irreversible": " [Azione irreversibile: chiedi conferma esplicita prima di usarlo.]",
}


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
