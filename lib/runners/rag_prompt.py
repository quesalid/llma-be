"""
    Il prompt con i brani recuperati dal RAG: lo stesso formato in
    addestramento (distillazione, esempi di astensione), in valutazione e
    nel server del pacchetto (che riceve CONTEXT_INSTRUCTION dal manifest).
    Addestrare e usare il modello con prompt diversi gli insegnerebbe un
    comportamento che poi non vede.
"""

# Il divieto esplicito di etichette serve: nel contesto i casi JSONL compaiono
# come "Domanda: … Risposta: …" e un modello piccolo, con brani eterogenei
# (casi + PDF), a volte ne ricopiava la struttura ("La risposta corretta è:
# Risposta: …"). Togliere le etichette dall'indice invece peggiorava
# l'accuratezza: aiutano a capire quale parte del contesto è la risposta.
# "Concisa ma completa": con "una frase breve" un modello addestrato a seguire
# l'istruzione ometteva passaggi delle procedure e nomi richiesti (accuratezza
# dall'88% al 77% sul benchmark esteso).
CONTEXT_INSTRUCTION = (
    "Rispondi direttamente alla domanda in modo conciso ma completo: includi tutti i dati che la domanda chiede "
    "(nomi, numeri, interni, scadenze) e, per una procedura, tutti i passaggi e le condizioni. Non ripetere la "
    'domanda e non usare etichette come "Risposta:". Usa le informazioni seguenti se sono pertinenti alla '
    "domanda; se non lo sono, ignorale. Se le informazioni non contengono la risposta, di' che non disponi di "
    "questa informazione, senza inventarla."
)
NO_CONTEXT = "(Nessuna informazione pertinente trovata.)"


def with_context(messages: list[dict], passages: list[str] | None) -> list[dict]:
    """La conversazione con i frammenti recuperati in un messaggio di sistema.
    passages None = sistema senza RAG; [] = RAG che non ha trovato nulla: le
    istruzioni servono comunque, perché il modello sappia di doversi astenere."""
    if passages is None:
        return messages
    context = "\n\n".join(f"[{i}] {passage}" for i, passage in enumerate(passages, start=1)) or NO_CONTEXT
    system = f"{CONTEXT_INSTRUCTION}\n\n{context}"
    if messages and messages[0]["role"] == "system":
        return [{"role": "system", "content": f"{messages[0]['content']}\n\n{system}"}, *messages[1:]]
    return [{"role": "system", "content": system}, *messages]
