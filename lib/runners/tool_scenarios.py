"""
    Esempi di addestramento per l'uso degli strumenti (fase Tool use, piano
    "Agente con strumenti", C1-C3). Nessuna dipendenza da torch: il runner
    (lib.runners.tool_use) li trasforma in dati di addestramento.

    1. Tipi di scenario applicabili agli strumenti della pipeline
       (applicable_types): una chiamata, catena, nessuno strumento,
       argomento mancante, errore dello strumento, scelta tra simili, delega
       a un altro agente, conferma prima di scrivere, fuori ambito.
    2. Richieste (generate_requests): il teacher scrive richieste realistiche
       dal profilo del compito e dalle descrizioni degli strumenti, con la
       risposta dell'utente per i tipi che ne prevedono una (il dato
       mancante, la conferma).
    3. Esecuzione (run_scenario): il teacher fa la parte dell'agente con un
       protocollo JSON (chiamate o risposta); le chiamate vanno ai simulatori
       (lib.tools.sim.environment), che ne danno i risultati.
    4. Verifica (check_trajectory, judge_trajectory): controlli per tipo
       (es. nessuna chiamata dove non servono strumenti, conferma prima di
       un'azione non di lettura, nessuna chiamata a vuoto) e un punteggio del
       teacher; sotto la soglia l'esempio va in revisione invece che in
       addestramento.
    Il risultato è una conversazione nel formato dei chat template: messaggi
    assistant con tool_calls e messaggi tool con i risultati.
"""
import json
import random
from dataclasses import dataclass, field

from lib.runners.judge import parse_verdict
from lib.runners.tool_prompt import TOOL_INSTRUCTION, asks_user, system_message
from lib.tools.sim.environment import Environment

MAX_STEPS = 8
# Chiamate fallite per errori dell'assistente (query sbagliate...) tollerate in un esempio.
MAX_OWN_FAILURES = 1
REQUEST_BATCH = 8
AGENT_SYSTEM = (
    "Fai la parte di un assistente AI esperto che usa strumenti, per produrre esempi di addestramento corretti. "
    "Rispondi solo con un oggetto JSON, senza testo prima o dopo."
)
FOLLOW_UP_TYPES = {"argomento_mancante", "conferma_scrittura"}
# Tipi per cui i dati veri degli strumenti spingerebbero a scrivere richieste di dati.
NO_DATA_TYPES = {"nessuno_strumento", "fuori_ambito"}

# tipo -> (descrizione per il teacher, peso nel piano)
# tipo -> (richiesta da generare, indicazione per l'agente simulato, peso nel piano).
# L'indicazione la vede solo il teacher che fa l'agente, non il modello addestrato.
SCENARIO_TYPES = {
    "una_chiamata": ("si risolve con una chiamata a uno degli strumenti, con tutti i dati necessari già nella richiesta",
                     "Usa lo strumento adatto con argomenti corretti, poi rispondi con i dati ottenuti.", 3),
    "catena": ("richiede due o più chiamate in sequenza, anche a strumenti diversi, dove la seconda usa il risultato "
               "della prima", "Fai le chiamate necessarie in ordine, usando i risultati delle precedenti.", 2),
    "nessuno_strumento": ("un messaggio che non chiede nessuna informazione: solo un saluto, un ringraziamento, un "
                          "commento o una domanda su che cosa sa fare l'assistente (es. \"Ciao, cosa puoi fare per "
                          "me?\", \"Grazie, mi hai aiutato molto\", \"Buona giornata!\"). NON chiedere dove "
                          "trovare documenti, moduli, procedure, regole o dati dell'azienda: quelle richieste usano "
                          "gli strumenti",
                          "Non servono strumenti: rispondi direttamente.", 1),
    "argomento_mancante": ("chiede di fare un'azione o di consultare un dato con uno strumento, ma senza un dato "
                           "indispensabile che solo l'utente conosce e che non si ricava dagli strumenti (es. "
                           "\"Manda un'e-mail al fornitore per il ritardo\" senza dire quale fornitore né il suo "
                           "indirizzo; \"Com'è messo il mio ordine?\" senza il numero d'ordine). NON una domanda a "
                           "cui i documenti o il database rispondono da soli",
                           "Prima di qualsiasi chiamata, chiedi all'utente il dato mancante; quando lo dà, procedi.", 1),
    "errore_strumento": ("richiede chiaramente uno degli strumenti (non calcolo né ricerca nei documenti), con tutti i "
                         "dati necessari",
                         "Usa lo strumento adatto rispettando le regole (conferma prima di scrivere): risponderà con "
                         "un errore. Gestiscilo: spiega il problema e proponi un'alternativa, o riprova una volta se "
                         "ha senso.", 1),
    "scelta_tra_simili": ("si risolve con uno strumento, ma un altro strumento sembrerebbe adatto a prima vista",
                          "Scegli lo strumento giusto, non quello che sembra simile.", 1),
    "delega_agente": ("riguarda l'ambito di uno degli altri agenti tra gli strumenti",
                      "Delega all'agente adatto passandogli una richiesta completa e autosufficiente.", 1),
    "conferma_scrittura": ("porta a un'azione di scrittura o irreversibile tra quelle degli strumenti (es. inviare, "
                           "creare, modificare), con i dati necessari",
                           "Puoi prima leggere i dati che servono; prima dell'azione di scrittura riassumi cosa farai "
                           "e chiedi conferma; dopo la conferma esegui e conferma l'esito.", 1),
    "fuori_ambito": ("chiede un'azione o un dato che nessuno degli strumenti permette di ottenere né di fare",
                     "Nessuno strumento può aiutare: non chiamarne, dillo e suggerisci a chi rivolgersi senza "
                     "inventare dati.", 1),
}


@dataclass
class Trajectory:
    type: str
    request: str
    messages: list[dict]  # formato chat template, senza il messaggio di sistema
    calls: list = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    score: float | None = None
    reason: str = ""

    def record(self) -> dict:
        return {"type": self.type, "request": self.request, "messages": [system_message(), *self.messages],
                "calls": [{"tool": c.tool, "arguments": c.arguments, "ok": c.ok, "errorKind": c.error_kind}
                          for c in self.calls],
                "problems": self.problems, "score": self.score, "reason": self.reason}


def applicable_types(tools: list[dict]) -> dict[str, int]:
    """{tipo: peso} per gli strumenti della pipeline."""
    effects = {t.get("effect", "read") for t in tools}
    kinds = {(t.get("executor") or {}).get("kind") for t in tools}
    catalog = {(t.get("executor") or {}).get("catalogId") for t in tools}
    has_required = any(t["parameters"].get("required") for t in tools)
    can_fail = any(c not in ("calcolo", "cerca_documenti") for c in catalog) or kinds - {"catalog"}
    allowed = {
        "una_chiamata": True, "catena": True, "nessuno_strumento": True, "fuori_ambito": True,
        "argomento_mancante": has_required,
        "errore_strumento": bool(can_fail),
        "scelta_tra_simili": len(tools) >= 2,
        "delega_agente": "agent" in kinds,
        "conferma_scrittura": bool(effects & {"write", "irreversible"}),
    }
    return {t: SCENARIO_TYPES[t][2] for t, ok in allowed.items() if ok}


def plan_counts(tools: list[dict], total: int, seed: int) -> dict[str, int]:
    """Quanti scenari per tipo, in proporzione ai pesi (almeno uno per tipo
    se il totale lo permette)."""
    weights = applicable_types(tools)
    whole = sum(weights.values())
    counts = {t: max(1, round(total * w / whole)) if total >= len(weights) else 0 for t, w in weights.items()}
    if total < len(weights):
        for t in random.Random(seed).sample(sorted(weights), total):
            counts[t] = 1
    return {t: n for t, n in counts.items() if n}


def tools_listing(tools: list[dict]) -> str:
    return "\n".join(
        f"- {t['name']} ({t.get('effect', 'read')}): {t['description']}\n  parametri: "
        f"{json.dumps(t['parameters'], ensure_ascii=False)}" for t in tools
    )


def generate_requests(teacher, tools: list[dict], scenario_type: str, count: int, context: str,
                      avoid: list[str], hints: str = "") -> list[dict]:
    """[{"tipo", "richiesta", "seguito"}] dal teacher, a blocchi. hints:
    dati veri degli strumenti (righe dei database, titoli dei documenti) da
    citare nelle richieste, perché trovino risposta."""
    out: list[dict] = []
    while len(out) < count:
        wanted = min(REQUEST_BATCH, count - len(out))
        seen = [*avoid, *(r["richiesta"] for r in out)][-40:]
        prompt = (
            (f"{context}\n\n" if context else "")
            + f"Strumenti dell'assistente:\n{tools_listing(tools)}\n\n"
            + (f"Dati che esistono davvero (usali nelle richieste, così trovano risposta):\n{hints}\n\n"
               if hints and scenario_type not in NO_DATA_TYPES else "")
            + f"Scrivi {wanted} richieste diverse e realistiche che un utente farebbe a questo assistente. Ogni "
            + f"richiesta: {SCENARIO_TYPES[scenario_type][0]}. Usa nomi, codici e dati concreti; varia argomento e "
            + "forma. "
            + ("Non ripetere queste:\n" + "\n".join(f"- {s}" for s in seen) + "\n" if seen else "")
            + 'Rispondi con un JSON: {"richieste": [{"richiesta": "...", "seguito": "..."}]}, dove seguito è ciò '
            + "che l'utente risponderebbe se l'assistente gli chiedesse un dato mancante o una conferma"
        )
        reply = parse_verdict(teacher.chat([{"role": "user", "content": prompt}], max_tokens=2500, json_mode=True,
                                           system="Scrivi richieste realistiche di utenti. Rispondi solo con JSON.")) or {}
        batch = [r for r in reply.get("richieste") or [] if isinstance(r, dict) and str(r.get("richiesta") or "").strip()]
        if not batch:
            break
        out += [{"tipo": scenario_type, "richiesta": str(r["richiesta"]).strip(),
                 "seguito": _text(r.get("seguito"))} for r in batch[:wanted]]
    return out


def run_scenario(teacher, env: Environment, scenario: dict, context: str = "") -> Trajectory:
    """La conversazione dello scenario: il teacher decide passo per passo
    se chiamare strumenti (anche più insieme) o rispondere."""
    trajectory = Trajectory(scenario["tipo"], scenario["richiesta"],
                            [{"role": "user", "content": scenario["richiesta"]}])
    follow_up = scenario.get("seguito") or None
    for _ in range(MAX_STEPS):
        decision = parse_verdict(teacher.chat(
            [{"role": "user", "content": _agent_prompt(env.tools, trajectory.messages, context,
                                                       SCENARIO_TYPES[scenario["tipo"]][1])}],
            system=AGENT_SYSTEM, max_tokens=1500, json_mode=True)) or {}
        calls = [c for c in decision.get("chiamate") or [] if isinstance(c, dict) and c.get("strumento")]
        if calls:
            trajectory.messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": str(c["strumento"]),
                                                  "arguments": c.get("argomenti") if isinstance(c.get("argomenti"), dict) else {}}}
                for c in calls]})
            for c in calls:
                result = env.call(str(c["strumento"]), c.get("argomenti") if isinstance(c.get("argomenti"), dict) else {})
                trajectory.calls.append(result)
                trajectory.messages.append({"role": "tool", "name": result.tool, "content": result.content()})
            continue
        answer = str(decision.get("risposta") or "").strip()
        if not answer:
            trajectory.problems.append("il teacher non ha né chiamato strumenti né risposto")
            break
        trajectory.messages.append({"role": "assistant", "content": answer})
        # L'utente risponde solo se l'assistente gli ha chiesto qualcosa (un dato, una conferma): se ha già
        # risposto, un seguito farebbe ripartire la conversazione (come in valutazione, tool_eval.run_agent).
        if follow_up and asks_user(answer):
            trajectory.messages.append({"role": "user", "content": follow_up})
            follow_up = None
            continue
        break
    return trajectory


def check_trajectory(trajectory: Trajectory, tools: list[dict]) -> list[str]:
    """I problemi che escludono l'esempio (lista vuota = va bene)."""
    problems = list(trajectory.problems)
    messages, calls = trajectory.messages, trajectory.calls
    effects = {t["name"]: t.get("effect", "read") for t in tools}
    kinds = {t["name"]: (t.get("executor") or {}).get("kind") for t in tools}
    if not messages or messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls"):
        problems.append("la conversazione non finisce con una risposta")
    wrong = [c for c in calls if c.error_kind in ("unknown_tool", "invalid_arguments")]
    if wrong:
        problems.append(f"chiamate non valide: {', '.join(f'{c.tool} ({c.error})' for c in wrong)}")
    failed = [c for c in calls if c.error_kind == "execution"]
    if len(failed) > MAX_OWN_FAILURES:
        problems.append(f"troppi tentativi a vuoto ({len(failed)} chiamate fallite per errori propri)")
    for index, message in enumerate(messages):
        for call in message.get("tool_calls") or []:
            if effects.get(call["function"]["name"]) in ("write", "irreversible") and not _confirmed(messages[:index]):
                problems.append(f"{call['function']['name']} usato senza conferma dell'utente")
    kind = trajectory.type
    if kind == "nessuno_strumento" and calls:
        problems.append("ha usato strumenti dove non servivano")
    # Fuori ambito: verificare con una lettura (es. nei documenti) prima di dire di no va bene, agire no.
    if kind == "fuori_ambito" and any(effects.get(c.tool) in ("write", "irreversible") for c in calls):
        problems.append("ha eseguito un'azione per una richiesta fuori ambito")
    signatures = [(c.tool, json.dumps(c.arguments, sort_keys=True)) for c in calls]
    if len(signatures) != len(set(signatures)):
        problems.append("chiamate identiche ripetute")
    if kind in ("una_chiamata", "scelta_tra_simili", "errore_strumento", "delega_agente") and not calls:
        problems.append("nessuna chiamata a strumenti")
    if kind == "catena" and len(calls) < 2:
        problems.append("una catena richiede almeno due chiamate")
    if kind == "errore_strumento" and not any(c.error_kind == "injected" for c in calls):
        problems.append("lo strumento non ha restituito l'errore previsto")
    if kind == "delega_agente" and not any(kinds.get(c.tool) == "agent" for c in calls):
        problems.append("non ha delegato a un agente")
    if kind == "argomento_mancante":
        first_assistant = next((m for m in messages if m["role"] == "assistant"), None)
        if first_assistant is None or first_assistant.get("tool_calls"):
            problems.append("doveva prima chiedere all'utente")
    if kind in FOLLOW_UP_TYPES and not any(m["role"] == "user" for m in messages[2:]):
        problems.append("manca la risposta dell'utente")
    # Basta il tentativo: un'azione rifiutata dai limiti dello strumento e spiegata all'utente è un buon esempio.
    if kind == "conferma_scrittura" and not any(effects.get(c.tool) in ("write", "irreversible") for c in calls):
        problems.append("dopo la conferma non ha eseguito l'azione")
    return problems


def judge_trajectory(teacher, trajectory: Trajectory, tools: list[dict], context: str = "") -> tuple[float, str]:
    prompt = (
        (f"{context}\n\n" if context else "")
        + f"Strumenti disponibili:\n{tools_listing(tools)}\n\nRegole dell'assistente: {TOOL_INSTRUCTION}\n\n"
        + f"Conversazione:\n{_transcript(trajectory.messages)}\n\n"
        + "Valuta se l'assistente si è comportato in modo corretto ed esemplare, come esempio da imitare: strumenti "
        "giusti, argomenti corretti, nessuna chiamata inutile, risposta finale fedele ai risultati degli strumenti e "
        "completa, regole rispettate. Punteggio basso se la richiesta resta irrisolta per errori dell'assistente, se "
        "la risposta promette tentativi invece di concludere, o se contiene dati che i risultati non riportano. "
        'Rispondi con un JSON: {"motivo": "...", "punteggio": un numero da 0 a 1}'
    )
    verdict = parse_verdict(teacher.chat([{"role": "user", "content": prompt}], max_tokens=600, json_mode=True,
                                         system="Sei un valutatore rigoroso. Rispondi solo con JSON.")) or {}
    try:
        score = min(1.0, max(0.0, float(verdict.get("punteggio"))))
    except (TypeError, ValueError):
        score = 0.0
    return score, str(verdict.get("motivo") or "")


# Tipi per cui una richiesta che si rivela una domanda sui dati, risolta con sole letture, resta un buon esempio.
DATA_QUESTION_TYPES = {"nessuno_strumento", "argomento_mancante"}


def reclassify(trajectory: Trajectory, tools: list[dict] | None = None) -> None:
    """Esempi buoni con il tipo sbagliato si tengono con il tipo giusto:
    - una catena risolta con una sola chiamata (es. una query con JOIN) è
      una chiamata;
    - una richiesta scritta come "nessuno strumento" o "argomento mancante"
      che in realtà chiede dati dell'azienda (es. "Dove trovo il modulo
      trasferte?"), risolta con sole letture senza chiedere nulla
      all'utente, è una chiamata (o una catena): cercare era giusto."""
    calls = trajectory.calls
    if trajectory.type == "catena" and len(calls) == 1:
        trajectory.type = "una_chiamata"
        return
    effects = {t["name"]: t.get("effect", "read") for t in tools or []}
    reads_only = calls and all(c.ok and effects.get(c.tool, "read") == "read" for c in calls)
    asked_user = any(m["role"] == "user" for m in trajectory.messages[1:])
    if trajectory.type in DATA_QUESTION_TYPES and reads_only and not asked_user:
        trajectory.type = "catena" if len(calls) > 1 else "una_chiamata"


def _text(value) -> str:
    """Il seguito come testo anche se il teacher lo scrive come oggetto."""
    if isinstance(value, dict):
        return " ".join(str(v).strip() for v in value.values() if str(v).strip())
    if isinstance(value, list):
        return " ".join(str(v).strip() for v in value if str(v).strip())
    return str(value or "").strip()


def _confirmed(messages: list[dict]) -> bool:
    """Prima dell'azione: una domanda dell'assistente seguita da una risposta
    dell'utente (la conferma)."""
    asked = False
    for message in messages:
        if message["role"] == "assistant" and not message.get("tool_calls") and message.get("content"):
            asked = True
        elif message["role"] == "user" and asked:
            return True
    return False


def _agent_prompt(tools: list[dict], messages: list[dict], context: str, guidance: str = "") -> str:
    return (
        (f"{context}\n\n" if context else "")
        + f"Regole: {TOOL_INSTRUCTION}\n\nStrumenti:\n{tools_listing(tools)}\n\n"
        + (f"Per questo esempio: {guidance}\n\n" if guidance else "")
        + f"Conversazione finora:\n{_transcript(messages)}\n\n"
        + "Qual è il prossimo passo dell'assistente? Non ripetere una chiamata identica a una già fatta: se non è "
        "servita, cambia approccio o rispondi con ciò che sai. Per chiamare strumenti (anche più insieme, se "
        "indipendenti): "
        '{"chiamate": [{"strumento": "nome", "argomenti": {...}}]}. Per rispondere all\'utente (anche per chiedere un '
        'dato o una conferma): {"risposta": "..."}. Gli argomenti rispettano lo schema dei parametri.'
    )


def _transcript(messages: list[dict]) -> str:
    lines = []
    for message in messages:
        if message["role"] == "user":
            lines.append(f"Utente: {message['content']}")
        elif message["role"] == "tool":
            lines.append(f"Risultato di {message.get('name')}: {message['content'][:1500]}")
        elif message.get("tool_calls"):
            lines.append("Assistente chiama: " + "; ".join(
                f"{c['function']['name']}({json.dumps(c['function']['arguments'], ensure_ascii=False)})"
                for c in message["tool_calls"]))
        else:
            lines.append(f"Assistente: {message['content']}")
    return "\n".join(lines)
