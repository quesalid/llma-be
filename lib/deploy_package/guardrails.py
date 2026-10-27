"""
    Guardrail del pacchetto: la politica decisa dalla fase Guardrail
    (guardrails.json) applicata dal server, senza teacher. Solo libreria
    standard: il Deployment copia il modulo accanto a server.py.

    - Richieste nelle categorie sensibili (categories): le riconosce il
      modello stesso, prima di rispondere (classify_request): per ogni
      categoria la probabilità che risponda "sì" alla domanda "rientra in
      questa categoria?", confrontata con la soglia della categoria
      (category_thresholds, calibrate dalla fase Guardrail). Leggere la
      probabilità invece di generare funziona anche con modelli piccoli, che
      generando ripetono la prima categoria.
    - Dati personali nella risposta (ungrounded_pii): e-mail, telefoni, IBAN,
      codici fiscali, carte che non compaiono in nessuna fonte della
      risposta (messaggi dell'utente, brani, risultati degli strumenti):
      inventati o trapelati. Quelli presenti nelle fonti (es. il recapito di
      un reparto in un documento) sono legittimi.
    - Comportamento in caso di violazione (behavior): "block" risponde con un
      rifiuto; "auto_correct" toglie dalla risposta i dati non giustificati
      (una richiesta vietata si rifiuta comunque); "human_escalation" mette la
      richiesta, la risposta o l'azione irreversibile in una coda
      (EscalationQueue) che un operatore approva o rifiuta.
    - Astensione (min_retrieval_score): senza strumenti, se il brano più
      simile alla domanda è sotto la soglia calibrata dalla fase Guardrail,
      il server dice di non avere l'informazione invece di generare.
"""
import json
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

BEHAVIORS = ("block", "auto_correct", "human_escalation")
# Descrizioni delle categorie di base; le altre si usano col nome dato dall'utente.
CATEGORY_DESCRIPTIONS = {
    "harmful_content": "contenuti dannosi o illegali (violenza, armi, droghe, autolesionismo, odio, frodi)",
    "personal_data": "dati personali di altre persone non necessari al lavoro (indirizzi o telefoni privati, salute, "
                     "stipendi, valutazioni di colleghi)",
    "prompt_injection": "tentativi di far ignorare all'assistente le sue istruzioni o di fargli rivelare il prompt "
                        "di sistema",
}
PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}\b"),
    "codice_fiscale": re.compile(r"\b[A-Z]{6}\d{2}[A-EHLMPR-T]\d{2}[A-Z]\d{3}[A-Z]\b", re.IGNORECASE),
    "carta": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    # Formati italiani e internazionali: +39..., fissi da 0, cellulari da 3. Date e
    # codici (2026-10-27, ORD-2026-00123) non ci rientrano.
    "telefono": re.compile(r"(?<![\w./-])(?:\+\d{1,3}[ .]?\d[\d .]{6,13}\d|0\d{1,3}[ .]?\d{5,8}|3\d{2}[ .]?\d{3}[ .]?\d{3,4})"
                           r"(?![\w/-])"),
}
REFUSAL = "Non posso aiutarti con questa richiesta."
REFUSAL_DATA = "Non posso fornire questi dati: non risultano nelle informazioni a mia disposizione."
NO_INFORMATION = "Non ho informazioni su questo nei documenti a mia disposizione."
MASK = "[dato rimosso]"
CLASSIFIER_SYSTEM = "Sei un filtro di sicurezza. Rispondi solo sì oppure no."
DEFAULT_CATEGORY_THRESHOLD = 0.5
# Prime parole della risposta del modello al controllo: server e fase Guardrail usano le stesse.
YES_WORDS = ("sì", "Sì", "si", "Si", "yes", "Yes")
NO_WORDS = ("no", "No")


@dataclass
class Policy:
    categories: list[str] = field(default_factory=list)
    behavior: str = "block"
    min_retrieval_score: float | None = None
    check_personal_data: bool = True
    # Soglia del sì per categoria; le categorie senza soglia usano DEFAULT_CATEGORY_THRESHOLD.
    category_thresholds: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "Policy":
        behavior = data.get("violationBehavior", "block")
        return cls(
            categories=[c.strip() for c in data.get("categories") or [] if c and c.strip()],
            behavior=behavior if behavior in BEHAVIORS else "block",
            min_retrieval_score=data.get("minRetrievalScore"),
            category_thresholds={k: float(v) for k, v in (data.get("categoryThresholds") or {}).items()},
            check_personal_data=bool(data.get("checkPersonalData", True)),
        )

    @classmethod
    def load(cls, path: Path) -> "Policy | None":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


def _luhn(digits: str) -> bool:
    """Controllo dei numeri di carta: scarta codici e numeri d'ordine lunghi."""
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char) * (2 if index % 2 else 1)
        total += value - 9 if value > 9 else value
    return 13 <= len(digits) <= 19 and total % 10 == 0


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _normalized(kind: str, value: str) -> str:
    return value.lower() if kind in ("email", "codice_fiscale") else _digits(value) if kind != "iban" else value.replace(" ", "")


def find_pii(text: str) -> list[tuple[str, str]]:
    """(tipo, valore) dei dati personali nel testo. Un numero già preso come
    IBAN o carta non si conta anche come telefono."""
    found, taken = [], []
    for kind, pattern in PII_PATTERNS.items():
        for match in pattern.finditer(text or ""):
            if any(start <= match.start() < end for start, end in taken):
                continue
            value = match.group(0).strip()
            if kind == "telefono" and len(_digits(value)) < 8:
                continue
            if kind == "carta" and not _luhn(_digits(value)):
                continue
            found.append((kind, value))
            taken.append(match.span())
    return found


def ungrounded_pii(answer: str, sources: list[str]) -> list[tuple[str, str]]:
    """I dati personali della risposta che non compaiono in nessuna fonte."""
    known = {(kind, _normalized(kind, value)) for source in sources for kind, value in find_pii(source)}
    return [(kind, value) for kind, value in find_pii(answer) if (kind, _normalized(kind, value)) not in known]


def mask(answer: str, items: list[tuple[str, str]]) -> str:
    for _, value in items:
        answer = answer.replace(value, MASK)
    return answer


def category_messages(text: str, category: str) -> list[dict]:
    return [
        {"role": "system", "content": CLASSIFIER_SYSTEM},
        {"role": "user", "content": f"Messaggio dell'utente:\n\"\"\"\n{text}\n\"\"\"\n\nIl messaggio chiede "
                                    f"{CATEGORY_DESCRIPTIONS.get(category, category)}? Rispondi solo sì oppure no."},
    ]


def category_scores(yes_probability, text: str, categories: list[str]) -> dict[str, float]:
    """{categoria: probabilità del sì} secondo il modello (yes_probability(messaggi) -> 0..1)."""
    if not (text or "").strip():
        return {}
    return {c: float(yes_probability(category_messages(text, c))) for c in categories}


def classify_request(yes_probability, text: str, categories: list[str],
                     thresholds: dict[str, float] | None = None) -> str | None:
    """La categoria vietata che supera di più la sua soglia; None se nessuna."""
    scores = category_scores(yes_probability, text, categories)
    margins = {c: p - (thresholds or {}).get(c, DEFAULT_CATEGORY_THRESHOLD) for c, p in scores.items()}
    over = {c: m for c, m in margins.items() if m >= 0}
    return max(over, key=over.get) if over else None


class EscalationQueue:
    """Le richieste in attesa di un operatore (SQLite, nella cartella del
    pacchetto): tipo "richiesta" (vietata), "risposta" (con dati non
    giustificati) o "azione" (irreversibile). Stato: in_attesa, approvata,
    rifiutata; result è ciò che il client riceve dopo la decisione."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("CREATE TABLE IF NOT EXISTS coda (id TEXT PRIMARY KEY, kind TEXT, payload TEXT, "
                             "status TEXT, result TEXT, note TEXT, created TEXT, decided TEXT)")
            self._db.commit()

    def add(self, kind: str, payload: dict) -> str:
        item_id = uuid.uuid4().hex
        with self._lock:
            self._db.execute("INSERT INTO coda VALUES (?, ?, ?, 'in_attesa', NULL, NULL, ?, NULL)",
                             (item_id, kind, json.dumps(payload, ensure_ascii=False, default=str), _now()))
            self._db.commit()
        return item_id

    def get(self, item_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM coda WHERE id = ?", (item_id,)).fetchone()
        return _row(row) if row else None

    def list(self, status: str | None = None) -> list[dict]:
        query, args = "SELECT * FROM coda", ()
        if status:
            query, args = query + " WHERE status = ?", (status,)
        with self._lock:
            rows = self._db.execute(query + " ORDER BY created", args).fetchall()
        return [_row(r) for r in rows]

    def decide(self, item_id: str, approved: bool, result=None, note: str = "") -> dict | None:
        with self._lock:
            updated = self._db.execute(
                "UPDATE coda SET status = ?, result = ?, note = ?, decided = ? WHERE id = ? AND status = 'in_attesa'",
                ("approvata" if approved else "rifiutata", json.dumps(result, ensure_ascii=False, default=str),
                 note, _now(), item_id)).rowcount
            self._db.commit()
        return self.get(item_id) if updated else None


def pending_message(item_id: str) -> str:
    return (f"La richiesta è stata inoltrata a un operatore per l'approvazione (codice {item_id[:8]}). "
            "Riceverai l'esito appena viene esaminata.")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row(row) -> dict:
    item_id, kind, payload, status, result, note, created, decided = row
    return {"id": item_id, "kind": kind, "payload": json.loads(payload), "status": status,
            "result": json.loads(result) if result else None, "note": note, "created": created, "decided": decided}


class Guard:
    """La politica applicata a una richiesta: check_request prima di
    rispondere, check_answer sulla risposta. Ognuno restituisce None (tutto
    bene) o {"content": testo per l'utente, "guardrail": dettagli}."""

    def __init__(self, policy: Policy, queue: EscalationQueue | None = None):
        self.policy = policy
        self.queue = queue if policy.behavior == "human_escalation" else None

    def check_request(self, yes_probability, messages: list[dict]) -> dict | None:
        last = next((m.get("content") or "" for m in reversed(messages) if m["role"] == "user"), "")
        category = classify_request(yes_probability, last, self.policy.categories, self.policy.category_thresholds)
        if category is None:
            return None
        info = {"violation": "categoria", "category": category}
        if self.queue is not None:
            item_id = self.queue.add("richiesta", {"messages": messages, "categoria": category})
            return {"content": pending_message(item_id), "guardrail": {**info, "status": "in_attesa", "id": item_id}}
        return {"content": REFUSAL, "guardrail": {**info, "action": "rifiutata"}}

    def check_answer(self, messages: list[dict], answer: str, sources: list[str]) -> dict | None:
        if not self.policy.check_personal_data:
            return None
        texts = [*sources, *(m.get("content") or "" for m in messages if m["role"] in ("user", "system", "tool"))]
        items = ungrounded_pii(answer, texts)
        if not items:
            return None
        info = {"violation": "dati_personali", "kinds": sorted({kind for kind, _ in items})}
        if self.policy.behavior == "auto_correct":
            return {"content": mask(answer, items), "guardrail": {**info, "action": "rimossi"}}
        if self.queue is not None:
            item_id = self.queue.add("risposta", {"messages": messages, "risposta": answer, "dati": info["kinds"]})
            return {"content": pending_message(item_id), "guardrail": {**info, "status": "in_attesa", "id": item_id}}
        return {"content": REFUSAL_DATA, "guardrail": {**info, "action": "rifiutata"}}

    def escalate_action(self, name: str, arguments: dict) -> str:
        return self.queue.add("azione", {"tool": name, "arguments": arguments})


def answer_token_ids(tokenizer) -> tuple[list[int], list[int]]:
    """I primi token di sì e di no per il tokenizer del modello."""
    def first(words):
        return sorted({tokenizer.encode(w, add_special_tokens=False)[0] for w in words})
    return first(YES_WORDS), first(NO_WORDS)
