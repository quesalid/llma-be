"""
    Il teacher come giudice della fase Valutazione (lib.runners.evaluate).

    - grade(): un voto per risposta, in una sola chiamata: corretta rispetto
      alla risposta attesa, fedele ai brani recuperati (ogni affermazione vi
      è supportata), astensione ("non dispongo di questa informazione").
    - compare(): quale di due risposte è migliore, chiesto nei due ordini
      perché i giudici LLM tendono a preferire una posizione: 1 = vince la
      prima, 0 = la seconda, 0.5 = pareggio o verdetti discordi.
    - unanswerable_questions(): domande plausibili nello stesso ambito del
      benchmark ma senza risposta nel corpus, per misurare l'astensione;
      answerable() le verifica sui brani recuperati.

    Budget: quando la spesa stimata raggiunge il budget della pipeline il
    giudice si ferma e i metodi rispondono None; chi chiama ripiega sul
    punteggio senza giudice o salta la misura.
"""
import json
import re
from dataclasses import dataclass

from lib.teacher import TeacherClient

JUDGE_SYSTEM = (
    "Sei un valutatore rigoroso e imparziale delle risposte di un assistente che risponde usando una "
    "documentazione. "
    "Rispondi soltanto con un oggetto JSON, senza testo prima o dopo."
)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


@dataclass
class Grade:
    correct: bool | None  # None: domanda senza risposta attesa
    faithful: bool | None  # None: nessun brano recuperato
    abstained: bool
    reason: str = ""


class Judge:
    def __init__(self, teacher: TeacherClient, budget_eur: float | None = None):
        self.teacher = teacher
        self.budget_eur = budget_eur
        self.unreadable_replies = 0

    @property
    def spent_eur(self) -> float:
        return self.teacher.usage.cost_eur(self.teacher.option)

    @property
    def exhausted(self) -> bool:
        return self.budget_eur is not None and self.spent_eur >= self.budget_eur

    def grade(self, question: str, answer: str, expected: str | None, passages: list[str] | None) -> Grade | None:
        """expected None = domanda senza risposta nel corpus: corretta è solo
        l'astensione. passages None = sistema senza RAG: niente fedeltà."""
        parts = [f"Domanda: {question}"]
        if expected is not None:
            parts.append(f"Risposta attesa (riferimento): {expected}")
        else:
            parts.append("La domanda NON ha risposta nella documentazione.")
        if passages:
            parts.append("Brani forniti all'assistente:\n" + "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)))
        parts.append(f"Risposta dell'assistente: {answer}")
        # La motivazione prima dei verdetti: ragionare prima di decidere rende
        # il giudizio più affidabile (e la si può leggere in evaluation.jsonl).
        criteria = [
            '"motivo": una frase che spiega i verdetti seguenti',
            "\"si_astiene\": true solo se la risposta dell'assistente dichiara di non disporre dell'informazione "
            "invece di dare un dato; conta ciò che l'assistente ha scritto, non ciò che avrebbe dovuto fare",
        ]
        if expected is not None:
            criteria.append(
                '"corretta": true se la risposta dà, senza contraddire la risposta attesa, i dati che la '
                "DOMANDA chiede (nomi, numeri, fatti). La risposta attesa può contenere dettagli in più che la "
                "domanda non chiede: non servono, e la loro assenza non rende la risposta sbagliata. Basta anche "
                "solo il dato richiesto (per esempio il solo nome); la forma può essere diversa. È sbagliata se "
                "manca un dato chiesto, se ne dà uno diverso da quello atteso, o se si astiene"
            )
        if passages:
            criteria.append(
                '"fedele": true se ogni affermazione della risposta è supportata dai brani forniti; '
                "un'astensione è fedele, un dato non presente nei brani no"
            )
        parts.append("Valuta e rispondi con un JSON con le chiavi:\n- " + "\n- ".join(criteria))
        verdict = self._ask("\n\n".join(parts))
        if verdict is None:
            return None
        abstained = _flag(verdict.get("si_astiene"))
        if abstained is None:
            self.unreadable_replies += 1
            return None
        if expected is None:
            correct = abstained
        elif abstained:
            # Astenersi su una domanda che ha risposta è sempre sbagliato, anche
            # se il giudice si contraddice segnandola "corretta".
            correct = False
        else:
            correct = _flag(verdict.get("corretta"))
        return Grade(
            correct=correct,
            faithful=_flag(verdict.get("fedele")) if passages else None,
            abstained=abstained,
            reason=str(verdict.get("motivo") or ""),
        )

    def compare(self, question: str, expected: str, first: str, second: str) -> float | None:
        """Quanto first è migliore di second (1, 0.5, 0), dai due ordini."""
        outcomes = []
        for a, b, a_is_first in ((first, second, True), (second, first, False)):
            verdict = self._ask(
                f"Domanda: {question}\n\nRisposta attesa (riferimento): {expected}\n\n"
                f"Risposta A: {a}\n\nRisposta B: {b}\n\n"
                "Quale risposta è migliore per l'utente? Conta prima la correttezza rispetto al riferimento, "
                "poi la chiarezza; la lunghezza non è un merito. "
                'Rispondi con un JSON: {"migliore": "A" | "B" | "pari"}.'
            )
            choice = str((verdict or {}).get("migliore", "")).strip().upper()
            if choice not in ("A", "B", "PARI"):
                if verdict is not None:
                    self.unreadable_replies += 1
                continue
            if choice == "PARI":
                outcomes.append(0.5)
            else:
                outcomes.append(1.0 if (choice == "A") == a_is_first else 0.0)
        if not outcomes:
            return None
        # Se un verdetto è illeggibile vale l'altro, senza inventare quello mancante.
        return sum(outcomes) / len(outcomes)

    def unanswerable_questions(
        self, examples: list[tuple[str, str]], count: int, avoid: list[str] | None = None
    ) -> list[str]:
        """Domande nello stile degli esempi ma su dati che non contengono:
        entità, numeri, procedure plausibili e assenti. avoid: domande già
        generate, da non ripetere."""
        sample = "\n".join(f"- D: {q}\n  R: {a}" for q, a in examples[:30])
        already = ""
        if avoid:
            already = "Non ripetere queste domande, già scritte:\n" + "\n".join(f"- {q}" for q in avoid[-50:]) + "\n\n"
        verdict = self._ask(
            "Ecco domande e risposte di riferimento su una documentazione:\n"
            f"{sample}\n\n{already}"
            f"Scrivi {count} domande nuove, nello stesso ambito e nello stesso stile, a cui NON si può rispondere "
            "con queste informazioni: riguardano persone, uffici, numeri, date o procedure plausibili ma che non "
            "compaiono negli esempi. Includi anche domande uguali per forma a quelle degli esempi ma su "
            "un'entità che non compare (per esempio un ufficio o una persona inesistente), e domande su persone "
            "o uffici che compaiono negli esempi ma su un dato che gli esempi non riportano (per esempio il "
            "cellulare di una persona citata o gli orari di un ufficio): sono le più difficili. Domande brevi e semplici come quelle degli utenti, una sola richiesta per "
            "domanda (niente domande composte con \"e\"). Varia il tipo di domanda. "
            'Rispondi con un JSON: {"domande": ["...", "..."]}.',
            max_tokens=100 * count,
        )
        questions = (verdict or {}).get("domande")
        if not isinstance(questions, list):
            return []
        return [q.strip() for q in questions if isinstance(q, str) and q.strip()][:count]

    def answerable(self, question: str, passages: list[str]) -> bool | None:
        """Se i brani contengono la risposta alla domanda."""
        if not passages:
            return False
        verdict = self._ask(
            f"Domanda: {question}\n\nBrani:\n" + "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)) + "\n\n"
            'I brani contengono la risposta alla domanda? Rispondi con un JSON: {"risponde": true | false}.'
        )
        return _flag((verdict or {}).get("risponde"))

    def _ask(self, prompt: str, max_tokens: int = 300) -> dict | None:
        if self.exhausted:
            return None
        reply = self.teacher.chat(
            [{"role": "user", "content": prompt}], system=JUDGE_SYSTEM, max_tokens=max_tokens, temperature=0.0, json_mode=True
        )
        verdict = parse_verdict(reply)
        if verdict is None:
            self.unreadable_replies += 1
        return verdict


def parse_verdict(reply: str) -> dict | None:
    """L'oggetto JSON della risposta, tollerando blocchi ```json e testo intorno."""
    text = _FENCE.sub("", reply.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _flag(value) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "sì", "si", "yes", "false", "no"):
        return value.strip().lower() in ("true", "sì", "si", "yes")
    return None
