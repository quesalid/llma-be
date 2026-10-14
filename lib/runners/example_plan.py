"""
    Esempi di addestramento progettati (generation_mode "piano" della
    distillazione), invece di un numero fisso di coppie per brano.

    1. Mappa del corpus: una chiamata al teacher per sezione estrae i fatti
       (entità, tipo, attributo, valore, validità) e scrive domande e risposte
       di tipo diretta, ruolo (più persone nella stessa sezione), sigla,
       procedura e revisione (regola cambiata, dichiarata nel testo).
    2. Dalla mappa, senza teacher: le domande "quasi vere" (un'entità a cui
       manca un attributo che hanno altre dello stesso tipo, es. l'interno di
       un addetto) e le coppie multi-documento (un fatto il cui valore cita
       un'altra entità della mappa, es. "MOD-QL-03 · inviato a · Qualità").
    3. Il teacher formula quelle domande; le astensioni si verificano sui
       brani simili (lib.runners.abstention), le multi-documento ricevono i
       brani di entrambe le entità.

    Ogni esempio porta i brani di contesto nel formato del RAG
    (lib.runners.rag_prompt): quelli d'origine più alcuni simili come
    distrazione; per le revisioni anche il brano più simile di un altro
    documento (di solito la versione vecchia). Divisione addestramento/verifica
    per entità: la verifica usa entità mai viste in addestramento. Le domande
    del benchmark sono escluse.

    Il lavoro si salva man mano (map.jsonl, examples.jsonl): alla ripresa del
    run non si paga di nuovo il teacher.
"""
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from lib.runners.abstention import ABSTENTION_ANSWER, similar_passages, same_question
from lib.runners.judge import Judge, parse_verdict
from lib.runners.rag_documents import Chunk
from lib.runners.rag_prompt import with_context
from lib.teacher import TeacherClient

EXAMPLE_TYPES = ("diretta", "ruolo", "sigla", "procedura", "revisione", "multi_documento", "quasi_vera")
DISTRACTORS = 2
EVAL_SHARE = 0.15
MAX_QUESTIONS_PER_SECTION = 12
BATCH = 10
MIN_SECTION_WORDS = 15
# Un attributo conta come "atteso" per un tipo di entità se ce l'ha almeno
# questa quota delle entità di quel tipo (es. quasi tutte le persone hanno un interno).
EXPECTED_ATTRIBUTE_SHARE = 0.3

# Quota massima, sul totale, delle domande quasi vere e delle multi-documento:
# senza un tetto le prime (ogni addetto senza interno, ...) prevarrebbero.
DERIVED_SHARE = 0.2
GENERATION_TEMPERATURE = 0.7

# Risposte complete: con risposte di una cinquantina di caratteri il modello
# addestrato ometteva passaggi e nomi. Una procedura ha almeno queste parole.
MIN_PROCEDURE_WORDS = 12
# Multi-documento: B è a chi rivolgersi e la domanda chiede un suo recapito o nome.
CONTACT_KINDS = ("persona", "reparto", "ufficio", "funzione")
CONTACT_ATTRIBUTE = re.compile(r"intern|telefon|mail|responsabil|referent|contatt|nome")

MAP_SYSTEM = (
    "Prepari dati di addestramento per l'assistente interno di un'azienda. Leggi una sezione di documentazione e "
    "rispondi solo con un oggetto JSON, senza testo prima o dopo."
)


@dataclass
class Fact:
    entity: str
    kind: str
    attribute: str
    value: str
    validity: str | None
    chunk: int

    def key(self) -> str:
        return _norm(self.entity)


@dataclass
class Example:
    question: str
    answer: str
    type: str
    chunks: list[int]  # brani d'origine (contesto obbligatorio)
    entities: list[str] = field(default_factory=list)


@dataclass
class Plan:
    facts: list[Fact]
    train: list[dict]
    eval: list[dict]
    counts: dict[str, int]
    coverage: float
    stopped_by_budget: bool


class Writer:
    """Chiamate al teacher per scrivere dati (non per giudicare): prompt di
    sistema da preparatore di dati e un po' di varietà. Condivide il conteggio
    della spesa con il giudice, che serve solo a verificare le astensioni."""

    def __init__(self, teacher: TeacherClient, budget_eur: float | None):
        self.teacher = teacher
        self.budget_eur = budget_eur

    @property
    def exhausted(self) -> bool:
        return self.budget_eur is not None and self.teacher.usage.cost_eur(self.teacher.option) >= self.budget_eur

    def ask(self, prompt: str, max_tokens: int) -> dict | None:
        if self.exhausted:
            return None
        reply = self.teacher.chat([{"role": "user", "content": prompt}], system=MAP_SYSTEM, max_tokens=max_tokens,
                                  temperature=GENERATION_TEMPERATURE, json_mode=True)
        return parse_verdict(reply)


def build_plan(
    teacher: TeacherClient,
    chunks: list[Chunk],
    run_dir: Path,
    *,
    budget_eur: float | None,
    max_examples: int,
    excluded_questions: list[str],
    seed: int,
    on_progress=None,
) -> Plan:
    writer, judge = Writer(teacher, budget_eur), Judge(teacher, budget_eur)
    usable = [c for c in chunks if len(c.text.split()) >= MIN_SECTION_WORDS]
    facts, examples = _map_sections(writer, usable, run_dir / "map.jsonl", on_progress)
    by_id = {c.id: c for c in chunks}
    derived_max = max(1, int(max_examples * DERIVED_SHARE))

    if not writer.exhausted:
        examples += _multi_document(writer, facts, by_id, run_dir / "multi.jsonl", derived_max)
    if not writer.exhausted:
        examples += _near_misses(writer, judge, facts, chunks, run_dir / "near_miss.jsonl", derived_max)
    stopped = writer.exhausted

    examples = [e for e in examples if _complete(e)]

    examples = [e for e in examples if not any(same_question(e.question, q) for q in excluded_questions)]
    examples = _dedupe(examples)[:max_examples]
    rng = random.Random(seed)
    records = [_record(e, by_id, chunks, rng) for e in examples]
    train, held_out = _split_by_entity(records, examples, seed)

    covered = {_fact_id(f) for f in facts for e, r in zip(examples, records) if r in train and _norm(f.entity) in e.entities}
    counts = {t: sum(e.type == t for e in examples) for t in EXAMPLE_TYPES}
    return Plan(
        facts=facts,
        train=train,
        eval=held_out,
        counts=counts,
        coverage=len(covered) / len({_fact_id(f) for f in facts}) if facts else 0.0,
        stopped_by_budget=stopped,
    )


# --- 1. mappa e domande per sezione -------------------------------------------

def _map_sections(writer: Writer, chunks: list[Chunk], path: Path, on_progress) -> tuple[list[Fact], list[Example]]:
    done: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["chunk"]] = row
    with open(path, "a", encoding="utf-8") as file:
        for number, chunk in enumerate(chunks, start=1):
            if chunk.id not in done and not writer.exhausted:
                reply = writer.ask(_section_prompt(chunk), max_tokens=2500)
                row = {"chunk": chunk.id, "reply": reply or {}}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                done[chunk.id] = row
            if on_progress is not None:
                on_progress(number, len(chunks))
    facts, examples = [], []
    for chunk in chunks:
        reply = (done.get(chunk.id) or {}).get("reply") or {}
        section_facts = [_fact(f, chunk.id) for f in reply.get("fatti") or [] if isinstance(f, dict)]
        section_facts = [f for f in section_facts if f is not None]
        facts += section_facts
        for q in (reply.get("domande") or [])[:MAX_QUESTIONS_PER_SECTION]:
            if not isinstance(q, dict):
                continue
            question, answer = str(q.get("domanda") or "").strip(), str(q.get("risposta") or "").strip()
            kind = str(q.get("tipo") or "diretta").strip().lower()
            if question and answer and kind in EXAMPLE_TYPES:
                entities = [_norm(f.entity) for f in section_facts if _norm(f.entity) in _norm(question + " " + answer)]
                examples.append(Example(question, answer, kind, [chunk.id], entities or [_norm(chunk.section or str(chunk.id))]))
    return facts, examples


def _section_prompt(chunk: Chunk) -> str:
    return (
        f"Sezione (da {chunk.source}{' – ' + chunk.section if chunk.section else ''}):\n\"\"\"\n{chunk.text}\n\"\"\"\n\n"
        "1. Estrai i fatti atomici della sezione: per ciascuno entità (persona, reparto, ufficio, documento, modulo, "
        "sigla, prodotto, regola), tipo, attributo, valore e, se il testo lo dice, da quando o fino a quando vale.\n"
        f"2. Scrivi fino a {MAX_QUESTIONS_PER_SECTION} domande che un dipendente farebbe davvero, con la risposta "
        "ricavata SOLO dalla sezione, in italiano, senza ripetere la domanda. La risposta è concisa ma completa: "
        "contiene tutti i dati che la domanda chiede (nomi, numeri, interni, scadenze) in una frase intera e, se la "
        "domanda chiede a chi rivolgersi, nome, ruolo e recapito che la sezione indica. Varia la forma "
        "(diretta, indiretta, per scopo). Tipi:\n"
        "- \"diretta\": un dato della sezione;\n"
        "- \"ruolo\": se la sezione nomina più persone con ruoli diversi (es. responsabile e vice), una domanda per "
        "ruolo, con la persona giusta per quel ruolo;\n"
        "- \"sigla\": se compaiono sigle o codici, domande che usano la sigla e domande che usano il nome per esteso; "
        "la risposta non inventa significati che la sezione non dà;\n"
        "- \"procedura\": come si fa qualcosa; la risposta elenca TUTTI i passaggi nell'ordine, con moduli, "
        "destinatari, tempi e condizioni che la sezione indica;\n"
        "- \"revisione\": se la sezione dice che una regola è cambiata o sostituisce una versione precedente, "
        "domande la cui risposta è la regola nuova.\n"
        'Rispondi con un JSON: {"fatti": [{"entita": "...", "tipo": "...", "attributo": "...", "valore": "...", '
        '"validita": null}], "domande": [{"domanda": "...", "risposta": "...", "tipo": "diretta"}]}'
    )


def _fact(raw: dict, chunk: int) -> Fact | None:
    entity, attribute, value = (str(raw.get(k) or "").strip() for k in ("entita", "attributo", "valore"))
    if not entity or not attribute or not value:
        return None
    validity = raw.get("validita")
    return Fact(entity, str(raw.get("tipo") or "altro").strip().lower(), attribute, value,
                str(validity).strip() if validity else None, chunk)


# --- 2-3. multi-documento e domande quasi vere -------------------------------

def _multi_document(writer: Writer, facts: list[Fact], chunks: dict[int, Chunk], path: Path, limit: int) -> list[Example]:
    """Coppie (fatto A, entità B) in cui il valore di A cita B e B è
    descritta in un'altra sezione: la domanda chiede A e un dato di B. Come
    nelle domande reali, B è una persona o un ufficio e il dato è un recapito
    o un nome ("a chi mando il MOD-QL-03 e che interno ha?")."""
    by_entity: dict[str, list[Fact]] = {}
    for f in facts:
        if f.kind in CONTACT_KINDS and CONTACT_ATTRIBUTE.search(_norm(f.attribute)):
            by_entity.setdefault(f.key(), []).append(f)
    names = sorted((k for k in by_entity if len(k) >= 4), key=len, reverse=True)
    pairs = []
    for a in facts:
        value = _norm(a.value)
        for name in names:
            if name == a.key() or not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", value):
                continue
            others = [b for b in by_entity[name] if b.chunk != a.chunk]
            if others:
                pairs.append((a, others[:4]))
            break
    random.Random(7).shuffle(pairs)
    pairs = pairs[:limit]
    items = [
        {"A": f"{a.entity} · {a.attribute} · {a.value}",
         "B": "; ".join(f"{b.entity} · {b.attribute} · {b.value}" for b in bs),
         "chunks": [a.chunk, bs[0].chunk], "entities": [a.key(), bs[0].key()], "values": [b.value for b in bs]}
        for a, bs in pairs
    ]
    questions = _phrase(writer, items, path, (
        "Per ogni voce scrivi una domanda che un dipendente farebbe e che, per avere risposta, richiede il fatto A "
        "E un recapito o un nome di B (per esempio a chi mandare un modulo e il suo interno). La risposta, concisa "
        "ma completa, dice il dato di A e il nome e il recapito di B indicati nella voce. Se A e B non si combinano "
        "in una domanda sensata, salta la voce. "
        'Rispondi con un JSON: {"voci": [{"n": 1, "domanda": "...", "risposta": "..."}]}'
    ))
    # La risposta deve usare davvero B: altrimenti la coppia non è multi-documento.
    return [
        Example(q, a, "multi_documento", item["chunks"], item["entities"])
        for item, (q, a) in questions
        if any(_norm(v) in _norm(a) for v in item["values"])
    ]


def _near_misses(writer: Writer, judge: Judge, facts: list[Fact], chunks: list[Chunk], path: Path, limit: int) -> list[Example]:
    """Entità a cui manca un attributo che hanno molte entità dello stesso
    tipo: la domanda su quell'attributo non ha risposta nel corpus."""
    by_kind: dict[str, dict[str, set[str]]] = {}
    for f in facts:
        by_kind.setdefault(f.kind, {}).setdefault(f.key(), set()).add(_norm(f.attribute))
    items = []
    for kind, entities in by_kind.items():
        if len(entities) < 3:
            continue
        frequency: dict[str, int] = {}
        for attributes in entities.values():
            for attribute in attributes:
                frequency[attribute] = frequency.get(attribute, 0) + 1
        expected = [a for a, n in frequency.items() if n / len(entities) >= EXPECTED_ATTRIBUTE_SHARE]
        names = {f.key(): f.entity for f in facts}
        for key, attributes in entities.items():
            for attribute in expected:
                if attribute not in attributes:
                    items.append({"entita": names[key], "attributo": attribute, "entities": [key]})
    random.Random(11).shuffle(items)
    # Qualcuna in più: una parte si scarta perché il corpus risponde comunque.
    items = items[: int(limit * 1.5) + 1]
    questions = _phrase(writer, items, path, (
        "Per ogni voce scrivi la domanda breve e naturale che chiede quell'attributo di quell'entità (per esempio "
        "\"Qual è l'interno di Mario Rossi?\"). Solo la domanda. "
        'Rispondi con un JSON: {"voci": [{"n": 1, "domanda": "..."}]}'
    ), with_answer=False)
    examples = []
    for item, (question, _) in questions:
        if len(examples) >= limit or judge.exhausted:
            break
        context = similar_passages(question, chunks, 3)
        if judge.answerable(question, context) is False:
            ids = [c.id for c in chunks if c.text in context]
            examples.append(Example(question, ABSTENTION_ANSWER, "quasi_vera", ids, item["entities"]))
    return examples


def _phrase(writer: Writer, items: list[dict], path: Path, instruction: str, with_answer: bool = True):
    """Domande (e risposte) del teacher per le voci, a blocchi di BATCH,
    salvate in path per la ripresa. [(voce, (domanda, risposta))]."""
    saved: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                saved[row["start"]] = row
    out = []
    with open(path, "a", encoding="utf-8") as file:
        for start in range(0, len(items), BATCH):
            block = items[start : start + BATCH]
            if start not in saved:
                if writer.exhausted:
                    break
                listing = "\n".join(
                    f"{n}. " + "; ".join(f"{k}: {v}" for k, v in item.items() if k not in ("chunks", "entities", "values"))
                    for n, item in enumerate(block, start=1)
                )
                reply = writer.ask(f"{listing}\n\n{instruction}", max_tokens=200 * len(block)) or {}
                saved[start] = {"start": start, "reply": reply}
                file.write(json.dumps(saved[start], ensure_ascii=False) + "\n")
                file.flush()
            for voice in (saved[start]["reply"].get("voci") or []):
                if not isinstance(voice, dict):
                    continue
                try:
                    item = block[int(voice.get("n")) - 1]
                except (TypeError, ValueError, IndexError):
                    continue
                question = str(voice.get("domanda") or "").strip()
                answer = str(voice.get("risposta") or "").strip()
                if question and (answer or not with_answer):
                    out.append((item, (question, answer)))
    return out


# --- assemblaggio ------------------------------------------------------------

def _complete(example: Example) -> bool:
    """Scarta le risposte troppo povere per il loro tipo: una procedura in
    poche parole ha perso dei passaggi."""
    if example.type == "procedura":
        return len(example.answer.split()) >= MIN_PROCEDURE_WORDS
    return True


def _record(example: Example, chunks: dict[int, Chunk], all_chunks: list[Chunk], rng: random.Random) -> dict:
    """L'esempio in formato chat, con i brani d'origine e alcuni simili come
    distrazione, mescolati. Le domande quasi vere hanno solo brani che non
    rispondono; per le revisioni si aggiunge il brano più simile di un altro
    documento, di solito la versione vecchia della regola."""
    origin = [chunks[i] for i in example.chunks if i in chunks]
    passages = [c.text for c in origin]
    if example.type == "revisione" and origin:
        older = [c for c in all_chunks if c.source != origin[0].source]
        passages += similar_passages(origin[0].text, older, 1)
    exclude = {c.id for c in origin}
    for text in similar_passages(example.question, [c for c in all_chunks if c.id not in exclude], DISTRACTORS):
        if text not in passages:
            passages.append(text)
    rng.shuffle(passages)
    return {
        "messages": [
            *with_context([{"role": "user", "content": example.question}], passages),
            {"role": "assistant", "content": example.answer},
        ],
        "type": example.type,
    }


def _split_by_entity(records: list[dict], examples: list[Example], seed: int) -> tuple[list[dict], list[dict]]:
    """Verifica su entità che l'addestramento non vede: un esempio va in
    verifica se una sua entità è tra quelle estratte (hash stabile)."""
    def held_out(entity: str) -> bool:
        digest = hashlib.sha256(f"{seed}:{entity}".encode()).digest()
        return digest[0] / 256 < EVAL_SHARE

    train, evaluation = [], []
    for record, example in zip(records, examples):
        (evaluation if any(held_out(e) for e in example.entities) else train).append(record)
    if not evaluation and len(train) > 10:
        evaluation = train[-max(1, len(train) // 10):]
        train = train[: -len(evaluation)]
    return train, evaluation


def _dedupe(examples: list[Example]) -> list[Example]:
    seen, out = set(), []
    for example in examples:
        key = " ".join(re.findall(r"\w+", example.question.lower()))
        if key not in seen:
            seen.add(key)
            out.append(example)
    return out


def _fact_id(fact: Fact) -> str:
    return f"{fact.key()}|{_norm(fact.attribute)}"


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))

