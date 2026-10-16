"""
    Esempi di addestramento progettati (generation_mode "piano" della
    distillazione), invece di un numero fisso di coppie per brano.

    0. Tipi di domanda: non sono scritti qui. Il teacher li propone leggendo
       il profilo del compito (lib.task_profile) e uno sguardo al corpus
       (titoli delle sezioni e alcuni estratti): per ogni tipo nome,
       descrizione, forma della risposta ("breve" o "elenco") ed esempio.
       L'utente può fissarli nel parametro example_types della fase; senza
       risposta utile del teacher restano due tipi generali (DEFAULT_TYPES).
    1. Mappa del corpus: una chiamata al teacher per sezione estrae i fatti
       (entità, tipo, attributo, valore, validità) e scrive domande e
       risposte dei tipi scelti.
    2. Dalla mappa, senza teacher, due meccanismi che valgono per ogni
       corpus: le domande "quasi vere" (un'entità a cui manca un attributo
       che hanno altre dello stesso tipo) e le coppie multi-documento (un
       fatto il cui valore cita un'entità descritta in un'altra sezione).
    3. Il teacher formula quelle domande; le astensioni si verificano sui
       brani simili (lib.runners.abstention), le multi-documento ricevono i
       brani di entrambe le entità e si tengono solo se la risposta usa
       davvero un dato della seconda.

    Ogni esempio porta i brani di contesto nel formato del RAG
    (lib.runners.rag_prompt): quelli d'origine, il brano più simile di un
    altro documento (es. la versione vecchia di una regola) e alcuni simili
    come distrazione. Divisione addestramento/verifica per entità: la
    verifica usa entità mai viste in addestramento. Le domande del benchmark
    sono escluse.

    Il lavoro si salva man mano (types.json, map.jsonl, multi.jsonl,
    near_miss.jsonl): alla ripresa del run non si paga di nuovo il teacher.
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
from lib.task_profile import DEFAULT_LANGUAGE, LANGUAGES, profile_prompt
from lib.teacher import TeacherClient

# Tipi prodotti dai meccanismi della mappa, uguali per ogni corpus.
MULTI_DOCUMENT = "multi_documento"
NEAR_MISS = "quasi_vera"
DERIVED_TYPES = (MULTI_DOCUMENT, NEAR_MISS)
DEFAULT_TYPES = [
    {"nome": "diretta", "descrizione": "un dato presente nella sezione", "risposta": "breve",
     "esempio": ""},
    {"nome": "procedura", "descrizione": "come si fa qualcosa, con passaggi e condizioni", "risposta": "elenco",
     "esempio": ""},
]
MIN_TYPES, MAX_TYPES = 2, 8
ANSWER_FORMS = ("breve", "elenco")
DISTRACTORS = 2
EVAL_SHARE = 0.15
MAX_QUESTIONS_PER_SECTION = 12
BATCH = 10
MIN_SECTION_WORDS = 15
# Sguardo al corpus per proporre i tipi: titoli e alcuni estratti.
SURVEY_TITLES = 150
SURVEY_SAMPLES = 8
SURVEY_SAMPLE_CHARS = 700
# Un attributo conta come "atteso" per un tipo di entità se ce l'ha almeno
# questa quota delle entità di quel tipo (es. quasi tutte le persone hanno un interno).
EXPECTED_ATTRIBUTE_SHARE = 0.3

# Quota massima, sul totale, delle domande quasi vere e delle multi-documento:
# senza un tetto le prime prevarrebbero.
DERIVED_SHARE = 0.2
GENERATION_TEMPERATURE = 0.7

# Risposte complete: con risposte di una cinquantina di caratteri il modello
# addestrato ometteva passaggi e nomi. Una risposta "elenco" ha almeno queste parole.
MIN_LIST_ANSWER_WORDS = 12

MAP_SYSTEM = (
    "Prepari dati di addestramento per un assistente AI che risponde usando una documentazione. "
    "Rispondi solo con un oggetto JSON, senza testo prima o dopo."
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
    types: list[dict] = field(default_factory=list)
    types_source: str = "teacher"  # "teacher", "utente" o "predefiniti"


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
    profile: dict | None = None,
    types: list[dict] | None = None,
    on_progress=None,
) -> Plan:
    """types: i tipi di domanda fissati dall'utente; None = li propone il teacher."""
    writer, judge = Writer(teacher, budget_eur), Judge(teacher, budget_eur)
    usable = [c for c in chunks if len(c.text.split()) >= MIN_SECTION_WORDS]
    if types is not None:
        chosen, source = normalize_types(types) or DEFAULT_TYPES, "utente"
    else:
        chosen, source = _propose_types(writer, profile, usable, run_dir / "types.json")
    language = LANGUAGES.get((profile or {}).get("language") or DEFAULT_LANGUAGE, LANGUAGES[DEFAULT_LANGUAGE])
    context = profile_prompt(profile)

    facts, examples = _map_sections(writer, usable, chosen, context, language, run_dir / "map.jsonl", on_progress)
    by_id = {c.id: c for c in chunks}
    derived_max = max(1, int(max_examples * DERIVED_SHARE))

    if not writer.exhausted:
        examples += _multi_document(writer, facts, by_id, context, language, run_dir / "multi.jsonl", derived_max)
    if not writer.exhausted:
        examples += _near_misses(writer, judge, facts, chunks, language, run_dir / "near_miss.jsonl", derived_max)
    stopped = writer.exhausted

    forms = {t["nome"]: t["risposta"] for t in chosen}
    examples = [e for e in examples if _complete(e, forms)]
    examples = [e for e in examples if not any(same_question(e.question, q) for q in excluded_questions)]
    examples = _dedupe(examples)[:max_examples]
    rng = random.Random(seed)
    records = [_record(e, by_id, chunks, rng) for e in examples]
    train, held_out = _split_by_entity(records, examples, seed)

    covered = {_fact_id(f) for f in facts for e, r in zip(examples, records) if r in train and _norm(f.entity) in e.entities}
    names = [t["nome"] for t in chosen] + list(DERIVED_TYPES)
    counts = {t: sum(e.type == t for e in examples) for t in names}
    return Plan(
        facts=facts,
        train=train,
        eval=held_out,
        counts=counts,
        coverage=len(covered) / len({_fact_id(f) for f in facts}) if facts else 0.0,
        stopped_by_budget=stopped,
        types=chosen,
        types_source=source,
    )


# --- 0. tipi di domanda --------------------------------------------------------

def normalize_types(raw) -> list[dict]:
    """Tipi validi da una lista {nome, descrizione, risposta, esempio}: nomi
    in snake_case, unici, diversi dai tipi dei meccanismi; al massimo
    MAX_TYPES. [] se non ce ne sono abbastanza."""
    out, seen = [], set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = "_".join(re.findall(r"[a-z0-9]+", str(item.get("nome") or "").lower()))
        description = str(item.get("descrizione") or "").strip()
        if not name or not description or name in seen or name in DERIVED_TYPES:
            continue
        form = str(item.get("risposta") or "breve").strip().lower()
        seen.add(name)
        out.append({"nome": name, "descrizione": description, "risposta": form if form in ANSWER_FORMS else "breve",
                    "esempio": str(item.get("esempio") or "").strip()})
    out = out[:MAX_TYPES]
    return out if len(out) >= MIN_TYPES else []


def parse_types_param(value) -> list[dict] | None:
    """Il parametro example_types: "auto" (o vuoto) = li propone il teacher;
    altrimenti tipi separati da ";" nella forma "nome: descrizione", con
    "[elenco]" in fondo per le risposte a passaggi. È la stessa forma di
    types_text, che il report mostra per poterli copiare e modificare."""
    text = str(value or "").strip()
    if not text or text.lower() == "auto":
        return None
    items = []
    for part in text.split(";"):
        name, _, description = part.partition(":")
        description = description.strip()
        form = "breve"
        if description.lower().endswith("[elenco]"):
            form, description = "elenco", description[: -len("[elenco]")].strip()
        items.append({"nome": name, "descrizione": description, "risposta": form})
    return items


def types_text(types: list[dict]) -> str:
    return "; ".join(
        f"{t['nome']}: {t['descrizione']}" + (" [elenco]" if t["risposta"] == "elenco" else "") for t in types
    )


def _propose_types(writer: Writer, profile: dict | None, chunks: list[Chunk], path: Path) -> tuple[list[dict], str]:
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved["types"], saved["source"]
    reply = writer.ask(_types_prompt(profile, chunks), max_tokens=1500) if chunks else None
    types = normalize_types((reply or {}).get("tipi"))
    chosen, source = (types, "teacher") if types else (DEFAULT_TYPES, "predefiniti")
    path.write_text(json.dumps({"types": chosen, "source": source}, ensure_ascii=False, indent=1), encoding="utf-8")
    return chosen, source


def _types_prompt(profile: dict | None, chunks: list[Chunk]) -> str:
    titles = list(dict.fromkeys(f"{c.source} – {c.section}" if c.section else c.source for c in chunks))
    step = max(1, len(chunks) // SURVEY_SAMPLES)
    samples = [c.text[:SURVEY_SAMPLE_CHARS] for c in chunks[::step][:SURVEY_SAMPLES]]
    context = profile_prompt(profile) or "Compito dell'agente: non indicato."
    return (
        f"{context}\n\nIndice della documentazione ({len(chunks)} sezioni):\n"
        + "\n".join(f"- {t}" for t in titles[:SURVEY_TITLES])
        + "\n\nAlcuni estratti:\n" + "\n\n".join(f'"""\n{s}\n"""' for s in samples)
        + f"\n\nProponi da {MIN_TYPES} a {MAX_TYPES} tipi di domanda che gli utenti di questo agente faranno davvero "
        "su questa documentazione, distinti per il modo di cercare o di rispondere (per esempio un dato puntuale, una "
        "procedura, un confronto, una sigla da sciogliere, una regola cambiata nel tempo, un caso da ricondurre a una "
        "regola). Solo tipi a cui la documentazione permette di rispondere. Non proporre domande che combinano più "
        "documenti né domande senza risposta: quelle si generano a parte. Per ogni tipo: nome breve in snake_case, "
        "descrizione di una frase, forma della risposta (\"breve\": una o due frasi con i dati chiesti; \"elenco\": "
        "passaggi o condizioni in ordine) e una domanda d'esempio. "
        'Rispondi con un JSON: {"tipi": [{"nome": "...", "descrizione": "...", "risposta": "breve", "esempio": "..."}]}'
    )


# --- 1. mappa e domande per sezione -------------------------------------------

def _map_sections(writer: Writer, chunks: list[Chunk], types: list[dict], context: str, language: str, path: Path,
                  on_progress) -> tuple[list[Fact], list[Example]]:
    done: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["chunk"]] = row
    with open(path, "a", encoding="utf-8") as file:
        for number, chunk in enumerate(chunks, start=1):
            if chunk.id not in done and not writer.exhausted:
                reply = writer.ask(_section_prompt(chunk, types, context, language), max_tokens=2500)
                row = {"chunk": chunk.id, "reply": reply or {}}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
                file.flush()
                done[chunk.id] = row
            if on_progress is not None:
                on_progress(number, len(chunks))
    names = {t["nome"] for t in types}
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
            kind = "_".join(re.findall(r"[a-z0-9]+", str(q.get("tipo") or "").lower()))
            if question and answer and kind in names:
                entities = [_norm(f.entity) for f in section_facts if _norm(f.entity) in _norm(question + " " + answer)]
                examples.append(Example(question, answer, kind, [chunk.id], entities or [_norm(chunk.section or str(chunk.id))]))
    return facts, examples


def _section_prompt(chunk: Chunk, types: list[dict], context: str, language: str) -> str:
    listing = "\n".join(
        f"- \"{t['nome']}\": {t['descrizione']}"
        + ("; la risposta elenca TUTTI i passaggi o le condizioni nell'ordine" if t["risposta"] == "elenco" else "")
        + (f" (es. \"{t['esempio']}\")" if t.get("esempio") else "")
        for t in types
    )
    return (
        (f"{context}\n\n" if context else "")
        + f"Sezione (da {chunk.source}{' – ' + chunk.section if chunk.section else ''}):\n\"\"\"\n{chunk.text}\n\"\"\"\n\n"
        "1. Estrai i fatti atomici della sezione: per ciascuno entità (ciò di cui il fatto parla), tipo dell'entità, "
        "attributo, valore e, se il testo lo dice, da quando o fino a quando vale.\n"
        f"2. Scrivi fino a {MAX_QUESTIONS_PER_SECTION} domande che un utente di questo agente farebbe davvero, con "
        f"la risposta ricavata SOLO dalla sezione, in {language}, senza ripetere la domanda. La risposta è concisa "
        "ma completa: contiene tutti i dati che la domanda chiede, in frasi intere. Varia la forma (diretta, "
        "indiretta, per scopo). Usa solo i tipi che la sezione permette:\n"
        f"{listing}\n"
        'Rispondi con un JSON: {"fatti": [{"entita": "...", "tipo": "...", "attributo": "...", "valore": "...", '
        f'"validita": null}}], "domande": [{{"domanda": "...", "risposta": "...", "tipo": "{types[0]["nome"]}"}}]}}'
    )


def _fact(raw: dict, chunk: int) -> Fact | None:
    entity, attribute, value = (str(raw.get(k) or "").strip() for k in ("entita", "attributo", "valore"))
    if not entity or not attribute or not value:
        return None
    validity = raw.get("validita")
    return Fact(entity, str(raw.get("tipo") or "altro").strip().lower(), attribute, value,
                str(validity).strip() if validity else None, chunk)


# --- 2-3. multi-documento e domande quasi vere -------------------------------

def _multi_document(writer: Writer, facts: list[Fact], chunks: dict[int, Chunk], context: str, language: str,
                    path: Path, limit: int) -> list[Example]:
    """Coppie (fatto A, entità B) in cui il valore di A cita B e B è
    descritta in un'altra sezione: la domanda chiede A e un dato di B."""
    by_entity: dict[str, list[Fact]] = {}
    for f in facts:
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
        (f"{context}\n\n" if context else "")
        + "Per ogni voce scrivi una domanda che un utente di questo agente farebbe e che, per avere risposta, "
        "richiede il fatto A E un dato di B. La risposta, concisa ma completa, in "
        f"{language}, dice il dato di A e il dato di B indicati nella voce. Se A e B non si combinano in una domanda "
        "sensata per questo agente, salta la voce. "
        'Rispondi con un JSON: {"voci": [{"n": 1, "domanda": "...", "risposta": "..."}]}'
    ))
    # La risposta deve usare davvero B: altrimenti la coppia non è multi-documento.
    return [
        Example(q, a, MULTI_DOCUMENT, item["chunks"], item["entities"])
        for item, (q, a) in questions
        if any(_norm(v) in _norm(a) for v in item["values"])
    ]


def _near_misses(writer: Writer, judge: Judge, facts: list[Fact], chunks: list[Chunk], language: str, path: Path,
                 limit: int) -> list[Example]:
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
        f"Per ogni voce scrivi in {language} la domanda breve e naturale che chiede quell'attributo di quell'entità. "
        'Solo la domanda. Rispondi con un JSON: {"voci": [{"n": 1, "domanda": "..."}]}'
    ), with_answer=False)
    examples = []
    for item, (question, _) in questions:
        if len(examples) >= limit or judge.exhausted:
            break
        context = similar_passages(question, chunks, 3)
        if judge.answerable(question, context) is False:
            ids = [c.id for c in chunks if c.text in context]
            examples.append(Example(question, ABSTENTION_ANSWER, NEAR_MISS, ids, item["entities"]))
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

def _complete(example: Example, forms: dict[str, str]) -> bool:
    """Scarta le risposte troppo povere per la forma del loro tipo: una
    risposta "elenco" in poche parole ha perso dei passaggi."""
    if forms.get(example.type) == "elenco":
        return len(example.answer.split()) >= MIN_LIST_ANSWER_WORDS
    return True


def _record(example: Example, chunks: dict[int, Chunk], all_chunks: list[Chunk], rng: random.Random) -> dict:
    """L'esempio in formato chat, con i brani d'origine, il brano più simile
    di un altro documento (spesso una versione diversa della stessa regola:
    il modello impara a scegliere quello giusto) e alcuni simili come
    distrazione, mescolati. Le domande quasi vere hanno solo brani che non
    rispondono."""
    origin = [chunks[i] for i in example.chunks if i in chunks]
    passages = [c.text for c in origin]
    if origin and example.type != NEAR_MISS:
        sources = {c.source for c in origin}
        passages += [t for t in similar_passages(origin[0].text, [c for c in all_chunks if c.source not in sources], 1)
                     if t not in passages]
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
