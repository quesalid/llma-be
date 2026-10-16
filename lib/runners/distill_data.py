"""
    Dati sintetici della distillazione: il teacher legge i brani del corpus e
    scrive coppie domanda/risposta ancorate al testo, che diventano esempi di
    addestramento per lo student.

    Le coppie si accodano a un file JSONL nel formato dei casi reali
    ({"messages": [...]}, più il brano d'origine). Un file di stato accanto
    tiene i brani già elaborati e i token consumati: dopo una pausa la
    generazione riparte dal primo brano non elaborato senza pagare di nuovo
    il teacher, e la spesa resta entro il budget anche tra una ripresa e
    l'altra.

    Un rerun crea un job nuovo, con una cartella nuova: adopt_previous_attempt
    riprende coppie e spesa dal tentativo precedente della stessa pipeline,
    ma solo se l'impronta della generazione (documenti, teacher, prompt,
    temperatura) è la stessa. Altrimenti quelle coppie non sarebbero più
    valide e si riparte da zero.
"""
import hashlib
import json
import math
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode
from lib.runners.abstention import CONTEXT_PASSAGES, similar_passages
from lib.runners.rag_documents import Chunk
from lib.runners.rag_prompt import with_context
from lib.teacher import TeacherClient

# Coppie per brano: oltre, le domande tendono a ripetersi.
MAX_PAIRS_PER_CHUNK = 5
# Brani troppo brevi (titoli, intestazioni di pagina) non bastano per domande sensate.
MIN_CHUNK_WORDS = 30

SYSTEM_PROMPT = (
    "Prepari dati di addestramento per un assistente che risponde usando una documentazione. Dato un brano, scrivi "
    "domande che un utente potrebbe realmente porre e le risposte corrette, basate esclusivamente sul brano. "
    "Le risposte devono essere complete, precise e comprensibili da sole: non citare \"il brano\" o \"il "
    "testo\". Scrivi nella lingua del brano. Rispondi solo con JSON nel formato "
    '{"coppie": [{"domanda": "...", "risposta": "..."}]}.'
)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class GenerationResult:
    pairs: int
    chunks_used: int
    unparsable_replies: int
    stopped_by_budget: bool


def parse_pairs(reply: str) -> list[tuple[str, str]]:
    """Le coppie della risposta del teacher, tollerando blocchi ```json,
    testo intorno all'oggetto e chiavi in inglese. [] se illeggibile."""
    text = _FENCE.sub("", reply.strip())
    candidates = []
    for opening, closing in (("{", "}"), ("[", "]")):
        start, end = text.find(opening), text.rfind(closing)
        if start != -1 and end > start:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            items = data
        else:
            items = next((data[k] for k in ("coppie", "pairs", "items", "qa") if isinstance(data.get(k), list)), [])
        pairs = []
        for item in items:
            if not isinstance(item, dict):
                continue
            question = item.get("domanda") or item.get("question")
            answer = item.get("risposta") or item.get("answer")
            if isinstance(question, str) and isinstance(answer, str) and question.strip() and answer.strip():
                pairs.append((question.strip(), answer.strip()))
        if pairs:
            return pairs
    return []


def generate_pairs(
    teacher: TeacherClient,
    chunks: list[Chunk],
    target: int,
    output_path: Path,
    state_path: Path,
    *,
    temperature: float | None,
    budget_eur: float | None,
    fingerprint: str | None = None,
    on_progress=None,
) -> GenerationResult:
    """Genera fino a target coppie accodandole a output_path. on_progress(fatte, totale)."""
    usable = [c for c in chunks if len(c.text.split()) >= MIN_CHUNK_WORDS]
    if not usable:
        raise RunRejected(
            JobErrorCode.missing_training_data,
            f"Nessun brano abbastanza lungo (almeno {MIN_CHUNK_WORDS} parole) nei documenti del corpus: servono "
            "PDF con testo, .txt o .md.",
        )
    per_chunk = max(1, min(MAX_PAIRS_PER_CHUNK, math.ceil(target / len(usable))))

    done_chunks = _restore_state(teacher, state_path)
    pairs = _count_pairs(output_path)
    unparsable = 0
    stopped_by_budget = False

    with open(output_path, "a", encoding="utf-8") as output:
        for chunk in usable:
            if pairs >= target:
                break
            if chunk.id in done_chunks:
                continue
            if budget_eur is not None and teacher.usage.cost_eur(teacher.option) >= budget_eur:
                stopped_by_budget = True
                break
            wanted = min(per_chunk, target - pairs)
            reply = teacher.chat(
                [{"role": "user", "content": _chunk_prompt(chunk, wanted)}],
                system=SYSTEM_PROMPT,
                max_tokens=300 * wanted + 200,
                temperature=temperature,
                json_mode=True,
            )
            generated = parse_pairs(reply)[:wanted]
            if not generated:
                unparsable += 1
            for question, answer in generated:
                record = {
                    "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
                    "source": chunk.source,
                    "chunk": chunk.id,
                }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            pairs += len(generated)
            # Anche un brano senza coppie leggibili è "fatto": riprovarlo alla
            # ripresa costerebbe di nuovo, probabilmente con lo stesso esito.
            done_chunks.add(chunk.id)
            _save_state(teacher, done_chunks, state_path, fingerprint)
            if on_progress is not None:
                on_progress(min(pairs, target), target)

    return GenerationResult(
        pairs=pairs, chunks_used=len(done_chunks), unparsable_replies=unparsable, stopped_by_budget=stopped_by_budget
    )


def _chunk_prompt(chunk: Chunk, wanted: int) -> str:
    return (
        f"Scrivi {wanted} coppie domanda/risposta diverse tra loro sul brano seguente.\n\n"
        f'Brano (da {chunk.source}):\n"""\n{chunk.text}\n"""'
    )


def _count_pairs(output_path: Path) -> int:
    if not output_path.exists():
        return 0
    return sum(1 for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip())


def _restore_state(teacher: TeacherClient, state_path: Path) -> set[int]:
    """Brani già elaborati; ripristina anche i token consumati prima della pausa."""
    if not state_path.exists():
        return set()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    teacher.usage.requests = state["requests"]
    teacher.usage.input_tokens = state["inputTokens"]
    teacher.usage.output_tokens = state["outputTokens"]
    return set(state["doneChunks"])


def _save_state(teacher: TeacherClient, done_chunks: set[int], state_path: Path, fingerprint: str | None) -> None:
    usage = teacher.usage
    state_path.write_text(
        json.dumps(
            {
                "requests": usage.requests,
                "inputTokens": usage.input_tokens,
                "outputTokens": usage.output_tokens,
                "doneChunks": sorted(done_chunks),
                "fingerprint": fingerprint,
            }
        ),
        encoding="utf-8",
    )


def generation_fingerprint(teacher: TeacherClient, chunks: list[Chunk], temperature: float | None) -> str:
    """Impronta di ciò che determina le coppie generate: se cambia (un PDF
    sostituito, un altro teacher o modello, il prompt, la temperatura) le
    coppie di un tentativo precedente non valgono più."""
    material = {
        "teacher": teacher.option.value,
        "model": teacher.model,
        "prompt": SYSTEM_PROMPT,
        "temperature": temperature,
        "chunks": [hashlib.sha256(c.text.encode("utf-8")).hexdigest() for c in chunks],
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()


def adopt_previous_attempt(
    run_dir: Path,
    pipeline_id: str,
    fingerprint: str,
    output_path: Path,
    state_path: Path,
    output_name: str,
    state_relative_path: str,
) -> str | None:
    """Copia coppie e stato dal tentativo precedente più recente della
    distillazione di questa pipeline (cartelle sorelle in data/runs), se ha
    la stessa impronta. Ritorna l'id del job ripreso, None se nessuno. Solo
    a un avvio da zero: dopo una pausa il job ha già il suo stato."""
    if output_path.exists() or state_path.exists():
        return None
    candidates = []
    for sibling in run_dir.parent.iterdir():
        if sibling == run_dir or not (sibling / "spec.json").is_file():
            continue
        previous_state = sibling / state_relative_path
        try:
            spec = json.loads((sibling / "spec.json").read_text(encoding="utf-8"))
            state = json.loads(previous_state.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            spec.get("pipeline_id") == pipeline_id
            and spec.get("phase_type") == "distillation"
            and state.get("fingerprint") == fingerprint
            and (sibling / output_name).is_file()
        ):
            candidates.append((previous_state.stat().st_mtime, sibling))
    if not candidates:
        return None
    _, previous = max(candidates)
    shutil.copyfile(previous / output_name, output_path)
    shutil.copyfile(previous / state_relative_path, state_path)
    return previous.name


def training_pairs(output_path: Path, target: int) -> Path:
    """Il file da cui addestrare: le prime target coppie. Un tentativo
    ripreso con num_synthetic_prompts poi ridotto ne può avere di più."""
    lines = [line for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) <= target:
        return output_path
    trimmed = output_path.with_name("training.jsonl")
    trimmed.write_text("\n".join(lines[:target]) + "\n", encoding="utf-8")
    return trimmed


def add_retrieved_context(pairs_path: Path, chunks: list[Chunk], share: float, seed: int, output_path: Path) -> Path:
    """Le coppie in output_path, una quota share delle quali con il proprio
    brano d'origine come contesto, mescolato a brani simili che non
    rispondono (nel formato del RAG, lib.runners.rag_prompt). Le altre
    restano senza contesto: il modello impara sia a cercare la risposta nei
    brani sia a ricordarla da solo."""
    by_id = {c.id: c for c in chunks}
    rng = random.Random(seed)
    lines = []
    for line in pairs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        source = by_id.get(record.get("chunk"))
        if source is not None and rng.random() < share:
            question = record["messages"][0]["content"]
            passages = [source.text, *similar_passages(question, chunks, CONTEXT_PASSAGES - 1, exclude=source.id)]
            rng.shuffle(passages)
            record["messages"] = [*with_context(record["messages"][:1], passages), *record["messages"][1:]]
            record["withContext"] = True
        lines.append(json.dumps(record, ensure_ascii=False))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
