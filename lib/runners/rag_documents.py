"""
    Documenti del corpus per il RAG: estrazione del testo, divisione in
    frammenti (chunk) e domande di prova per misurare il recupero. Niente
    torch qui: il modello di embedding entra solo in lib.runners.rag_index.

    Formati indicizzati:
    - .pdf: testo estratto pagina per pagina (pypdf; i PDF fatti di sole
      immagini, senza testo, non producono nulla: servirebbe l'OCR);
    - .txt, .md: testo così com'è;
    - .jsonl: ogni conversazione dei casi reali diventa un documento
      "Domanda/Risposta", così anche quei fatti sono recuperabili.
"""
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from lib.runners.sft_data import conversation_from_record

TEXT_SUFFIXES = {".txt", ".md"}
# Una frase usata come domanda di prova deve essere abbastanza specifica da
# identificare il proprio frammento.
MIN_PROBE_WORDS = 8
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    """Un frammento di documento, unità dell'indice RAG e dei brani dati al teacher."""

    id: int
    source: str
    text: str
    # Il percorso dei titoli della sezione da cui viene (chunk_mode "sezioni",
    # vedi lib.runners.rag_sections); vuoto per i frammenti a finestra.
    section: str = ""


@dataclass
class Document:
    source: str  # nome del file (per i jsonl anche la riga), mostrato con i risultati
    text: str


def extract_documents(paths: list[Path]) -> tuple[list[Document], list[str]]:
    """(documenti, file saltati perché di formato non supportato o senza testo)."""
    documents: list[Document] = []
    skipped: list[str] = []
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            extracted = [Document(path.name, _pdf_text(path))]
        elif suffix in TEXT_SUFFIXES:
            extracted = [Document(path.name, path.read_text(encoding="utf-8", errors="replace"))]
        elif suffix == ".jsonl":
            extracted = _jsonl_documents(path)
        else:
            extracted = []
        extracted = [d for d in extracted if d.text.strip()]
        if extracted:
            documents.extend(extracted)
        else:
            skipped.append(path.name)
    return documents, skipped


def _pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def _jsonl_documents(path: Path) -> list[Document]:
    documents = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            conversation = conversation_from_record(json.loads(line))
        except json.JSONDecodeError:
            conversation = None
        if conversation is None:
            continue
        labels = {"system": "Contesto", "user": "Domanda", "assistant": "Risposta"}
        text = "\n".join(f"{labels[m['role']]}: {m['content']}" for m in conversation)
        documents.append(Document(f"{path.name}#{line_number}", text))
    return documents


def token_windows(token_count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Intervalli [inizio, fine) di frammenti da `size` token che si
    sovrappongono di `overlap`: una frase tagliata a metà tra due frammenti
    resta intera almeno in uno dei due."""
    if token_count == 0:
        return []
    step = max(1, size - overlap)
    windows = []
    start = 0
    while True:
        end = min(start + size, token_count)
        windows.append((start, end))
        if end == token_count:
            return windows
        start += step


def probe_sentence(text: str) -> str | None:
    """Una frase del frammento da usare come domanda di prova: la più lunga,
    perché è la più specifica. None se nessuna è abbastanza lunga."""
    sentences = [s.strip() for s in _SENTENCE_END.split(" ".join(text.split()))]
    candidates = [s for s in sentences if len(s.split()) >= MIN_PROBE_WORDS]
    return max(candidates, key=len) if candidates else None


def sample_probes(chunks: list[str], sample_size: int, seed: int = 42) -> list[tuple[int, str]]:
    """(indice del frammento, frase di prova) per un campione di frammenti."""
    indices = list(range(len(chunks)))
    random.Random(seed).shuffle(indices)
    probes = []
    for index in indices:
        sentence = probe_sentence(chunks[index])
        if sentence is not None:
            probes.append((index, sentence))
        if len(probes) == sample_size:
            break
    return probes
