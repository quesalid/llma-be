"""
    Esempi di addestramento supervisionato (SFT) dai file JSONL del corpus.

    Una riga = una conversazione, in uno dei due formati:
    - chat: {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}
    - coppia: {"prompt": "...", "completion": "..."}  (diventa user -> assistant)
    Il modello impara solo le risposte "assistant". Le righe non valide si
    scartano e si contano: un file con qualche riga rotta non deve bloccare
    l'addestramento, ma se non resta abbastanza materiale il run si ferma.
"""
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode

ROLES = {"system", "user", "assistant"}
MIN_EXAMPLES = 10
EVAL_FRACTION = 0.1


@dataclass
class SftDataset:
    train: list[list[dict]]
    eval: list[list[dict]]
    skipped_lines: int = 0
    source_files: list[str] = field(default_factory=list)


def conversation_from_record(record) -> list[dict] | None:
    """La conversazione normalizzata, None se il record non è utilizzabile."""
    if not isinstance(record, dict):
        return None
    if "messages" in record:
        messages = record["messages"]
    elif isinstance(record.get("prompt"), str) and isinstance(record.get("completion"), str):
        messages = [
            {"role": "user", "content": record["prompt"]},
            {"role": "assistant", "content": record["completion"]},
        ]
    else:
        return None

    if not isinstance(messages, list):
        return None
    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role, content = message.get("role"), message.get("content")
        if role not in ROLES or not isinstance(content, str) or not content.strip():
            return None
        normalized.append({"role": role, "content": content})
    # Serve almeno una risposta da imparare, e che non sia la prima battuta.
    has_answer = any(m["role"] == "assistant" for m in normalized[1:])
    return normalized if has_answer else None


def load_sft_dataset(paths: list[Path], seed: int = 42) -> SftDataset:
    conversations: list[list[dict]] = []
    skipped = 0
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                conversation = conversation_from_record(json.loads(line))
            except json.JSONDecodeError:
                conversation = None
            if conversation is None:
                skipped += 1
            else:
                conversations.append(conversation)

    if len(conversations) < MIN_EXAMPLES:
        found = ", ".join(p.name for p in paths) or "nessun file .jsonl"
        raise RunRejected(
            JobErrorCode.missing_training_data,
            f"Servono almeno {MIN_EXAMPLES} esempi validi di conversazione nei file .jsonl del corpus, "
            f"trovati {len(conversations)} ({found}; righe scartate: {skipped}).",
        )

    # Mescolamento con seed fisso: stessa divisione train/eval alla ripresa
    # dopo una pausa, altrimenti la metrica di valutazione cambierebbe base.
    random.Random(seed).shuffle(conversations)
    eval_size = max(1, round(len(conversations) * EVAL_FRACTION))
    return SftDataset(
        train=conversations[eval_size:],
        eval=conversations[:eval_size],
        skipped_lines=skipped,
        source_files=[p.name for p in paths],
    )
