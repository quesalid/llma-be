"""
    Esempi di astensione per l'addestramento: domande plausibili nell'ambito
    del corpus ma senza risposta nei documenti, con risposta ABSTENTION_ANSWER.
    Senza questi esempi un modello addestrato solo su domande con risposta
    inventa sempre (astensione corretta allo 0% in valutazione).

    Le domande le scrive il teacher (lib.runners.judge.Judge) a partire dalle
    coppie già generate; ognuna è verificata sui brani del corpus più simili
    e scartata se questi rispondono, perché il teacher vede solo un campione.
"""
import json
import re
from pathlib import Path

from lib.runners.judge import Judge
from lib.runners.rag_documents import Chunk

ABSTENTION_ANSWER = "Non dispongo di questa informazione."
# Domande per richiesta al teacher: oltre, tendono a somigliarsi.
QUESTIONS_PER_REQUEST = 10
VERIFY_PASSAGES = 3
_WORD = re.compile(r"\w{3,}")


def generate_abstention_examples(
    judge: Judge,
    examples: list[tuple[str, str]],
    chunks: list[Chunk],
    count: int,
    output_path: Path,
) -> tuple[int, int]:
    """Scrive in output_path fino a count esempi di astensione (formato chat
    come le coppie sintetiche). (scritti, scartati). Un file già presente
    (ripresa del run) si riusa così com'è."""
    if output_path.exists():
        return sum(1 for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()), 0
    kept: list[str] = []
    discarded: list[str] = []
    # Qualche richiesta in più per compensare le domande scartate.
    for _ in range(2 * -(-count // QUESTIONS_PER_REQUEST)):
        if len(kept) >= count or judge.exhausted:
            break
        wanted = min(QUESTIONS_PER_REQUEST, count - len(kept))
        for question in judge.unanswerable_questions(examples, wanted, avoid=kept + discarded):
            if len(kept) >= count:
                break
            if question in kept or question in discarded:
                continue
            if judge.answerable(question, similar_passages(question, chunks, VERIFY_PASSAGES)) is False:
                kept.append(question)
            else:
                discarded.append(question)
                print(f"Scartata (il corpus risponde o verifica non riuscita): {question}", flush=True)
    write_abstention_examples(kept, output_path)
    return len(kept), len(discarded)


def write_abstention_examples(questions: list[str], output_path: Path) -> Path:
    """Gli esempi di addestramento (formato chat): ogni domanda con ABSTENTION_ANSWER."""
    output_path.write_text(
        "".join(
            json.dumps(
                {
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ABSTENTION_ANSWER}],
                    "abstention": True,
                },
                ensure_ascii=False,
            )
            + "\n"
            for q in questions
        ),
        encoding="utf-8",
    )
    return output_path


def read_questions(path: Path) -> list[str]:
    """Le domande di un file di esempi di astensione."""
    return [json.loads(line)["messages"][0]["content"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def same_question(a: str, b: str) -> bool:
    return _WORD.findall(a.lower()) == _WORD.findall(b.lower())


def similar_passages(question: str, chunks: list[Chunk], k: int) -> list[str]:
    """I k brani con più parole in comune con la domanda (basta per la
    verifica: una domanda con risposta nel corpus ne condivide i termini)."""
    words = set(_WORD.findall(question.lower()))
    scored = sorted(chunks, key=lambda c: -len(words & set(_WORD.findall(c.text.lower()))))
    return [c.text for c in scored[:k]]
