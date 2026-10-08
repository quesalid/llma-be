import json

from lib.runners.abstention import (
    ABSTENTION_ANSWER,
    generate_abstention_examples,
    read_questions,
    same_question,
    similar_passages,
)
from lib.runners.judge import Judge
from lib.runners.rag_documents import Chunk
from tests.test_judge import FakeTeacher

CHUNKS = [
    Chunk(0, "org.pdf", "Il reparto IT è diretto da Elena Ricci, interno 107."),
    Chunk(1, "org.pdf", "Il reparto acquisti è diretto da Laura Bianchi, interno 101."),
    Chunk(2, "org.pdf", "La sede principale si trova a Bologna."),
]


def questions(*items: str) -> str:
    return json.dumps({"domande": list(items)})


def answers(value: bool) -> str:
    return json.dumps({"risponde": value})


def test_generated_questions_become_abstention_examples(tmp_path):
    teacher = FakeTeacher(
        [
            questions("Qual è l'interno del marketing?", "Chi dirige il reparto IT?"),
            answers(False),
            answers(True),  # il corpus risponde: scartata, se ne chiede un'altra
            questions("A che ora apre la mensa?"),
            answers(False),
        ]
    )
    output = tmp_path / "abstention.jsonl"

    written, discarded = generate_abstention_examples(Judge(teacher), [("Interno IT?", "107")], CHUNKS, 2, output)

    assert (written, discarded) == (2, 1)
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [r["messages"][1]["content"] for r in records] == [ABSTENTION_ANSWER] * 2
    assert read_questions(output) == ["Qual è l'interno del marketing?", "A che ora apre la mensa?"]
    # La verifica sulla domanda del reparto IT ha ricevuto il brano che risponde.
    assert "Elena Ricci" in teacher.prompts[2]


def test_asks_again_when_too_many_are_discarded(tmp_path):
    teacher = FakeTeacher(
        [
            questions("Chi dirige il reparto IT?"),
            answers(True),
            questions("Qual è l'interno del marketing?"),
            answers(False),
        ]
    )

    written, _ = generate_abstention_examples(Judge(teacher), [("D", "R")], CHUNKS, 1, tmp_path / "a.jsonl")

    assert written == 1
    # La seconda richiesta chiede di non ripetere la domanda scartata.
    assert "Chi dirige il reparto IT?" in teacher.prompts[2]


def test_existing_file_is_reused_on_resume(tmp_path):
    output = tmp_path / "abstention.jsonl"
    output.write_text(json.dumps({"messages": [{"role": "user", "content": "D"}, {"role": "assistant", "content": "R"}]}) + "\n")
    teacher = FakeTeacher([])

    assert generate_abstention_examples(Judge(teacher), [], CHUNKS, 5, output) == (1, 0)
    assert teacher.prompts == []


def test_similar_passages_share_the_question_terms():
    assert similar_passages("Chi dirige il reparto acquisti?", CHUNKS, 1) == [CHUNKS[1].text]


def test_same_question_ignores_case_and_punctuation():
    assert same_question("A che ora apre la mensa?", "a che ora apre la Mensa")
    assert not same_question("A che ora apre la mensa?", "A che ora chiude la mensa?")
