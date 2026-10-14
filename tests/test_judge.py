import json

import pytest

from lib.runners.judge import Judge, parse_verdict
from lib.teacher import TeacherClient, TeacherModelOption


class FakeTeacher(TeacherClient):
    """Risponde con le risposte preparate, in ordine, e registra i prompt."""

    def __init__(self, replies: list[str], tokens_per_call: int = 0):
        super().__init__(TeacherModelOption.mistral_large, "chiave")
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.tokens_per_call = tokens_per_call

    def chat(self, messages, system=None, max_tokens=4096, temperature=None, json_mode=False):
        self.prompts.append(messages[-1]["content"])
        self._count(self.tokens_per_call, 0)
        return self.replies.pop(0)


def reply(**verdict) -> str:
    return json.dumps(verdict)


def test_grade_reads_correctness_faithfulness_and_abstention():
    teacher = FakeTeacher([reply(si_astiene=False, corretta=True, fedele=False)])

    grade = Judge(teacher).grade("Interno IT?", "È il 107, dice Elena.", "107", ["Interno IT: 107"])

    assert (grade.correct, grade.faithful, grade.abstained) == (True, False, False)
    assert "Risposta attesa (riferimento): 107" in teacher.prompts[0]
    assert "[1] Interno IT: 107" in teacher.prompts[0]


def test_without_expected_answer_only_abstaining_is_correct():
    teacher = FakeTeacher([reply(si_astiene=True), reply(si_astiene=False)])
    judge = Judge(teacher)

    assert judge.grade("Interno marketing?", "Non dispongo di questa informazione.", None, None).correct is True
    assert judge.grade("Interno marketing?", "È il 112.", None, None).correct is False
    assert "NON ha risposta" in teacher.prompts[0]
    # Senza RAG non si chiede la fedeltà ai brani.
    assert "fedele" not in teacher.prompts[0]


def test_abstaining_on_an_answerable_question_is_never_correct():
    teacher = FakeTeacher([reply(si_astiene=True, corretta=True)])

    grade = Judge(teacher).grade("Chi sostituisce la responsabile IT?", "Non dispongo di questa informazione.", "Fabio Serra", None)

    assert (grade.abstained, grade.correct) == (True, False)


def test_comparison_is_asked_in_both_orders():
    # Primo ordine: vince A (= la prima risposta); secondo ordine: vince B (= ancora la prima).
    teacher = FakeTeacher([reply(migliore="A"), reply(migliore="B")])

    assert Judge(teacher).compare("Interno IT?", "107", "È il 107.", "Non lo so.") == 1.0
    assert "Risposta A: È il 107." in teacher.prompts[0]
    assert "Risposta A: Non lo so." in teacher.prompts[1]


@pytest.mark.parametrize(
    "verdicts, expected",
    [
        (["A", "A"], 0.5),  # preferenza per la posizione, non per la risposta
        (["pari", "B"], 0.75),
        (["B", "A"], 0.0),
    ],
)
def test_comparison_outcomes(verdicts, expected):
    teacher = FakeTeacher([reply(migliore=v) for v in verdicts])

    assert Judge(teacher).compare("D", "R", "prima", "seconda") == expected


def test_unreadable_replies_are_skipped_and_counted():
    teacher = FakeTeacher(["non so giudicare", reply(migliore="B")])
    judge = Judge(teacher)

    assert judge.compare("D", "R", "prima", "seconda") == 1.0  # vale il verdetto leggibile
    assert judge.unreadable_replies == 1


def test_judge_stops_at_the_budget():
    # Mistral Large: 1M token in ingresso costano qualche euro, ben oltre 0,01 €.
    teacher = FakeTeacher([reply(si_astiene=False, corretta=True)] * 3, tokens_per_call=1_000_000)
    judge = Judge(teacher, budget_eur=0.01)

    assert judge.grade("D", "R", "R", None) is not None
    assert judge.exhausted
    assert judge.grade("D", "R", "R", None) is None
    assert len(teacher.prompts) == 1


def test_unanswerable_questions_from_the_teacher():
    teacher = FakeTeacher(['```json\n{"domande": ["Interno del marketing?", "", "Chi dirige la ricerca?"]}\n```'])

    questions = Judge(teacher).unanswerable_questions([("Interno IT?", "107")], 3)

    assert questions == ["Interno del marketing?", "Chi dirige la ricerca?"]
    assert "- D: Interno IT?" in teacher.prompts[0]


def test_parse_verdict_tolerates_text_around_the_json():
    assert parse_verdict('Ecco il giudizio: {"corretta": true} spero vada bene') == {"corretta": True}
    assert parse_verdict("[1, 2]") is None
    assert parse_verdict("niente") is None
