import json

import pytest

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode
from lib.runners.distill_data import generate_pairs, parse_pairs
from lib.runners.rag_documents import Chunk
from lib.runners.sft_data import load_sft_dataset
from lib.teacher import TeacherClient, TeacherModelOption

LONG_TEXT = " ".join(["Il magazzino centrale apre alle otto e chiude alle diciotto dal lunedì al venerdì."] * 4)


@pytest.mark.parametrize(
    "reply",
    [
        '{"coppie": [{"domanda": "Quando apre?", "risposta": "Alle otto."}]}',
        '```json\n{"coppie": [{"domanda": "Quando apre?", "risposta": "Alle otto."}]}\n```',
        'Ecco le coppie: {"pairs": [{"question": "Quando apre?", "answer": "Alle otto."}]} Spero sia utile.',
        '[{"domanda": "Quando apre?", "risposta": "Alle otto."}]',
    ],
)
def test_parse_pairs_tolerates_common_formats(reply):
    assert parse_pairs(reply) == [("Quando apre?", "Alle otto.")]


@pytest.mark.parametrize("reply", ["non è JSON", '{"coppie": [{"domanda": "", "risposta": "x"}]}', "{}"])
def test_parse_pairs_unreadable(reply):
    assert parse_pairs(reply) == []


class FakeTeacher(TeacherClient):
    """Risponde con `per_call` coppie numerate; 1000 token in ingresso e 200 in uscita a chiamata."""

    def __init__(self, per_call: int = 2):
        super().__init__(TeacherModelOption.mistral_large, "k")
        self.per_call = per_call
        self.calls = 0

    def chat(self, messages, system=None, max_tokens=4096, temperature=None, json_mode=False):
        self.calls += 1
        self._count(1000, 200)
        pairs = [{"domanda": f"D{self.calls}.{i}", "risposta": f"R{self.calls}.{i}"} for i in range(self.per_call)]
        return json.dumps({"coppie": pairs})


def chunks(n: int) -> list[Chunk]:
    return [Chunk(id=i, source="manuale.pdf", text=LONG_TEXT) for i in range(n)]


def test_generates_target_pairs_spread_over_chunks(tmp_path):
    teacher = FakeTeacher(per_call=5)
    output, state = tmp_path / "synthetic.jsonl", tmp_path / "state.json"

    result = generate_pairs(teacher, chunks(10), 12, output, state, temperature=0.9, budget_eur=None)

    assert result.pairs == 12
    assert teacher.calls == 6  # 2 coppie per brano (12 su 10 brani, arrotondato), su 6 brani
    dataset = load_sft_dataset([output])  # il file è nel formato dei casi reali
    assert len(dataset.train) + len(dataset.eval) == 12


def test_stops_at_budget(tmp_path):
    teacher = FakeTeacher(per_call=2)
    # Mistral Large: 1000 token in ingresso x 2 €/M + 200 in uscita x 6 €/M = 0.0032 € a chiamata.
    result = generate_pairs(
        teacher, chunks(10), 100, tmp_path / "s.jsonl", tmp_path / "st.json", temperature=None, budget_eur=0.01
    )

    assert result.stopped_by_budget
    assert teacher.calls == 4  # dopo 4 chiamate la spesa (0.0128 €) supera il budget
    assert result.pairs == 8


def test_resume_skips_chunks_already_paid_for(tmp_path):
    output, state = tmp_path / "s.jsonl", tmp_path / "st.json"
    first = FakeTeacher(per_call=2)
    generate_pairs(first, chunks(3), 4, output, state, temperature=None, budget_eur=None)  # brani 0 e 1

    second = FakeTeacher(per_call=2)
    result = generate_pairs(second, chunks(3), 6, output, state, temperature=None, budget_eur=None)

    assert second.calls == 1  # solo il brano 2
    assert result.pairs == 6
    assert second.usage.requests == 3  # i token della prima esecuzione restano contati per il budget


def test_short_chunks_are_not_enough(tmp_path):
    with pytest.raises(RunRejected) as raised:
        generate_pairs(
            FakeTeacher(), [Chunk(0, "a.pdf", "Pagina 3")], 10, tmp_path / "s", tmp_path / "t", temperature=None,
            budget_eur=None,
        )

    assert raised.value.code == JobErrorCode.missing_training_data


from lib.runners.distill_data import adopt_previous_attempt, generation_fingerprint, training_pairs  # noqa: E402

STATE = "checkpoints/generation_state.json"


def previous_attempt(runs_dir, job_id, pipeline_id, fingerprint, pairs):
    """Una cartella di run di distillazione interrotta, con `pairs` coppie già pagate."""
    run_dir = runs_dir / job_id
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "spec.json").write_text(json.dumps({"pipeline_id": pipeline_id, "phase_type": "distillation"}))
    lines = [json.dumps({"messages": [{"role": "user", "content": f"D{i}"}, {"role": "assistant", "content": "R"}]}) for i in range(pairs)]
    (run_dir / "synthetic.jsonl").write_text("\n".join(lines) + "\n")
    (run_dir / STATE).write_text(json.dumps({"requests": pairs, "inputTokens": 100, "outputTokens": 50, "doneChunks": list(range(pairs)), "fingerprint": fingerprint}))
    return run_dir


def new_attempt(runs_dir):
    run_dir = runs_dir / "nuovo"
    (run_dir / "checkpoints").mkdir(parents=True)
    return run_dir, run_dir / "synthetic.jsonl", run_dir / STATE


def adopt(run_dir, output, state, fingerprint, pipeline_id="p"):
    return adopt_previous_attempt(run_dir, pipeline_id, fingerprint, output, state, "synthetic.jsonl", STATE)


def test_rerun_adopts_the_previous_attempt_with_the_same_fingerprint(tmp_path):
    previous_attempt(tmp_path, "vecchio", "p", "impronta", pairs=8)
    run_dir, output, state = new_attempt(tmp_path)

    assert adopt(run_dir, output, state, "impronta") == "vecchio"

    teacher = FakeTeacher(per_call=2)
    result = generate_pairs(teacher, chunks(12), 10, output, state, temperature=None, budget_eur=None, fingerprint="impronta")
    # 8 coppie riprese: ne mancano 2, una per brano (10 coppie su 12 brani) -> 2 chiamate, non 5.
    assert teacher.calls == 2
    assert result.pairs == 10
    assert teacher.usage.requests == 10  # le 8 richieste del tentativo precedente restano contate


def test_changed_documents_or_teacher_start_from_scratch(tmp_path):
    previous_attempt(tmp_path, "vecchio", "p", "impronta-vecchia", pairs=8)
    previous_attempt(tmp_path, "altra-pipeline", "q", "impronta", pairs=8)
    run_dir, output, state = new_attempt(tmp_path)

    assert adopt(run_dir, output, state, "impronta") is None
    assert not output.exists()


def test_most_recent_matching_attempt_wins(tmp_path):
    import os

    older = previous_attempt(tmp_path, "primo", "p", "impronta", pairs=3)
    previous_attempt(tmp_path, "secondo", "p", "impronta", pairs=6)
    os.utime(older / STATE, (1, 1))
    run_dir, output, state = new_attempt(tmp_path)

    assert adopt(run_dir, output, state, "impronta") == "secondo"


def test_a_paused_job_keeps_its_own_state(tmp_path):
    previous_attempt(tmp_path, "vecchio", "p", "impronta", pairs=8)
    run_dir, output, state = new_attempt(tmp_path)
    output.write_text("")  # il job ha già cominciato

    assert adopt(run_dir, output, state, "impronta") is None


def test_fingerprint_changes_with_documents_teacher_and_temperature():
    base = generation_fingerprint(FakeTeacher(), chunks(2), 0.9)

    assert base == generation_fingerprint(FakeTeacher(), chunks(2), 0.9)
    assert base != generation_fingerprint(FakeTeacher(), chunks(3), 0.9)
    assert base != generation_fingerprint(FakeTeacher(), chunks(2), 0.5)
    other_teacher = FakeTeacher()
    other_teacher.option = TeacherModelOption.deepseek_v3
    assert base != generation_fingerprint(other_teacher, chunks(2), 0.9)


def test_training_uses_at_most_target_pairs(tmp_path):
    output = previous_attempt(tmp_path, "r", "p", "x", pairs=12) / "synthetic.jsonl"

    assert training_pairs(output, 20) == output
    trimmed = training_pairs(output, 10)
    assert len(trimmed.read_text().splitlines()) == 10
