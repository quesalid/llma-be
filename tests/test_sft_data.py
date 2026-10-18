import json

import pytest

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode
from lib.runners.sft_data import MIN_EXAMPLES, conversation_from_record, load_sft_dataset


def chat(question: str, answer: str) -> dict:
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def write_jsonl(path, records) -> None:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in records), encoding="utf-8")


def test_accepts_chat_and_prompt_completion_formats():
    assert conversation_from_record(chat("Q", "A")) == chat("Q", "A")["messages"]
    assert conversation_from_record({"prompt": "Q", "completion": "A"}) == [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A"},
    ]


@pytest.mark.parametrize(
    "record",
    [
        {"messages": [{"role": "user", "content": "senza risposta"}]},
        {"messages": [{"role": "assistant", "content": "solo risposta iniziale"}]},
        {"messages": [{"role": "user", "content": "Q"}, {"role": "tool", "content": "A"}]},
        {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "   "}]},
        {"text": "formato sconosciuto"},
        ["non", "un", "oggetto"],
    ],
)
def test_rejects_unusable_records(record):
    assert conversation_from_record(record) is None


def test_skips_broken_lines_and_splits_train_eval(tmp_path):
    good = [chat(f"domanda {i}", f"risposta {i}") for i in range(20)]
    write_jsonl(tmp_path / "casi.jsonl", [*good, "{non è json", {"text": "no"}])

    dataset = load_sft_dataset([tmp_path / "casi.jsonl"])

    assert dataset.skipped_lines == 2
    assert len(dataset.eval) == 2  # 10% di 20
    assert len(dataset.train) == 18
    # Stessa divisione a ogni caricamento: la ripresa dopo una pausa valuta sugli stessi esempi.
    assert load_sft_dataset([tmp_path / "casi.jsonl"]).eval == dataset.eval


def test_too_few_examples_is_a_clear_error(tmp_path):
    write_jsonl(tmp_path / "pochi.jsonl", [chat("Q", "A")] * (MIN_EXAMPLES - 1))

    with pytest.raises(RunRejected) as raised:
        load_sft_dataset([tmp_path / "pochi.jsonl"])

    assert raised.value.code == JobErrorCode.missing_training_data
    assert "pochi.jsonl" in raised.value.message


def test_no_jsonl_files_at_all():
    with pytest.raises(RunRejected) as raised:
        load_sft_dataset([])

    assert "nessun file .jsonl" in raised.value.message


def test_inherited_abstention_examples_are_capped(tmp_path):
    import pytest

    sft = pytest.importorskip("lib.runners.sft_finetune")
    casi = tmp_path / "casi.jsonl"
    casi.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"D{i}"}, {"role": "assistant", "content": "R"}]}) for i in range(40)), encoding="utf-8")
    abst = tmp_path / "abstention.jsonl"
    abst.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": "Non dispongo di questa informazione."}]}) for i in range(77)), encoding="utf-8")

    out = sft._capped_abstention([abst], [casi], tmp_path / "ripasso.jsonl")

    kept = out.read_text(encoding="utf-8").splitlines()
    # 20% del totale: 10 astensioni su 40 casi.
    assert len(kept) == 10


def test_cases_get_rag_context_only_when_the_passages_hold_the_answer():
    sft_finetune = pytest.importorskip("lib.runners.sft_finetune")
    from lib.runners.rag_documents import Chunk
    from lib.runners.rag_prompt import CONTEXT_INSTRUCTION

    chunks = [
        Chunk(0, "org.pdf", "Reparto IT. Il reparto IT è diretto da Elena Ricci, interno 107.", "Reparto IT"),
        Chunk(1, "ferie.md", "Le ferie si chiedono con 10 giorni di preavviso.", "Ferie"),
        Chunk(2, "acquisti.pdf", "Le richieste di acquisto passano dal gestionale.", "Acquisti"),
        Chunk(3, "sicurezza.pdf", "Il punto di raccolta è il parcheggio nord.", "Emergenze"),
    ]
    found = [{"role": "user", "content": "Chi dirige l'IT?"}, {"role": "assistant", "content": "Elena Ricci, interno 107."}]
    missing = [{"role": "user", "content": "Chi dirige il marketing?"}, {"role": "assistant", "content": "Paolo Verdi, interno 109."}]
    turns = [{"role": "user", "content": "Ciao"}, {"role": "assistant", "content": "Ciao, dimmi."}, *found]

    rows = sft_finetune.context_cases([found, missing, turns], chunks)

    assert len(rows) == 2  # il marketing non è nei brani: niente contesto inventato
    assert rows[0][0]["role"] == "system" and CONTEXT_INSTRUCTION in rows[0][0]["content"]
    assert "Elena Ricci, interno 107." in rows[0][0]["content"] and rows[0][-1] == found[-1]
    # Più turni: il contesto accompagna l'ultima domanda, i turni precedenti restano.
    assert [m["content"] for m in rows[1][1:]] == ["Ciao", "Ciao, dimmi.", "Chi dirige l'IT?", "Elena Ricci, interno 107."]


def test_case_answers_are_rewritten_complete_but_never_lose_data(tmp_path):
    sft_finetune = pytest.importorskip("lib.runners.sft_finetune")
    from lib.teacher import TeacherClient, TeacherModelOption

    class Teacher(TeacherClient):
        def __init__(self):
            super().__init__(TeacherModelOption.mistral_large, "k")
            self.calls = 0

        def chat(self, messages, system=None, max_tokens=4096, temperature=None, json_mode=False):
            self.calls += 1
            prompt = messages[-1]["content"]
            if "Chi dirige l'IT?" in prompt:
                return json.dumps({"risposta": "Il reparto IT è diretto da Elena Ricci, interno 107, al secondo piano."})
            return json.dumps({"risposta": "Va chiesta al responsabile."})  # perde il dato "10 giorni"

    def row(question, answer):
        return [{"role": "system", "content": "contesto"}, {"role": "user", "content": question},
                {"role": "assistant", "content": answer}]

    rows = [row("Chi dirige l'IT?", "Elena Ricci, interno 107."), row("Quanto preavviso per le ferie?", "10 giorni.")]
    teacher = Teacher()

    out, rewritten = sft_finetune.complete_answers(teacher, rows, tmp_path / "cache.jsonl", None)
    again = Teacher()
    resumed, _ = sft_finetune.complete_answers(again, rows, tmp_path / "cache.jsonl", None)

    assert rewritten == 1
    assert out[0][-1]["content"].endswith("al secondo piano.")
    assert out[1][-1]["content"] == "10 giorni."  # riscrittura scartata: mancava il dato
    assert resumed == out and again.calls == 0  # ripresa senza pagare di nuovo il teacher
