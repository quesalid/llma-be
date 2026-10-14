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
