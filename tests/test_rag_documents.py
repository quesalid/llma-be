import json

import pytest

from lib.runners.rag_documents import extract_documents, probe_sentence, sample_probes, token_windows


def test_extracts_text_markdown_and_jsonl_conversations(tmp_path):
    (tmp_path / "policy.txt").write_text("Le ferie si chiedono con dieci giorni di anticipo.", encoding="utf-8")
    (tmp_path / "manuale.md").write_text("# Manuale\nIl magazzino apre alle otto.", encoding="utf-8")
    (tmp_path / "casi.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"prompt": "Interno vendite?", "completion": "102"}),
                "riga non valida",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "foto.png").write_bytes(b"\x89PNG")

    documents, skipped = extract_documents(sorted(tmp_path.iterdir()))

    assert [d.source for d in documents] == ["casi.jsonl#1", "manuale.md", "policy.txt"]
    assert documents[0].text == "Domanda: Interno vendite?\nRisposta: 102"
    assert skipped == ["foto.png"]


def test_extracts_pdf_text(tmp_path):
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(tmp_path / "regolamento.pdf"))
    pdf.drawString(72, 720, "Il badge va restituito al termine del rapporto di lavoro.")
    pdf.save()

    documents, skipped = extract_documents([tmp_path / "regolamento.pdf"])

    assert skipped == []
    assert "badge va restituito" in documents[0].text


@pytest.mark.parametrize(
    ("count", "size", "overlap", "windows"),
    [
        (0, 10, 2, []),
        (5, 10, 2, [(0, 5)]),
        (10, 10, 2, [(0, 10)]),
        (25, 10, 2, [(0, 10), (8, 18), (16, 25)]),
    ],
)
def test_token_windows_overlap_and_cover_everything(count, size, overlap, windows):
    assert token_windows(count, size, overlap) == windows


def test_probe_is_the_longest_specific_sentence():
    text = "Breve. Il magazzino centrale di Bologna apre alle otto e chiude alle diciotto. Fine."

    assert probe_sentence(text) == "Il magazzino centrale di Bologna apre alle otto e chiude alle diciotto."
    assert probe_sentence("Troppo corta. Anche questa.") is None


def test_probes_are_a_reproducible_sample():
    chunks = [f"Questa è la frase numero {i} del documento di prova aziendale." for i in range(20)]

    first = sample_probes(chunks, 5)

    assert len(first) == 5
    assert first == sample_probes(chunks, 5)
    assert all(sentence == chunks[index] for index, sentence in first)
