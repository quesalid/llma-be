"""
    Genera il corpus tecnico in docs/corpus-tecnico/corpus/ e lo verifica.

    Uso (dalla radice di llma-be):  .venv/Scripts/python docs/corpus-tecnico/genera_corpus.py

    Produce:
    - i documenti (PDF e Markdown) da documenti.py;
    - casi-reali-tecnici.jsonl: i casi per il fine-tuning (domande.CASI);
    - benchmark-tecnico.jsonl: le domande con risposta (con "category") e
      quelle senza risposta ("unanswerable": true, category "senza_risposta").
    Verifica che:
    - ogni dato critico (numeri, nomi propri) delle risposte attese compaia
      nel corpus;
    - nessuna parola chiave delle domande senza risposta compaia nel corpus;
    - nessuna domanda del benchmark sia anche un caso di addestramento.
    Da caricare nella pipeline: tutti i file della cartella corpus/.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

from reportlab import rl_config  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

import documenti  # noqa: E402
from domande import BENCHMARK, CASI, SENZA_RISPOSTA  # noqa: E402
from fatti import AZIENDA  # noqa: E402
from lib.runners.answer_scoring import critical_tokens, normalize_tokens  # noqa: E402

OUT = HERE / "corpus"
# PDF identici a parità di contenuto (senza data di creazione e identificativi
# casuali): rigenerare non cambia i file se i fatti non cambiano.
rl_config.invariant = 1
FONTS = "C:/Windows/Fonts/"


def write_pdf(doc: dict, path: Path) -> None:
    pdfmetrics.registerFont(TTFont("Arial", FONTS + "arial.ttf"))
    pdfmetrics.registerFont(TTFont("Arial-Bold", FONTS + "arialbd.ttf"))
    body = ParagraphStyle("body", fontName="Arial", fontSize=10, leading=14, spaceAfter=6)
    cell = ParagraphStyle("cell", fontName="Arial", fontSize=8.5, leading=11)
    title = ParagraphStyle("title", fontName="Arial-Bold", fontSize=16, leading=20, spaceAfter=4)
    subtitle = ParagraphStyle("subtitle", fontName="Arial", fontSize=9.5, textColor=colors.grey, spaceAfter=12)
    heading = ParagraphStyle("heading", fontName="Arial-Bold", fontSize=12, leading=16, spaceBefore=10, spaceAfter=4)

    story = [Paragraph(doc["titolo"], title), Paragraph(doc["sottotitolo"], subtitle)]
    for section_title, blocks in doc["sezioni"]:
        story.append(Paragraph(section_title, heading))
        for block in blocks:
            if isinstance(block, list):
                table = Table([[Paragraph(str(c), cell) for c in row] for row in block], repeatRows=1)
                table.setStyle(TableStyle([
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8BEC6")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6EDF5")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]))
                story += [table, Spacer(1, 6)]
            else:
                story.append(Paragraph(block, body))

    def footer(canvas, pdf):
        canvas.saveState()
        canvas.setFont("Arial", 8)
        canvas.drawString(2 * cm, 1.2 * cm, f"{AZIENDA} – documento fittizio a scopo di test")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Pagina {pdf.page}")
        canvas.restoreState()

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm, title=doc["titolo"], author=AZIENDA).build(
        story, onFirstPage=footer, onLaterPages=footer)


def write_markdown(doc: dict, path: Path) -> None:
    lines = [f"# {doc['titolo']}", "", f"_{doc['sottotitolo']}_", ""]
    for section_title, blocks in doc["sezioni"]:
        lines += [f"## {section_title}", ""]
        for block in blocks:
            if isinstance(block, list):
                lines.append("| " + " | ".join(block[0]) + " |")
                lines.append("|" + "---|" * len(block[0]))
                lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in block[1:]]
            else:
                lines.append(block)
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def corpus_text() -> str:
    from pypdf import PdfReader

    texts = []
    for path in sorted(OUT.iterdir()):
        if path.suffix == ".pdf":
            texts.append("\n".join(p.extract_text() or "" for p in PdfReader(path).pages))
        elif "benchmark" not in path.name:
            texts.append(path.read_text(encoding="utf-8"))
    return "\n".join(texts)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    docs = documenti.tutti()
    expected = {d["file"] for d in docs} | {"casi-reali-tecnici.jsonl", "benchmark-tecnico.jsonl"}
    for stale in [p for p in OUT.iterdir() if p.name not in expected]:
        stale.unlink()
    for doc in docs:
        try:
            (write_pdf if doc["file"].endswith(".pdf") else write_markdown)(doc, OUT / doc["file"])
        except PermissionError:
            sys.exit(f"{doc['file']} è aperto in un altro programma: chiudilo e rilancia.")

    with open(OUT / "casi-reali-tecnici.jsonl", "w", encoding="utf-8", newline="\n") as file:
        for turns in CASI:
            messages = [m for q, a in turns for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]
            file.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
    with open(OUT / "benchmark-tecnico.jsonl", "w", encoding="utf-8", newline="\n") as file:
        for question, answer, category in BENCHMARK:
            file.write(json.dumps({"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
                                   "category": category}, ensure_ascii=False) + "\n")
        for question, _ in SENZA_RISPOSTA:
            file.write(json.dumps({"messages": [{"role": "user", "content": question}], "unanswerable": True,
                                   "category": "senza_risposta"}, ensure_ascii=False) + "\n")

    # Verifiche.
    text = corpus_text()
    lower = " ".join(text.lower().split())
    tokens = set(normalize_tokens(text))
    problems = []
    for question, answer, _ in BENCHMARK:
        missing = (critical_tokens(answer) - set(normalize_tokens(question))) - tokens
        if missing:
            problems.append(f"risposta con dati assenti dal corpus {sorted(missing)}: {question}")
    for question, words in SENZA_RISPOSTA:
        # A parole intere: "p5" non deve trovare "IP55".
        found = [w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", lower)]
        if found:
            problems.append(f"domanda 'senza risposta' forse con risposta ({found}): {question}")
    case_questions = {q.lower() for turns in CASI for q, _ in turns}
    problems += [f"domanda del benchmark anche nei casi: {q}" for q, _, _ in BENCHMARK if q.lower() in case_questions]

    categories: dict[str, int] = {}
    for _, _, category in BENCHMARK:
        categories[category] = categories.get(category, 0) + 1
    files = sorted(p.name for p in OUT.iterdir())
    print(f"{len(files)} file in {OUT.relative_to(ROOT)}: {', '.join(files)}")
    print(f"benchmark: {len(BENCHMARK)} con risposta {categories}, {len(SENZA_RISPOSTA)} senza risposta; "
          f"{len(CASI)} casi di addestramento; corpus di circa {len(text.split())} parole")
    if problems:
        print("\nPROBLEMI:\n- " + "\n- ".join(problems))
        sys.exit(1)
    print("verifiche superate")


if __name__ == "__main__":
    main()
