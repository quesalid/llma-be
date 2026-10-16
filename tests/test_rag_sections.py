import re

import numpy as np
import pytest

from lib.runners.lexical import BM25, reciprocal_rank_fusion, tokenize
from lib.runners.rag_documents import Document
from lib.runners.rag_sections import split_sections

MANUAL = """Nordica – Manuale (documento di prova)
Pagina 1
1. Presentazione
L'azienda ha sede a Bologna.
3. Schede dei reparti
Nordica – Manuale (documento di prova)
Pagina 2
3.1 Reparto Acquisti
Responsabile: Laura Bianchi, interno 101.
3.7 Reparto IT
Per password e guasti dei PC rivolgersi a Elena Ricci, interno 107.
Nordica – Manuale (documento di prova)
Pagina 3
4. Come contattare i reparti
Gli indirizzi seguono lo schema nome.cognome@nordica.it.
"""


def test_sections_follow_the_headings_and_drop_page_headers():
    sections = split_sections(MANUAL)

    assert [s.path for s in sections] == [
        "1. Presentazione",
        "3. Schede dei reparti › 3.1 Reparto Acquisti",
        "3. Schede dei reparti › 3.7 Reparto IT",
        "4. Come contattare i reparti",
    ]
    assert sections[2].text == "Per password e guasti dei PC rivolgersi a Elena Ricci, interno 107."
    # Intestazioni e numeri di pagina ripetuti non finiscono nei brani.
    assert not any("Manuale" in s.text or "Pagina" in s.text for s in sections)
    assert sections[2].with_path().startswith("3. Schede dei reparti › 3.7 Reparto IT\n")


@pytest.mark.parametrize(
    "line", ["101", "3 giorni lavorativi.", "2. il modulo va firmato.", "12 mesi:", "16 A", "400 V trifase", "38 dB(A)"]
)
def test_numbers_and_sentences_are_not_headings(line):
    sections = split_sections(f"1. Titolo\n{line}\nAltro testo.")

    assert [s.path for s in sections] == ["1. Titolo"]


def test_markdown_headings():
    sections = split_sections("# Manuale\nIntro.\n## Ferie\nSi chiedono con dieci giorni di anticipo.")

    assert [s.path for s in sections] == ["Manuale", "Manuale › Ferie"]


class WordTokenizer:
    """Un token per parola, con le posizioni nel testo come i tokenizer veri."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        result = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            result["offset_mapping"] = spans
        return result


def test_build_chunks_by_section_splits_long_sections_by_paragraph():
    pytest.importorskip("torch", reason="rag_build importa rag_index (torch)")
    from lib.runners.rag_build import build_chunks

    long_body = "\n\n".join(f"Paragrafo {n} " + "parola " * 8 for n in range(3))
    documents = [
        Document("manuale.pdf", MANUAL),
        Document("lungo.md", f"# Procedure\n{long_body}"),
        Document("casi.jsonl#4", "Domanda: Interno IT?\nRisposta: 107"),
    ]

    chunks = build_chunks(WordTokenizer(), documents, chunk_size=20, chunk_overlap=2, mode="sezioni")

    it = next(c for c in chunks if c.section.endswith("3.7 Reparto IT"))
    assert it.text.startswith("3. Schede dei reparti › 3.7 Reparto IT\nPer password")
    procedures = [c for c in chunks if c.section == "Procedure"]
    assert len(procedures) == 3  # paragrafi da 10 parole + il titolo: due non stanno in 20 token
    assert all(c.text.startswith("Procedure\n") for c in procedures)
    assert any(c.source == "casi.jsonl#4" and c.section == "" for c in chunks)


def test_tokenize_ignores_accents_case_and_common_words():
    assert tokenize("Chi gestisce le Buste Paga?") == tokenize("chi gestisce la busta paga")
    assert "chi" not in tokenize("Chi gestisce")


def test_bm25_finds_the_exact_terms():
    texts = ["Reparto IT: password e guasti dei PC.", "Reparto acquisti: ordini e fornitori.", "Sede a Bologna."]

    assert BM25(texts).top("Ho dimenticato la password", 2) == [0]


def test_reciprocal_rank_fusion_rewards_agreement():
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 1]]) == [1, 3, 2]


class FakeEmbedder:
    """Per significato la domanda somiglia di più ai brani sui reparti che a
    quello che contiene la parola "password"."""

    PASSAGES = {"vendite": [0.6, 0.8], "acquisti": [0.8, 0.6], "password": [1.0, 0.0]}

    def embed(self, texts, kind):
        if kind == "query":
            return np.array([[0.0, 1.0]] * len(texts))
        return np.array([next(v for word, v in self.PASSAGES.items() if word in t) for t in texts])


def index(hybrid: bool):
    pytest.importorskip("torch", reason="rag_index importa torch")
    from lib.runners.rag_index import Retriever, VectorIndex
    from lib.runners.rag_documents import Chunk

    texts = ["Reparto vendite: offerte.", "Reparto acquisti: ordini.", "Per la password chiamare l'IT, interno 107."]
    chunks = [Chunk(i, "m.pdf", t) for i, t in enumerate(texts)]
    embedder = FakeEmbedder()
    manifest = {"topK": 1, "minSimilarity": 0.0, "reranking": False, "hybridSearch": hybrid, "embeddingModel": "x"}
    return Retriever(VectorIndex(chunks, embedder.embed(texts, "passage"), manifest), embedder)


def test_hybrid_search_finds_what_embeddings_miss():
    question = "Ho dimenticato la password"

    assert index(hybrid=False).retrieve(question, 1)[0][0] != 2
    assert index(hybrid=True).retrieve(question, 1)[0][0] == 2


def test_capitalized_terms_skip_sentence_starts():
    from lib.runners.lexical import capitalized_terms

    text = "Il buyer invia al reparto Qualità il modulo. Una NC critica avvisa la Direzione Generale."

    assert capitalized_terms(text) == ["qualita", "nc", "direzione", "generale"]


def test_section_of_a_cited_department_is_added():
    from lib.runners.lexical import section_expansions

    sections = ["Procedura › 4. Qualifica", "3. Schede › 3.4 Reparto Qualità", "2. Direzione e struttura", ""]
    passages = ["Il buyer invia al reparto Qualità il modulo MOD-QL-03.", "Si avvisa la Direzione Generale."]

    added = section_expansions(["A chi va il MOD-QL-03?", *passages], sections, exclude={0})

    assert added == [1, 2]
    assert section_expansions(["domanda"], sections, exclude={0}, limit=1) == []


def test_retriever_adds_the_department_section(tmp_path):
    pytest.importorskip("torch", reason="rag_index importa torch")
    from lib.runners.rag_documents import Chunk
    from lib.runners.rag_index import Retriever, VectorIndex

    texts = ["Il MOD-QL-03 va inviato al reparto Qualità.", "Reparto Qualità: Paolo Neri, interno 104.", "Sede a Bologna."]
    sections = ["Procedura › 4. Qualifica", "Schede › 3.4 Reparto Qualità", "1. L'azienda"]
    chunks = [Chunk(i, "m.pdf", t, s) for i, (t, s) in enumerate(zip(texts, sections))]
    embedder = FakeQueryEmbedder()
    manifest = {"topK": 1, "minSimilarity": 0.0, "reranking": False, "hybridSearch": False,
                "sectionExpansion": True, "embeddingModel": "x"}
    retriever = Retriever(VectorIndex(chunks, embedder.embed(texts, "passage"), manifest), embedder)

    retrieved = [i for i, _ in retriever.retrieve("A chi invio il MOD-QL-03 e a che interno?", 1)]

    assert retrieved == [0, 1]
    assert [i for i, _ in retriever.retrieve("A chi invio il MOD-QL-03?", 1, expand=False)] == [0]


class FakeQueryEmbedder:
    """La domanda somiglia solo al primo brano (quello della procedura)."""

    def embed(self, texts, kind):
        if kind == "query":
            return np.array([[1.0, 0.0]] * len(texts))
        return np.array([[1.0, 0.0] if i == 0 else [0.0, 1.0] for i in range(len(texts))])
