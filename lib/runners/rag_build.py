"""
    Runner della fase RAG: costruisce l'indice vettoriale dei documenti del
    corpus (vedi lib.runners.rag_index), che le fasi successive useranno per
    recuperare il contesto delle risposte.

    - Parametri dalla configurazione della fase: chunk_mode ("sezioni": un
      brano per sezione del documento, vedi lib.runners.rag_sections;
      "finestra": finestre di chunk_size token), chunk_size (in token del
      modello di embedding: la lunghezza delle finestre, o la lunghezza
      massima di un brano di sezione) e chunk_overlap (solo per le finestre),
      top_k, reranking_enabled ("active"/"inactive"), hybrid_search
      ("active": parole chiave BM25 insieme agli embedding, vedi
      lib.runners.lexical), min_similarity_threshold. Gli ultimi quattro non
      cambiano i brani: vanno nel manifest e valgono a ogni interrogazione.
    - Non usa il modello student né richiede una GPU: gira anche su CPU.
    - Risultato: l'indice in run_dir/index (PipelinePhase.outputIndex) e due
      misure del recupero: recall@10 con domande ricavate dai frammenti stessi
      (una frase del frammento deve riportarlo tra i primi 10: ottimistica) e,
      se il corpus ha un benchmark, il recall sulle sue domande con risposta
      (tra i primi top_k c'è un brano che contiene la risposta attesa?), più
      vicino a come l'agente verrà interrogato.
    - Pausa/ripresa: l'indicizzazione riparte da capo (dura pochi minuti).
"""
import json
from datetime import datetime, timezone

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.answer_scoring import is_correct
from lib.runners.context import RunContext
from lib.runners.rag_documents import Document, extract_documents, sample_probes, token_windows
from lib.runners.rag_sections import split_paragraphs, split_sections
from lib.runners.sft_data import conversation_from_record, is_benchmark_file
from lib.runners.rag_index import (
    MAX_TOKENS,
    Chunk,
    Embedder,
    Reranker,
    Retriever,
    VectorIndex,
    embedding_model_id,
    reranker_model_id,
)

RECALL_K = 10
PROBE_SAMPLE_SIZE = 50
RECALL_TARGET = 0.85
RECALL_MIN = 0.70
BENCHMARK_RECALL_TARGET = 0.95
BENCHMARK_RECALL_MIN = 0.80
CHUNK_MODES = ("sezioni", "finestra")
# Margine per il prefisso "passage: " e i token speciali, entro il limite
# del modello di embedding: un frammento più lungo verrebbe troncato.
CHUNK_TOKEN_MARGIN = 16


def run(ctx: RunContext) -> None:
    spec = ctx.spec
    all_files = get_corpus_storage().local_files(spec.pipeline_id)
    index, retriever = build_index(all_files, spec.config, lambda percent, message: ctx.report_progress(percent * 0.82, message))

    ctx.report_progress(82, "misura del recupero")
    recall = measure_recall(retriever, index.chunks)
    metrics = [recall_metric(recall)] if recall is not None else []
    benchmark = benchmark_questions(all_files)
    if benchmark:
        ctx.report_progress(90, f"recupero sulle {len(benchmark)} domande del benchmark")
        found, mrr = measure_benchmark_recall(retriever, benchmark, index.manifest["topK"])
        print(f"Benchmark: risposta tra i primi {index.manifest['topK']} brani nel {found:.0%} delle domande, "
              f"MRR {mrr:.2f}", flush=True)
        metrics.append(benchmark_recall_metric(found, index.manifest["topK"]))

    ctx.report_progress(95, "salvataggio dell'indice")
    ctx.set_outputs(metrics=metrics, index=save_index(index, ctx.run_dir / "index", spec.job_id))


def build_index(all_files, config: dict, progress) -> tuple[VectorIndex, Retriever]:
    """L'indice dei documenti del corpus (tranne il benchmark) con i
    parametri della fase RAG, e il Retriever per interrogarlo.
    progress(percentuale 0-100, messaggio). Lo usano la fase RAG e la prova
    rapida dello student (lib.runners.student_trial)."""
    chunk_size = min(int(config.get("chunk_size", 512)), MAX_TOKENS - CHUNK_TOKEN_MARGIN)
    chunk_overlap = min(int(config.get("chunk_overlap", 50)), chunk_size // 2)
    chunk_mode = str(config.get("chunk_mode", "sezioni"))
    if chunk_mode not in CHUNK_MODES:
        chunk_mode = "sezioni"
    reranking = str(config.get("reranking_enabled", "active")) == "active"
    hybrid = str(config.get("hybrid_search", "active")) == "active"

    progress(1, "estrazione del testo dai documenti")
    # Il benchmark della valutazione resta fuori dall'indice: altrimenti le
    # risposte attese finirebbero nel contesto recuperato.
    corpus_files = [p for p in all_files if not is_benchmark_file(p)]
    documents, skipped = extract_documents(corpus_files)
    if skipped:
        print(f"File senza testo indicizzabile, saltati: {', '.join(skipped)}", flush=True)
    if not documents:
        raise RunRejected(
            JobErrorCode.missing_training_data,
            "Nessun documento con testo nel corpus: servono PDF con testo (non scansioni), .txt, .md o .jsonl.",
        )

    progress(5, "caricamento del modello di embedding")
    embedding_model = embedding_model_id()
    embedder = Embedder(embedding_model)
    chunks = build_chunks(embedder.tokenizer, documents, chunk_size, chunk_overlap, chunk_mode)
    print(f"{len(chunks)} brani ({chunk_mode}), ricerca {'ibrida' if hybrid else 'solo embedding'}", flush=True)

    progress(12, f"embedding di {len(chunks)} frammenti")
    embeddings = embedder.embed(
        [chunk.text for chunk in chunks],
        kind="passage",
        on_batch=lambda done, total: progress(12 + 85 * done / total, f"embedding {done}/{total}"),
    )
    index = VectorIndex(
        chunks,
        embeddings,
        manifest={
            "embeddingModel": embedding_model,
            "rerankerModel": reranker_model_id() if reranking else None,
            "reranking": reranking,
            "hybridSearch": hybrid,
            "chunkMode": chunk_mode,
            # Solo con i brani per sezione: servono i titoli.
            "sectionExpansion": chunk_mode == "sezioni"
            and str(config.get("section_expansion", "active")) == "active",
            "topK": int(config.get("top_k", 5)),
            "minSimilarity": float(config.get("min_similarity_threshold", 0.7)),
            "chunkSize": chunk_size,
            "chunkOverlap": chunk_overlap,
            "documents": sorted({d.source.split("#")[0] for d in documents}),
            "createdAt": datetime.now(timezone.utc).isoformat(),
        },
    )
    reranker = Reranker(reranker_model_id()) if reranking else None
    return index, Retriever(index, embedder, reranker)


def save_index(index: VectorIndex, index_dir, job_id: str) -> dict:
    """Salva l'indice e ne ritorna il riferimento per PipelinePhase.outputIndex."""
    index.save(index_dir)
    return {
        "kind": "vector_index",
        "path": str(index_dir.resolve()),
        "embeddingModel": index.manifest["embeddingModel"],
        "chunks": len(index.chunks),
        "jobId": job_id,
    }


def build_chunks(
    tokenizer, documents: list[Document], chunk_size: int, chunk_overlap: int, mode: str = "finestra"
) -> list[Chunk]:
    """I brani dei documenti.
    - "finestra": frammenti di chunk_size token che si sovrappongono di
      chunk_overlap;
    - "sezioni": un brano per sezione (rag_sections), con il percorso dei
      titoli in testa; una sezione più lunga di chunk_size si divide per
      paragrafi, un paragrafo troppo lungo a finestre. Le conversazioni dei
      .jsonl (una per documento) restano un brano ciascuna.
    I testi si ritagliano dall'originale tramite le posizioni dei token:
    decodificare i token lo altererebbe (i tokenizer "uncased" tolgono
    maiuscole e accenti, altri cambiano gli spazi), e il brano è ciò che
    finirà nel contesto delle risposte."""
    chunks: list[Chunk] = []

    def add(source: str, text: str, section: str = "") -> None:
        if text.strip():
            chunks.append(Chunk(id=len(chunks), source=source, text=text.strip(), section=section))

    def windows(text: str) -> list[str]:
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return [text[offsets[s][0] : offsets[e - 1][1]] for s, e in token_windows(len(offsets), chunk_size, chunk_overlap)]

    def length(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    for document in documents:
        if mode != "sezioni" or "#" in document.source:  # finestre, o una conversazione di un .jsonl
            for text in windows(document.text):
                add(document.source, text)
            continue
        for section in split_sections(document.text):
            prefix = f"{section.path}\n" if section.titles else ""
            if length(section.with_path()) <= chunk_size:
                add(document.source, section.with_path(), section.path)
                continue
            # Sezione troppo lunga: paragrafi raggruppati fino a chunk_size,
            # ciascun brano con il percorso dei titoli.
            budget = chunk_size - length(prefix)
            group: list[str] = []
            for paragraph in split_paragraphs(section.text):
                if length(paragraph) > budget:
                    if group:
                        add(document.source, prefix + "\n".join(group), section.path)
                        group = []
                    for piece in windows(paragraph):
                        add(document.source, prefix + piece, section.path)
                    continue
                if group and length("\n".join([*group, paragraph])) > budget:
                    add(document.source, prefix + "\n".join(group), section.path)
                    group = []
                group.append(paragraph)
            if group:
                add(document.source, prefix + "\n".join(group), section.path)
    return chunks


def benchmark_questions(corpus_files) -> list[tuple[str, str]]:
    """(domanda, risposta attesa) delle domande con risposta del benchmark,
    se il corpus ne ha uno (vedi lib.runners.evaluate.load_benchmark)."""
    items = []
    for path in [p for p in corpus_files if is_benchmark_file(p)]:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict) or record.get("unanswerable"):
                continue
            conversation = conversation_from_record(record)
            if conversation is None:
                continue
            last = max(i for i, m in enumerate(conversation) if m["role"] == "assistant")
            question = next(m["content"] for m in reversed(conversation[:last]) if m["role"] == "user")
            items.append((question, conversation[last]["content"]))
    return items


def measure_benchmark_recall(retriever: Retriever, items: list[tuple[str, str]], k: int) -> tuple[float, float]:
    """(quota di domande con un brano che contiene la risposta tra i primi k,
    MRR: media di 1/posizione del primo di questi brani). "Contiene la
    risposta" = preso come risposta, sarebbe giudicato corretto
    (lib.runners.answer_scoring.is_correct: tutti i dati critici)."""
    found, reciprocal = 0, 0.0
    for question, expected in items:
        retrieved = retriever.retrieve(question, k)
        for position, (i, _) in enumerate(retrieved, start=1):
            if is_correct(retriever.index.chunks[i].text, expected, question):
                found += 1
                reciprocal += 1 / position
                break
    return found / len(items), reciprocal / len(items)


def measure_recall(retriever: Retriever, chunks: list[Chunk]) -> float | None:
    """Quota di domande di prova il cui frammento d'origine (o un altro che
    contiene la stessa frase, es. per la sovrapposizione) è tra i primi
    RECALL_K. None se nessun frammento offre una frase utilizzabile."""
    probes = sample_probes([chunk.text for chunk in chunks], PROBE_SAMPLE_SIZE)
    if not probes:
        return None
    hits = 0
    for _, sentence in probes:
        # Per verificare i primi RECALL_K basta riordinarne il doppio: con 50
        # candidati la misura su CPU richiedeva oltre dieci minuti.
        retrieved = retriever.retrieve(
            sentence, RECALL_K, apply_threshold=False, rerank_candidates=2 * RECALL_K, expand=False
        )
        if any(sentence in " ".join(chunks[i].text.split()) for i, _ in retrieved):
            hits += 1
    return hits / len(probes)


def benchmark_recall_metric(found: float, k: int) -> dict:
    if found >= BENCHMARK_RECALL_TARGET:
        status = ThresholdStatus.above
    elif found >= BENCHMARK_RECALL_MIN:
        status = ThresholdStatus.at_limit
    else:
        status = ThresholdStatus.below
    return {
        "type": MetricType.benchmark_recall.value,
        "value": f"{found:.0%} (primi {k})",
        "thresholdStatus": status.value,
    }


def recall_metric(recall: float) -> dict:
    if recall >= RECALL_TARGET:
        status = ThresholdStatus.above
    elif recall >= RECALL_MIN:
        status = ThresholdStatus.at_limit
    else:
        status = ThresholdStatus.below
    return {"type": MetricType.recall_at_10.value, "value": f"{recall:.2f}", "thresholdStatus": status.value}
