"""
    Runner della fase RAG: costruisce l'indice vettoriale dei documenti del
    corpus (vedi lib.runners.rag_index), che le fasi successive useranno per
    recuperare il contesto delle risposte.

    - Parametri dalla configurazione della fase: chunk_size e chunk_overlap
      (in token del modello di embedding), top_k, reranking_enabled
      ("active"/"inactive"), min_similarity_threshold. Gli ultimi tre non
      cambiano l'indice: vanno nel manifest e valgono a ogni interrogazione.
    - Non usa il modello student né richiede una GPU: gira anche su CPU.
    - Risultato: l'indice in run_dir/index (PipelinePhase.outputIndex) e la
      metrica recall@10, provvisoria: misurata con domande ricavate dai
      frammenti stessi (una frase del frammento deve riportarlo tra i primi
      10), quindi ottimistica. La faithfulness, che richiede di generare
      risposte e giudicarle, arriverà con la fase di valutazione.
    - Pausa/ripresa: l'indicizzazione riparte da capo (dura pochi minuti).
"""
from datetime import datetime, timezone

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.context import RunContext
from lib.runners.rag_documents import Document, extract_documents, sample_probes, token_windows
from lib.runners.sft_data import is_benchmark_file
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
# Margine per il prefisso "passage: " e i token speciali, entro il limite
# del modello di embedding: un frammento più lungo verrebbe troncato.
CHUNK_TOKEN_MARGIN = 16


def run(ctx: RunContext) -> None:
    spec = ctx.spec
    config = spec.config
    chunk_size = min(int(config.get("chunk_size", 512)), MAX_TOKENS - CHUNK_TOKEN_MARGIN)
    chunk_overlap = min(int(config.get("chunk_overlap", 50)), chunk_size // 2)
    reranking = str(config.get("reranking_enabled", "active")) == "active"

    ctx.report_progress(1, "estrazione del testo dai documenti")
    # Il benchmark della valutazione resta fuori dall'indice: altrimenti le
    # risposte attese finirebbero nel contesto recuperato.
    corpus_files = [p for p in get_corpus_storage().local_files(spec.pipeline_id) if not is_benchmark_file(p)]
    documents, skipped = extract_documents(corpus_files)
    if skipped:
        print(f"File senza testo indicizzabile, saltati: {', '.join(skipped)}", flush=True)
    if not documents:
        raise RunRejected(
            JobErrorCode.missing_training_data,
            "Nessun documento con testo nel corpus: servono PDF con testo (non scansioni), .txt, .md o .jsonl.",
        )

    ctx.report_progress(4, "caricamento del modello di embedding")
    embedding_model = embedding_model_id()
    embedder = Embedder(embedding_model)
    chunks = build_chunks(embedder.tokenizer, documents, chunk_size, chunk_overlap)

    ctx.report_progress(10, f"embedding di {len(chunks)} frammenti")
    embeddings = embedder.embed(
        [chunk.text for chunk in chunks],
        kind="passage",
        on_batch=lambda done, total: ctx.report_progress(10 + 70 * done / total, f"embedding {done}/{total}"),
    )
    index = VectorIndex(
        chunks,
        embeddings,
        manifest={
            "embeddingModel": embedding_model,
            "rerankerModel": reranker_model_id() if reranking else None,
            "reranking": reranking,
            "topK": int(config.get("top_k", 5)),
            "minSimilarity": float(config.get("min_similarity_threshold", 0.7)),
            "chunkSize": chunk_size,
            "chunkOverlap": chunk_overlap,
            "documents": sorted({d.source.split("#")[0] for d in documents}),
            "createdAt": datetime.now(timezone.utc).isoformat(),
        },
    )

    ctx.report_progress(82, "misura del recupero")
    reranker = Reranker(reranker_model_id()) if reranking else None
    recall = measure_recall(Retriever(index, embedder, reranker), chunks)

    ctx.report_progress(95, "salvataggio dell'indice")
    index_dir = ctx.run_dir / "index"
    index.save(index_dir)
    ctx.set_outputs(
        metrics=[recall_metric(recall)] if recall is not None else [],
        index={
            "kind": "vector_index",
            "path": str(index_dir.resolve()),
            "embeddingModel": embedding_model,
            "chunks": len(chunks),
            "jobId": spec.job_id,
        },
    )


def build_chunks(tokenizer, documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Frammenti di chunk_size token, ritagliati dal testo originale tramite
    le posizioni dei token: decodificare i token invece lo altererebbe (i
    tokenizer "uncased" tolgono maiuscole e accenti, altri cambiano gli spazi),
    e il frammento è ciò che finirà nel contesto delle risposte."""
    chunks = []
    for document in documents:
        offsets = tokenizer(document.text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        for start, end in token_windows(len(offsets), chunk_size, chunk_overlap):
            text = document.text[offsets[start][0] : offsets[end - 1][1]].strip()
            if text:
                chunks.append(Chunk(id=len(chunks), source=document.source, text=text))
    return chunks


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
        retrieved = retriever.retrieve(sentence, RECALL_K, apply_threshold=False, rerank_candidates=2 * RECALL_K)
        if any(sentence in " ".join(chunks[i].text.split()) for i, _ in retrieved):
            hits += 1
    return hits / len(probes)


def recall_metric(recall: float) -> dict:
    if recall >= RECALL_TARGET:
        status = ThresholdStatus.above
    elif recall >= RECALL_MIN:
        status = ThresholdStatus.at_limit
    else:
        status = ThresholdStatus.below
    return {"type": MetricType.recall_at_10.value, "value": f"{recall:.2f}", "thresholdStatus": status.value}
