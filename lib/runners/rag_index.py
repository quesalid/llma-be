"""
    Indice vettoriale del RAG e i modelli che lo interrogano. Lo costruisce
    la fase RAG (lib.runners.rag_build); valutazione, guardrail e deployment
    lo caricano con VectorIndex.load e lo interrogano con Retriever.

    Su disco, nella cartella dell'indice:
    - chunks.jsonl     un frammento per riga: {id, source, text}
    - embeddings.npy   matrice float32, una riga normalizzata per frammento
    - manifest.json    modelli e parametri usati per costruirlo e interrogarlo

    La ricerca è per similarità coseno su tutta la matrice: per i corpus di
    una pipeline (migliaia di frammenti) basta e non richiede un database
    vettoriale.
"""
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from lib.runners.hf_download import download_model
from lib.runners.lexical import BM25, reciprocal_rank_fusion, section_expansions
from lib.runners.rag_documents import Chunk  # noqa: F401  (riesportato)

# Multilingue (italiano compreso) e abbastanza piccoli da girare anche su CPU.
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MAX_TOKENS = 512
RERANK_BATCH = 8
# Candidati recuperati per similarità e poi riordinati dal reranker.
RERANK_CANDIDATES = 50
# Candidati per lato nella ricerca ibrida (senza reranker si prenderebbero solo k).
HYBRID_POOL_MIN = 20
HYBRID_POOL_FACTOR = 4


def embedding_model_id() -> str:
    return os.environ.get("LLMA_RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def reranker_model_id() -> str:
    return os.environ.get("LLMA_RAG_RERANKER_MODEL", DEFAULT_RERANKER_MODEL)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder:
    def __init__(self, model_id: str):
        model_dir = download_model(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(device()).eval()
        # I modelli E5 sono addestrati con un prefisso diverso per domande e passaggi.
        self.e5 = "e5" in model_id.lower()

    def embed(self, texts: list[str], kind: str, batch_size: int = 32, on_batch=None) -> np.ndarray:
        """kind = "query" o "passage". Vettori normalizzati (similarità
        coseno = prodotto scalare); on_batch(fatti, totale) dopo ogni lotto."""
        prefix = f"{kind}: " if self.e5 else ""
        vectors = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    [prefix + text for text in texts[start : start + batch_size]],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                ).to(self.model.device)
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                vectors.append(torch.nn.functional.normalize(pooled, dim=-1).float().cpu().numpy())
                if on_batch is not None:
                    on_batch(min(start + batch_size, len(texts)), len(texts))
        if not vectors:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        return np.concatenate(vectors).astype(np.float32)


class Reranker:
    """Cross-encoder: valuta insieme domanda e frammento, più preciso della
    sola similarità tra vettori ma troppo lento per tutto l'indice."""

    def __init__(self, model_id: str):
        model_dir = download_model(model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device()).eval()

    def scores(self, query: str, passages: list[str], batch_size: int = RERANK_BATCH) -> list[float]:
        # A lotti di lunghezza simile: in un lotto unico ogni coppia verrebbe
        # allungata fino al frammento più lungo (su CPU 7 volte più lento).
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        result = [0.0] * len(passages)
        with torch.no_grad():
            for start in range(0, len(order), batch_size):
                indices = order[start : start + batch_size]
                batch = self.tokenizer(
                    [query] * len(indices),
                    [passages[i] for i in indices],
                    padding=True,
                    truncation=True,
                    max_length=MAX_TOKENS,
                    return_tensors="pt",
                ).to(self.model.device)
                logits = self.model(**batch).logits
                # Modelli a un'uscita (punteggio di pertinenza) o a due (non/pertinente).
                for i, score in zip(indices, (logits[:, -1] if logits.shape[-1] > 1 else logits[:, 0]).float().cpu().tolist()):
                    result[i] = score
        return result


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, manifest: dict):
        self.chunks = chunks
        self.embeddings = embeddings
        self.manifest = manifest

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as file:
            for chunk in self.chunks:
                file.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        np.save(directory / "embeddings.npy", self.embeddings)
        (directory / "manifest.json").write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        lines = (directory / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        return cls(
            chunks=[Chunk(**json.loads(line)) for line in lines if line],
            embeddings=np.load(directory / "embeddings.npy"),
            manifest=json.loads((directory / "manifest.json").read_text(encoding="utf-8")),
        )

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        """(indice del frammento, similarità) dei k frammenti più simili."""
        if len(self.chunks) == 0:
            return []
        scores = self.embeddings @ query_vector
        top = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in top]


class Retriever:
    """Interroga un indice con i modelli e i parametri del suo manifest."""

    def __init__(self, index: VectorIndex, embedder: Embedder | None = None, reranker: Reranker | None = None):
        self.index = index
        self.embedder = embedder or Embedder(index.manifest["embeddingModel"])
        self.reranker = reranker
        if self.reranker is None and index.manifest.get("reranking"):
            self.reranker = Reranker(index.manifest["rerankerModel"])
        # Indici costruiti prima della ricerca ibrida: solo embedding.
        self.lexical = BM25([c.text for c in index.chunks]) if index.manifest.get("hybridSearch") else None

    def retrieve(
        self,
        query: str,
        k: int,
        apply_threshold: bool = True,
        rerank_candidates: int = RERANK_CANDIDATES,
        expand: bool = True,
    ) -> list[tuple[int, float]]:
        """I k frammenti più pertinenti. La soglia di similarità del manifest
        scarta i frammenti troppo lontani dalla domanda (meglio nessun
        contesto che uno fuorviante); per misurare il recupero si disattiva.
        rerank_candidates: quanti frammenti, tra i più simili, il reranker
        riordina (è la parte lenta, soprattutto su CPU)."""
        query_vector = self.embedder.embed([query], kind="query")[0]
        pool = max(k, rerank_candidates) if self.reranker else k
        if self.lexical is not None:
            # La fusione dei due ordini ha senso solo su liste abbastanza lunghe.
            pool = max(pool, HYBRID_POOL_MIN, HYBRID_POOL_FACTOR * k)
        candidates = self.index.search(query_vector, pool)
        if apply_threshold:
            threshold = float(self.index.manifest.get("minSimilarity", 0))
            candidates = [(i, s) for i, s in candidates if s >= threshold]
        if self.lexical is not None:
            # Ibrida: ai più simili per significato si aggiungono i brani con
            # le stesse parole della domanda (anche sotto la soglia: hanno
            # termini in comune), in un solo ordine per posizione nei due.
            similarity = dict(candidates)
            lexical = self.lexical.top(query, pool)
            fused = reciprocal_rank_fusion([[i for i, _ in candidates], lexical])
            all_scores = self.index.embeddings @ query_vector
            candidates = [(i, similarity.get(i, float(all_scores[i]))) for i in fused][:pool]
        if self.reranker and candidates:
            rerank_scores = self.reranker.scores(query, [self.index.chunks[i].text for i, _ in candidates])
            order = np.argsort(-np.array(rerank_scores))
            reranked = [candidates[i] for i in order]
            if self.lexical is not None:
                # Il reranker da solo predilige i brani brevi in forma di
                # domanda e risposta e può scartare la sezione che contiene
                # proprio i termini della domanda: il suo ordine si combina con
                # quello della ricerca ibrida invece di sostituirlo.
                by_id = dict(candidates)
                fused = reciprocal_rank_fusion([[i for i, _ in reranked], [i for i, _ in candidates]])
                reranked = [(i, by_id[i]) for i in fused]
            candidates = reranked
        top = candidates[:k]
        if expand and self.index.manifest.get("sectionExpansion") and top:
            # Le sezioni dei nomi propri citati (lib.runners.lexical): il
            # secondo pezzo delle risposte che combinano più documenti.
            extra = section_expansions(
                [query, *(self.index.chunks[i].text for i, _ in top)],
                [c.section for c in self.index.chunks],
                exclude={i for i, _ in top},
            )
            scores = self.index.embeddings @ query_vector
            top += [(i, float(scores[i])) for i in extra]
        return top
