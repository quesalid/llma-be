"""
    Server dell'agente prodotto da una pipeline LLM Accademy.

    Espone un'API compatibile con quella di OpenAI (POST /v1/chat/completions),
    così qualunque client OpenAI può usarlo cambiando solo l'indirizzo. A ogni
    domanda, se il pacchetto contiene l'indice RAG, recupera i brani più
    pertinenti e li passa al modello come contesto.

    Tutto ciò che serve è nella cartella del pacchetto (modello, indice,
    modelli di embedding e reranking): funziona anche senza rete.

    Avvio:  pip install -r requirements.txt
            uvicorn server:app --host 0.0.0.0 --port 8000
"""
import json
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "deployment.json").read_text(encoding="utf-8"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_INPUT_TOKENS = 512
RERANK_CANDIDATES = 50

tokenizer = AutoTokenizer.from_pretrained(ROOT / "model")
model = (
    AutoModelForCausalLM.from_pretrained(ROOT / "model", dtype=torch.bfloat16 if DEVICE == "cuda" else torch.float32)
    .to(DEVICE)
    .eval()
)


class Retriever:
    """Recupero dall'indice RAG, con gli stessi modelli e parametri usati
    per costruirlo (rag/manifest.json)."""

    def __init__(self, index_dir: Path):
        self.manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
        lines = (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        self.chunks = [json.loads(line) for line in lines if line]
        self.embeddings = np.load(index_dir / "embeddings.npy")
        embedder_dir = ROOT / MANIFEST["rag"]["embeddingModelDir"]
        self.embed_tokenizer = AutoTokenizer.from_pretrained(embedder_dir)
        self.embedder = AutoModel.from_pretrained(embedder_dir).to(DEVICE).eval()
        self.e5 = "e5" in self.manifest["embeddingModel"].lower()
        self.reranker = None
        if MANIFEST["rag"].get("rerankerModelDir"):
            reranker_dir = ROOT / MANIFEST["rag"]["rerankerModelDir"]
            self.rerank_tokenizer = AutoTokenizer.from_pretrained(reranker_dir)
            self.reranker = AutoModelForSequenceClassification.from_pretrained(reranker_dir).to(DEVICE).eval()

    @torch.no_grad()
    def retrieve(self, query: str) -> list[dict]:
        batch = self.embed_tokenizer(
            [("query: " if self.e5 else "") + query],
            padding=True, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt",
        ).to(DEVICE)
        hidden = self.embedder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vector = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)[0].float().cpu().numpy()
        scores = self.embeddings @ vector
        top = [int(i) for i in np.argsort(-scores)[: RERANK_CANDIDATES if self.reranker else self.manifest["topK"]]]
        top = [i for i in top if scores[i] >= self.manifest.get("minSimilarity", 0)]
        if self.reranker and top:
            pairs = self.rerank_tokenizer(
                [query] * len(top), [self.chunks[i]["text"] for i in top],
                padding=True, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt",
            ).to(DEVICE)
            logits = self.reranker(**pairs).logits
            relevance = (logits[:, -1] if logits.shape[-1] > 1 else logits[:, 0]).float().cpu().numpy()
            top = [top[i] for i in np.argsort(-relevance)]
        return [self.chunks[i] for i in top[: self.manifest["topK"]]]


retriever = Retriever(ROOT / "rag") if MANIFEST.get("rag") else None


def with_context(messages: list[dict], passages: list[dict]) -> list[dict]:
    if not passages:
        return messages
    context = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, start=1))
    system = f"{MANIFEST['contextInstruction']}\n\n{context}"
    if messages and messages[0]["role"] == "system":
        return [{"role": "system", "content": f"{messages[0]['content']}\n\n{system}"}, *messages[1:]]
    return [{"role": "system", "content": system}, *messages]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str | None = None
    max_tokens: int = 256
    temperature: float = 0.0


app = FastAPI(title=MANIFEST["name"], version=MANIFEST["version"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MANIFEST["name"], "rag": retriever is not None, "device": DEVICE}


@app.post("/v1/chat/completions")
@torch.no_grad()
def chat_completions(request: ChatRequest) -> dict:
    messages = [m.model_dump() for m in request.messages]
    question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    passages = retriever.retrieve(question) if retriever and question else []
    inputs = tokenizer.apply_chat_template(
        with_context(messages, passages), add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(DEVICE)
    sampling = {"do_sample": True, "temperature": request.temperature} if request.temperature > 0 else {"do_sample": False}
    output = model.generate(
        **inputs, max_new_tokens=request.max_tokens, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        **sampling,
    )
    generated = output[0, inputs["input_ids"].shape[1] :]
    prompt_tokens, completion_tokens = int(inputs["input_ids"].shape[1]), int(generated.shape[0])
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MANIFEST["name"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": tokenizer.decode(generated, skip_special_tokens=True).strip()},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        # Non standard OpenAI: da dove viene il contesto usato per rispondere.
        "sources": [p["source"] for p in passages],
    }
