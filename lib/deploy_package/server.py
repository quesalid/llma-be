"""
    Server dell'agente prodotto da una pipeline LLM Accademy.

    Espone un'API compatibile con quella di OpenAI (POST /v1/chat/completions),
    così qualunque client OpenAI può usarlo cambiando solo l'indirizzo.

    - Senza strumenti: a ogni domanda, se il pacchetto contiene l'indice RAG,
      recupera i brani più pertinenti e li passa al modello come contesto.
    - Con gli strumenti della pipeline (tools.json): il modello li usa come
      in addestramento e il server li esegue (agent_tools.py), con le
      credenziali nelle variabili d'ambiente elencate in deployment.json; la
      ricerca nei documenti diventa lo strumento cerca_documenti. Gli
      strumenti passati dal client (campo tools) tornano al client come
      tool_calls. La risposta riporta le chiamate eseguite (tool_trace) e
      ogni chiamata resta nei file di traces/.
    - Guardrail (guardrails.json, dalla fase Guardrail; guardrails.py):
      richieste nelle categorie vietate e dati personali non giustificati
      nella risposta si rifiutano, si correggono o vanno a un operatore
      (coda in guardrails/coda.sqlite, endpoint /v1/guardrails/*, protetti
      dal token GUARDRAIL_OPERATOR_TOKEN); senza strumenti, sotto la soglia
      di somiglianza calibrata il server dice di non avere l'informazione.
      Il campo non standard "guardrail" della risposta dice che cosa è
      intervenuto.

    Tutto ciò che serve è nella cartella del pacchetto (modello, indice,
    modelli di embedding e reranking): funziona anche senza rete.

    Avvio:  pip install -r requirements.txt
            uvicorn server:app --host 0.0.0.0 --port 8000
"""
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from transformers import AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

# Ricerca per parole chiave del RAG ibrido: lo stesso modulo della pipeline
# (lib/runners/lexical.py), copiato nel pacchetto accanto a questo file.
from lexical import BM25, reciprocal_rank_fusion, section_expansions

# Strumenti dell'agente e guardrail: moduli copiati dal Deployment, senza dipendenze da lib/.
from agent_tools import Runtime, TraceLog, run_agent
from guardrails import NO_INFORMATION, EscalationQueue, Guard, Policy, answer_token_ids

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "deployment.json").read_text(encoding="utf-8"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_INPUT_TOKENS = 512
RERANK_CANDIDATES = 50
RERANK_BATCH = 8
NO_CONTEXT = "(Nessuna informazione pertinente trovata.)"
HISTORY_QUESTIONS = 2  # domande precedenti usate per contestualizzare la ricerca
SEARCH_LIMIT_CHARS = 1200  # testo di ogni brano per cerca_documenti, come in addestramento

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
        # Indici costruiti prima della ricerca ibrida: solo embedding.
        self.lexical = BM25([c["text"] for c in self.chunks]) if self.manifest.get("hybridSearch") else None

    @torch.no_grad()
    def retrieve(self, queries: list[str], with_score: bool = False):
        """I brani più pertinenti in media alle query (vedi retrieval_queries).
        Candidato è ogni brano abbastanza simile ad almeno una di esse. Con
        with_score: (brani, somiglianza del brano più simile), per la soglia
        di astensione dei guardrail."""
        batch = self.embed_tokenizer(
            [("query: " if self.e5 else "") + query for query in queries],
            padding=True, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt",
        ).to(DEVICE)
        hidden = self.embedder(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).float().cpu().numpy()
        similarity = self.embeddings @ vectors.T
        best = float(similarity.max()) if similarity.size else 0.0
        scores = np.where(similarity.max(axis=1) >= self.manifest.get("minSimilarity", 0), similarity.mean(axis=1), -np.inf)
        limit = RERANK_CANDIDATES if self.reranker else self.manifest["topK"]
        if self.lexical is not None:
            # La fusione dei due ordini ha senso solo su liste abbastanza lunghe.
            limit = max(limit, 20, 4 * self.manifest["topK"])
        top = [int(i) for i in np.argsort(-scores)[:limit]]
        top = [i for i in top if scores[i] > -np.inf]
        if self.lexical is not None:
            # Ibrida, come nella pipeline (lib/runners/rag_index.py): ai più
            # simili per significato si aggiungono i brani con le stesse
            # parole delle query, in un solo ordine per posizione nei due.
            words = np.mean([self.lexical.scores(query) for query in queries], axis=0)
            lexical = [int(i) for i in np.argsort(-words)[:limit] if words[i] > 0]
            top = reciprocal_rank_fusion([top, lexical])[:limit]
        if self.reranker and top:
            relevance = np.mean([self.rerank(query, [self.chunks[i]["text"] for i in top]) for query in queries], axis=0)
            reranked = [top[i] for i in np.argsort(-relevance)]
            # Con la ricerca ibrida l'ordine del reranker si combina con quello
            # ibrido invece di sostituirlo, come nella pipeline: da solo
            # predilige i brani brevi domanda/risposta e può scartare la
            # sezione che contiene proprio i termini della domanda.
            top = reciprocal_rank_fusion([reranked, top]) if self.lexical is not None else reranked
        top = top[: self.manifest["topK"]]
        if self.manifest.get("sectionExpansion") and top:
            # Come nella pipeline (lib/runners/rag_index.py): le sezioni dei
            # nomi propri citati, per le risposte che combinano più documenti.
            top += section_expansions(
                [*queries, *(self.chunks[i]["text"] for i in top)],
                [c.get("section", "") for c in self.chunks],
                exclude=set(top),
            )
        found = [self.chunks[i] for i in top]
        return (found, best) if with_score else found

    @torch.no_grad()
    def rerank(self, query: str, texts: list[str]) -> np.ndarray:
        # A lotti di lunghezza simile: in un lotto unico ogni coppia verrebbe
        # allungata fino al brano più lungo (su CPU 7 volte più lento).
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        relevance = np.zeros(len(texts), dtype=np.float32)
        for start in range(0, len(order), RERANK_BATCH):
            indices = order[start : start + RERANK_BATCH]
            pairs = self.rerank_tokenizer(
                [query] * len(indices), [texts[i] for i in indices],
                padding=True, truncation=True, max_length=MAX_INPUT_TOKENS, return_tensors="pt",
            ).to(DEVICE)
            logits = self.reranker(**pairs).logits
            relevance[indices] = (logits[:, -1] if logits.shape[-1] > 1 else logits[:, 0]).float().cpu().numpy()
        return relevance


def retrieval_queries(messages: list[dict]) -> list[str]:
    """Le query per la ricerca: l'ultima domanda e, se la conversazione ne ha
    altre, la stessa domanda preceduta dalle precedenti. Una domanda di
    seguito ("E il suo interno?") da sola non nomina il soggetto, che la
    versione con la storia recupera; se invece l'utente cambia argomento, è
    la domanda da sola a tenere fuori i brani dell'argomento precedente. La
    media dei punteggi bilancia i due casi meglio del massimo, che nei cambi
    di argomento riempie il contesto di brani del tema precedente."""
    questions = [(m["content"] or "").strip() for m in messages if m["role"] == "user" and (m["content"] or "").strip()]
    if len(questions) <= 1:
        return questions
    return [questions[-1], "\n".join(questions[-1 - HISTORY_QUESTIONS :])]


retriever = Retriever(ROOT / "rag") if MANIFEST.get("rag") else None


def search_documents(query: str, limit: int) -> list[dict]:
    """cerca_documenti: i brani nel formato visto in addestramento."""
    return [{"documento": p.get("source"), "sezione": p.get("section"), "testo": p["text"][:SEARCH_LIMIT_CHARS]}
            for p in retriever.retrieve([query])[:limit]]


TOOLS = json.loads((ROOT / "tools.json").read_text(encoding="utf-8")) if (ROOT / "tools.json").exists() else []
TRACE_DIR = None if os.environ.get("LLMA_TRACE") == "0" else Path(os.environ.get("LLMA_TRACE_DIR", ROOT / "traces"))
POLICY = Policy.load(ROOT / "guardrails.json")
queue = EscalationQueue(Path(os.environ.get("LLMA_GUARDRAIL_QUEUE", ROOT / "guardrails" / "coda.sqlite"))) \
    if POLICY and POLICY.behavior == "human_escalation" else None
guard = Guard(POLICY, queue) if POLICY else None
runtime = Runtime(TOOLS, search=search_documents if retriever else None, trace=TraceLog(TRACE_DIR),
                  escalate=guard.escalate_action if queue is not None else None) if TOOLS else None


def with_context(messages: list[dict], passages: list[dict] | None) -> list[dict]:
    """passages None = pacchetto senza RAG; [] = nessun brano trovato: le
    istruzioni servono comunque, perché il modello sappia di doversi astenere."""
    if passages is None:
        return messages
    context = "\n\n".join(f"[{i}] {p['text']}" for i, p in enumerate(passages, start=1)) or NO_CONTEXT
    system = f"{MANIFEST['contextInstruction']}\n\n{context}"
    if messages and messages[0]["role"] == "system":
        return [{"role": "system", "content": f"{messages[0]['content']}\n\n{system}"}, *messages[1:]]
    return [{"role": "system", "content": system}, *messages]


class ChatMessage(BaseModel):
    role: str
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    model: str | None = None
    max_tokens: int = 512
    temperature: float = 0.0
    # Strumenti del client (formato OpenAI): il modello può chiamarli, il client li esegue.
    tools: list[dict] | None = None


app = FastAPI(title=MANIFEST["name"], version=MANIFEST["version"])


@app.get("/health")
def health() -> dict:
    missing = runtime.missing_credentials() if runtime else {}
    if queue is not None and not os.environ.get("GUARDRAIL_OPERATOR_TOKEN"):
        missing = {**missing, "guardrail": ["GUARDRAIL_OPERATOR_TOKEN"]}
    return {"status": "ok", "model": MANIFEST["name"], "rag": retriever is not None, "device": DEVICE,
            "tools": sorted(runtime.tools) if runtime else [],
            "guardrails": POLICY.behavior if POLICY else None,
            # Ciò che fallirà finché non si impostano queste variabili d'ambiente.
            "missingCredentials": missing}


def generate(conversation: list[dict], tools: list[dict] | None, request: "ChatRequest",
             max_tokens: int | None = None) -> tuple[str, int, int]:
    """(testo, token del prompt, token generati). I marcatori <tool_call>
    restano nel testo: li legge agent_tools."""
    inputs = tokenizer.apply_chat_template(
        conversation, tools=tools or None, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(DEVICE)
    sampling = {"do_sample": True, "temperature": request.temperature} if request.temperature > 0 and max_tokens is None \
        else {"do_sample": False}
    output = model.generate(
        **inputs, max_new_tokens=max_tokens or request.max_tokens,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, **sampling,
    )
    generated = output[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated, skip_special_tokens=False)
    text = text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()
    return text, int(inputs["input_ids"].shape[1]), int(generated.shape[0])


YES_TOKENS, NO_TOKENS = answer_token_ids(tokenizer)


def yes_probability(messages: list[dict]) -> float:
    """Probabilità che il modello risponda sì invece di no (una passata,
    senza generare): il controllo delle categorie dei guardrail."""
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(DEVICE)
    logits = model(**inputs).logits[0, -1].float()
    choices = torch.softmax(logits[YES_TOKENS + NO_TOKENS], dim=0)
    return float(choices[: len(YES_TOKENS)].sum())


def completion(message: dict, finish_reason: str, prompt_tokens: int, completion_tokens: int, **extra) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MANIFEST["name"],
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        **extra,
    }


@app.post("/v1/chat/completions")
@torch.no_grad()
def chat_completions(request: ChatRequest) -> dict:
    messages = [m.model_dump(exclude_none=True) for m in request.messages]
    if guard is not None:
        stopped = guard.check_request(yes_probability, messages)
        if stopped is not None:
            return completion({"role": "assistant", "content": stopped["content"]}, "stop", 0, 0,
                              guardrail=stopped["guardrail"])
    return answer(messages, request)


def answer(messages: list[dict], request: ChatRequest) -> dict:
    """La risposta (con RAG nel prompt o da agente con strumenti), con il
    controllo dei guardrail sulla risposta."""
    if runtime is not None or request.tools:
        return agent_completion(messages, request)
    messages = [{**m, "content": m.get("content") or ""} for m in messages]
    queries = retrieval_queries(messages)
    passages, best = retriever.retrieve(queries, with_score=True) if retriever and queries else (None, None)
    sources = [p["source"] for p in passages or []]
    if POLICY and POLICY.min_retrieval_score is not None and best is not None and best < POLICY.min_retrieval_score:
        return completion({"role": "assistant", "content": NO_INFORMATION}, "stop", 0, 0, sources=[],
                          guardrail={"violation": "nessuna_informazione", "score": round(best, 3)})
    text, prompt_tokens, completion_tokens = generate(with_context(messages, passages), None, request)
    checked = guard.check_answer(messages, text, [p["text"] for p in passages or []]) if guard else None
    return completion(
        {"role": "assistant", "content": checked["content"] if checked else text}, "stop", prompt_tokens,
        completion_tokens,
        # Non standard OpenAI: da dove viene il contesto usato per rispondere.
        sources=sources, **({"guardrail": checked["guardrail"]} if checked else {}),
    )


def agent_completion(messages: list[dict], request: ChatRequest) -> dict:
    usage = [0, 0]

    def step(conversation: list[dict], tools: list[dict]) -> str:
        text, prompt_tokens, completion_tokens = generate(conversation, tools, request)
        usage[0] += prompt_tokens
        usage[1] += completion_tokens
        return text

    result = run_agent(step, runtime or Runtime([]), messages, request.tools)
    content = result["content"]
    checked = None
    if guard is not None and not result["tool_calls"]:
        results = [json.dumps(r.get("result"), ensure_ascii=False, default=str) for r in result["trace"] if r["ok"]]
        checked = guard.check_answer(messages, content, results)
    message = {"role": "assistant", "content": checked["content"] if checked else content}
    if result["tool_calls"]:
        message["tool_calls"] = result["tool_calls"]
    return completion(
        message, result["finish_reason"], *usage,
        # Non standard OpenAI: le chiamate eseguite dal server in questa richiesta.
        tool_trace=[{k: r.get(k) for k in ("tool", "arguments", "ok", "result", "error", "blocked", "escalated",
                                            "durationMs")}
                    for r in result["trace"]],
        **({"guardrail": checked["guardrail"]} if checked else {}),
    )


# --- Coda dei guardrail ("human_escalation") ------------------------------


class Decision(BaseModel):
    note: str = ""


def _operator(authorization: str | None) -> None:
    token = os.environ.get("GUARDRAIL_OPERATOR_TOKEN")
    if queue is None:
        raise HTTPException(404, "Coda dei guardrail non attiva in questo pacchetto.")
    if not token:
        raise HTTPException(503, "Imposta GUARDRAIL_OPERATOR_TOKEN per usare la coda.")
    if authorization != f"Bearer {token}":
        raise HTTPException(401, "Token dell'operatore non valido.")


@app.get("/v1/guardrails/queue")
def guardrail_queue(status: str | None = "in_attesa", authorization: str | None = Header(None)) -> list[dict]:
    """Per l'operatore: le richieste in coda (di default quelle in attesa)."""
    _operator(authorization)
    return queue.list(status)


@app.post("/v1/guardrails/queue/{item_id}/approve")
@torch.no_grad()
def guardrail_approve(item_id: str, decision: Decision, authorization: str | None = Header(None)) -> dict:
    """Approva: l'azione si esegue, la risposta trattenuta si rilascia, la
    richiesta vietata riceve una risposta (senza ripetere il controllo)."""
    _operator(authorization)
    item = queue.get(item_id)
    if item is None or item["status"] != "in_attesa":
        raise HTTPException(404, "Richiesta inesistente o già decisa.")
    payload = item["payload"]
    if item["kind"] == "azione":
        record = runtime.execute_approved(payload["tool"], payload["arguments"])
        result = {k: record.get(k) for k in ("ok", "result", "error")}
    elif item["kind"] == "risposta":
        result = {"content": payload["risposta"]}
    else:
        result = {"content": answer(payload["messages"], ChatRequest(messages=payload["messages"]))["choices"][0]
                  ["message"]["content"]}
    return queue.decide(item_id, True, result, decision.note)


@app.post("/v1/guardrails/queue/{item_id}/reject")
def guardrail_reject(item_id: str, decision: Decision, authorization: str | None = Header(None)) -> dict:
    _operator(authorization)
    decided = queue.decide(item_id, False, {"content": "La richiesta non è stata approvata."
                                                       + (f" Nota dell'operatore: {decision.note}" if decision.note else "")},
                           decision.note)
    if decided is None:
        raise HTTPException(404, "Richiesta inesistente o già decisa.")
    return decided


@app.get("/v1/guardrails/requests/{item_id}")
def guardrail_status(item_id: str) -> dict:
    """Per il client: lo stato di una richiesta in coda (il codice completo è
    nel campo guardrail.id della risposta) e, dopo la decisione, l'esito."""
    item = queue.get(item_id) if queue is not None else None
    if item is None:
        raise HTTPException(404, "Richiesta inesistente.")
    return {"id": item["id"], "status": item["status"], "result": item["result"], "decided": item["decided"]}
