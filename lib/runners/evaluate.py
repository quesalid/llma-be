"""
    Runner della fase Valutazione: misura il sistema prodotto dalla pipeline
    (modello student + adapter delle fasi precedenti + contesto recuperato
    dall'indice RAG) contro il modello base da solo, su un benchmark di
    domande con risposta attesa.

    - Benchmark: i file .jsonl del corpus con "benchmark" nel nome (esclusi
      dal fine-tuning e dall'indice RAG, vedi lib.runners.sft_data); se non
      ce ne sono, gli esempi che il fine-tuning tiene da parte per valutarsi.
      Al massimo benchmark_size domande.
    - Punteggio sui dati della risposta attesa (numeri, nomi, parole che la
      domanda non contiene già: lib.runners.answer_scoring), senza giudice LLM.
    - Metriche: accuratezza (con quella del modello base), win rate rispetto
      al modello base, errore di calibrazione (ECE) del sistema, ricavato
      dalle probabilità dei token generati.
    - Dettaglio domanda per domanda in run_dir/evaluation.jsonl.
"""
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.answer_scoring import answer_score, expected_calibration_error, is_correct, win_rate
from lib.runners.context import RunContext
from lib.runners.hf_download import download_model
from lib.runners.rag_index import Retriever, VectorIndex
from lib.runners.sft_data import is_benchmark_file, load_conversations, load_sft_dataset, training_files

SEED = 42
MAX_NEW_TOKENS = 128
# Il divieto esplicito di etichette serve: nel contesto i casi JSONL compaiono
# come "Domanda: … Risposta: …" e un modello piccolo, con brani eterogenei
# (casi + PDF), a volte ne ricopiava la struttura ("La risposta corretta è:
# Risposta: …"). Togliere le etichette dall'indice invece peggiorava
# l'accuratezza: aiutano a capire quale parte del contesto è la risposta.
CONTEXT_INSTRUCTION = (
    "Rispondi direttamente alla domanda con una frase breve e precisa, senza ripeterla e senza etichette "
    'come "Risposta:". Usa le informazioni seguenti se sono pertinenti alla domanda; se non lo sono, ignorale.'
)
WIN_RATE_TARGET = 0.6
CALIBRATION_TARGET = 0.10
CALIBRATION_LIMIT = 0.20


def run(ctx: RunContext) -> None:
    try:
        _run(ctx)
    except torch.cuda.OutOfMemoryError as exc:
        raise RunRejected(JobErrorCode.gpu_oom, f"Memoria GPU esaurita durante la valutazione ({exc}).") from exc


def _run(ctx: RunContext) -> None:
    spec = ctx.spec
    config = spec.config
    use_cuda = torch.cuda.is_available()
    if not use_cuda and os.environ.get("LLMA_ALLOW_CPU_TRAINING") != "1":
        raise RunRejected(
            JobErrorCode.no_gpu,
            "CUDA non disponibile sul worker: la valutazione genera risposte con il modello e richiede una GPU.",
        )

    ctx.report_progress(1, "lettura del benchmark")
    benchmark, source = load_benchmark(get_corpus_storage().local_files(spec.pipeline_id))
    benchmark = benchmark[: int(config.get("benchmark_size", 150))]
    print(f"Benchmark: {len(benchmark)} domande da {source}", flush=True)

    ctx.report_progress(3, f"caricamento di {spec.model.hf_repo}")
    model_dir = download_model(spec.model.hf_repo)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = _load_model(model_dir, spec.strategy, use_cuda)
    adapter = spec.input_model
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter["path"])
    model.eval()

    retriever = None
    if spec.input_index is not None:
        ctx.report_progress(6, "caricamento dell'indice RAG")
        retriever = Retriever(VectorIndex.load(Path(spec.input_index["path"])))

    results = []
    for number, (messages, expected) in enumerate(benchmark, start=1):
        ctx.report_progress(8 + 88 * (number - 1) / len(benchmark), f"domanda {number}/{len(benchmark)}")
        question = messages[-1]["content"]
        passages = []
        if retriever is not None:
            passages = [retriever.index.chunks[i].text for i, _ in retriever.retrieve(question, retriever.index.manifest["topK"])]
        system_answer, confidence = generate(model, tokenizer, with_context(messages, passages))
        # Il modello base: senza adapter e senza contesto, com'era prima della pipeline.
        with model.disable_adapter() if adapter is not None else nullcontext():
            base_answer, _ = generate(model, tokenizer, messages)
        results.append(
            {
                "question": question,
                "expected": expected,
                "answer": system_answer,
                "baseAnswer": base_answer,
                "score": answer_score(system_answer, expected, question),
                "baseScore": answer_score(base_answer, expected, question),
                "correct": is_correct(system_answer, expected, question),
                "baseCorrect": is_correct(base_answer, expected, question),
                "confidence": confidence,
                "retrieved": len(passages),
            }
        )

    with open(ctx.run_dir / "evaluation.jsonl", "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    ctx.set_outputs(metrics=evaluation_metrics(results, float(config.get("min_improvement_over_baseline_pct", 10))))


def load_benchmark(corpus_files: list[Path]) -> tuple[list[tuple[list[dict], str]], str]:
    """(domande, provenienza). Una domanda = (conversazione fino all'ultima
    domanda dell'utente, risposta attesa)."""
    benchmark_files = [p for p in corpus_files if is_benchmark_file(p)]
    if benchmark_files:
        conversations, _ = load_conversations(benchmark_files)
        source = ", ".join(p.name for p in benchmark_files)
    else:
        conversations = load_sft_dataset(training_files(corpus_files), seed=SEED).eval
        source = "esempi tenuti da parte dal fine-tuning (nessun file benchmark nel corpus)"
    items = []
    for conversation in conversations:
        last_answer = max(i for i, m in enumerate(conversation) if m["role"] == "assistant")
        items.append((conversation[:last_answer], conversation[last_answer]["content"]))
    if not items:
        raise RunRejected(JobErrorCode.missing_training_data, f"Il benchmark non contiene domande valide ({source}).")
    return items, source


def with_context(messages: list[dict], passages: list[str]) -> list[dict]:
    """La conversazione con i frammenti recuperati in un messaggio di sistema."""
    if not passages:
        return messages
    context = "\n\n".join(f"[{i}] {passage}" for i, passage in enumerate(passages, start=1))
    system = f"{CONTEXT_INSTRUCTION}\n\n{context}"
    if messages and messages[0]["role"] == "system":
        return [{"role": "system", "content": f"{messages[0]['content']}\n\n{system}"}, *messages[1:]]
    return [{"role": "system", "content": system}, *messages]


def generate(model, tokenizer, messages: list[dict]) -> tuple[str, float]:
    """(risposta, sicurezza). La sicurezza è la media geometrica delle
    probabilità dei token generati: vicina a 1 se il modello non ha mai
    esitato tra alternative."""
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output.sequences[0, inputs["input_ids"].shape[1] :]
    log_probs = [
        torch.log_softmax(scores[0].float(), dim=-1)[token].item() for scores, token in zip(output.scores, generated)
    ]
    confidence = math.exp(sum(log_probs) / len(log_probs)) if log_probs else 0.0
    return tokenizer.decode(generated, skip_special_tokens=True).strip(), confidence


def evaluation_metrics(results: list[dict], min_improvement_pct: float) -> list[dict]:
    accuracy = sum(r["correct"] for r in results) / len(results)
    base_accuracy = sum(r["baseCorrect"] for r in results) / len(results)
    improvement_pct = (accuracy - base_accuracy) * 100
    if improvement_pct >= min_improvement_pct:
        accuracy_status = ThresholdStatus.above
    elif improvement_pct > 0:
        accuracy_status = ThresholdStatus.at_limit
    else:
        accuracy_status = ThresholdStatus.below

    wins = win_rate([r["score"] for r in results], [r["baseScore"] for r in results])
    ece = expected_calibration_error([r["confidence"] for r in results], [r["correct"] for r in results])
    return [
        {
            "type": MetricType.answer_accuracy.value,
            "value": f"{accuracy:.0%} (base {base_accuracy:.0%})",
            "thresholdStatus": accuracy_status.value,
        },
        {
            "type": MetricType.win_rate_vs_base_model.value,
            "value": f"{wins:.0%}",
            "thresholdStatus": _status(wins >= WIN_RATE_TARGET, wins >= 0.5).value,
        },
        {
            "type": MetricType.expected_calibration_error.value,
            "value": f"{ece:.2f}",
            "thresholdStatus": _status(ece <= CALIBRATION_TARGET, ece <= CALIBRATION_LIMIT).value,
        },
    ]


def _status(above: bool, at_limit: bool) -> ThresholdStatus:
    if above:
        return ThresholdStatus.above
    return ThresholdStatus.at_limit if at_limit else ThresholdStatus.below


def _load_model(model_dir: str, strategy: str | None, use_cuda: bool):
    compute_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16
    if strategy == "inference_4bit":
        if not use_cuda:
            raise RunRejected(JobErrorCode.no_gpu, "La quantizzazione a 4 bit richiede una GPU CUDA.")
        from transformers import BitsAndBytesConfig

        return AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=compute_dtype,
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype
            ),
        )
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=compute_dtype if use_cuda else torch.float32)
    return model.to("cuda") if use_cuda else model
