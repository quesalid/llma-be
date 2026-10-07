"""
    Runner della fase Distillazione: il teacher scrive coppie domanda/risposta
    dai documenti del corpus (lib.runners.distill_data) e lo student si
    addestra su quelle con LoRA (lib.runners.sft_finetune.train_sft).

    - Parametri della fase: num_synthetic_prompts (coppie da generare),
      teacher_temperature, learning_rate, epochs, batch_size ("auto" o il
      numero di esempi per aggiornamento dei pesi), seed ("random" o un numero).
    - Budget: il teacher si ferma quando la spesa stimata raggiunge il budget
      della pipeline; se le coppie bastano si addestra comunque su quelle.
    - Risultato: l'adapter (PipelinePhase.outputModel), da cui il fine-tuning
      sui casi reali riparte; le coppie generate in run_dir/synthetic.jsonl.
    - Metriche provvisorie: coppie generate, costo del teacher, loss e
      perplexity. Quelle della specifica (compressione, perdita di
      accuratezza e latenza rispetto al teacher) richiedono un confronto
      diretto con il teacher, non ancora disponibile.
"""
import json
import random

import torch
from transformers import AutoTokenizer

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.context import RunContext
from lib.runners.distill_data import (
    adopt_previous_attempt,
    generate_pairs,
    generation_fingerprint,
    training_pairs,
)
from lib.runners.hf_download import download_model
from lib.runners.rag_build import build_chunks
from lib.runners.rag_documents import TEXT_SUFFIXES, extract_documents
from lib.runners.sft_data import MIN_EXAMPLES, load_sft_dataset
from lib.runners.sft_finetune import GRADIENT_ACCUMULATION_STEPS, ensure_training_device, sft_metrics, train_sft
from lib.teacher import teacher_budget_eur, teacher_client_from_spec

# Brani dati al teacher: abbastanza contesto per domande sensate, abbastanza
# brevi da tenere il costo per chiamata contenuto.
CHUNK_TOKENS = 400
CHUNK_OVERLAP = 40
SOURCE_SUFFIXES = {".pdf", *TEXT_SUFFIXES}
SYNTHETIC_FILE = "synthetic.jsonl"
# Relativo alla cartella del run, come cerca adopt_previous_attempt nei tentativi precedenti.
STATE_FILE = "checkpoints/generation_state.json"
# Generazione e addestramento si dividono la barra di avanzamento.
GENERATION_PROGRESS_END = 50


def run(ctx: RunContext) -> None:
    try:
        _run(ctx)
    except torch.cuda.OutOfMemoryError as exc:
        raise RunRejected(
            JobErrorCode.gpu_oom,
            f"Memoria GPU esaurita durante la distillazione ({exc}). Riduci LLMA_SFT_MAX_LENGTH o usa il cloud.",
        ) from exc


def _run(ctx: RunContext) -> None:
    spec = ctx.spec
    config = spec.config
    # Prima di spendere per il teacher: se poi non si potesse addestrare, la
    # generazione sarebbe denaro buttato.
    ensure_training_device()
    teacher = teacher_client_from_spec(spec.teacher)
    budget = teacher_budget_eur(spec.teacher)
    target = int(config.get("num_synthetic_prompts", 3000))

    ctx.report_progress(1, "lettura dei documenti del corpus")
    sources = [p for p in get_corpus_storage().local_files(spec.pipeline_id) if p.suffix.lower() in SOURCE_SUFFIXES]
    documents, skipped = extract_documents(sources)
    if skipped:
        print(f"File senza testo, saltati: {', '.join(skipped)}", flush=True)
    if not documents:
        raise RunRejected(
            JobErrorCode.missing_training_data,
            "Nessun documento da cui generare esempi: la distillazione usa i PDF con testo, i .txt e i .md del corpus.",
        )
    tokenizer = AutoTokenizer.from_pretrained(download_model(spec.model.hf_repo))
    chunks = build_chunks(tokenizer, documents, CHUNK_TOKENS, CHUNK_OVERLAP)

    temperature = float(config.get("teacher_temperature", 0.9))
    synthetic_path = ctx.run_dir / SYNTHETIC_FILE
    state_path = ctx.run_dir / STATE_FILE
    fingerprint = generation_fingerprint(teacher, chunks, temperature)
    adopted = adopt_previous_attempt(
        ctx.run_dir, spec.pipeline_id, fingerprint, synthetic_path, state_path, SYNTHETIC_FILE, STATE_FILE
    )
    if adopted:
        print(f"Riprese le coppie già generate dal tentativo precedente (job {adopted})", flush=True)
    generation = generate_pairs(
        teacher,
        chunks,
        target,
        synthetic_path,
        state_path,
        temperature=temperature,
        budget_eur=budget,
        fingerprint=fingerprint,
        on_progress=lambda done, total: ctx.report_progress(
            2 + (GENERATION_PROGRESS_END - 2) * done / total, f"generazione con il teacher: {done}/{total} coppie"
        ),
    )
    cost = teacher.usage.cost_eur(teacher.option)
    print(
        f"Generate {generation.pairs} coppie da {generation.chunks_used} brani "
        f"(risposte illeggibili: {generation.unparsable_replies}); teacher: {teacher.usage.requests} richieste, "
        f"{teacher.usage.input_tokens}+{teacher.usage.output_tokens} token, circa {cost:.2f} €",
        flush=True,
    )
    if generation.pairs < MIN_EXAMPLES:
        reason = "budget della pipeline esaurito" if generation.stopped_by_budget else "testo insufficiente"
        raise RunRejected(
            JobErrorCode.missing_training_data,
            f"Il teacher ha generato solo {generation.pairs} coppie ({reason}): ne servono almeno {MIN_EXAMPLES}.",
        )

    dataset = load_sft_dataset([training_pairs(synthetic_path, target)], seed=_seed(ctx, config))
    result = train_sft(
        ctx,
        dataset,
        config,
        progress_start=GENERATION_PROGRESS_END,
        progress_end=99,
        gradient_accumulation=_gradient_accumulation(config),
        seed=_seed(ctx, config),
    )
    ctx.set_outputs(
        metrics=[
            pairs_metric(generation.pairs, target, generation.stopped_by_budget),
            cost_metric(cost, budget),
            *sft_metrics(result.start_loss, result.final_loss),
        ],
        model=result.model,
        cost=cost,
    )


def _gradient_accumulation(config: dict) -> int:
    """batch_size "auto" = il valore predefinito, altrimenti esempi per aggiornamento."""
    value = config.get("batch_size", "auto")
    return int(value) if str(value).isdigit() and int(value) > 0 else GRADIENT_ACCUMULATION_STEPS


def _seed(ctx: RunContext, config: dict) -> int:
    """seed numerico dalla configurazione, oppure casuale ma fissato al
    primo avvio: alla ripresa servono la stessa divisione degli esempi e lo
    stesso addestramento."""
    value = config.get("seed", "random")
    if str(value).isdigit():
        return int(value)
    seed_path = ctx.checkpoint_dir / "seed.json"
    if seed_path.exists():
        return json.loads(seed_path.read_text())["seed"]
    seed = random.randint(0, 2**31 - 1)
    seed_path.write_text(json.dumps({"seed": seed}))
    return seed


def pairs_metric(pairs: int, target: int, stopped_by_budget: bool) -> dict:
    if pairs >= 0.9 * target:
        status = ThresholdStatus.above
    elif stopped_by_budget or pairs >= 0.5 * target:
        status = ThresholdStatus.at_limit
    else:
        status = ThresholdStatus.below
    return {"type": MetricType.synthetic_pairs.value, "value": f"{pairs}/{target}", "thresholdStatus": status.value}


def cost_metric(cost: float, budget: float | None) -> dict:
    if budget is None or cost <= 0.5 * budget:
        status = ThresholdStatus.above
    elif cost <= budget:
        status = ThresholdStatus.at_limit
    else:
        status = ThresholdStatus.below
    return {"type": MetricType.teacher_cost.value, "value": f"{cost:.2f} €", "thresholdStatus": status.value}
