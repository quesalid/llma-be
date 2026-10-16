"""
    Runner della fase Distillazione: il teacher scrive coppie domanda/risposta
    dai documenti del corpus (lib.runners.distill_data) e lo student si
    addestra su quelle con LoRA (lib.runners.sft_finetune.train_sft).

    - generation_mode "piano" (predefinito): esempi progettati dalla mappa
      del corpus (lib.runners.example_plan), divisi per entità, con
      iperparametri dal piano (hyperparameters "auto") e la copertura dei
      fatti come metrica; num_synthetic_prompts ne è il tetto. I tipi di
      domanda li propone il teacher dal profilo del compito e dal corpus
      (example_types "auto") oppure li fissa l'utente nello stesso
      parametro ("nome: descrizione; ..."); il report li riporta in quella
      forma. "libero": la generazione di coppie per brano descritta qui sotto.
    - Parametri della fase: num_synthetic_prompts (coppie da generare),
      teacher_temperature, learning_rate, epochs, batch_size ("auto" o il
      numero di esempi per aggiornamento dei pesi), seed ("random" o un numero).
    - Astensione: in più il teacher scrive domande senza risposta nei
      documenti (abstention_ratio, predefinito il 35% delle coppie), che lo
      student impara a declinare con brani simili ma non pertinenti come
      contesto (lib.runners.abstention); 0 le esclude.
    - Contesto: una quota delle coppie (context_share, predefinito metà) si
      addestra con il brano d'origine fra brani simili, nel formato del RAG
      (lib.runners.rag_prompt): il modello impara a cercare la risposta nei
      brani e, con gli esempi di astensione, a dire quando non c'è.
    - Budget: il teacher si ferma quando la spesa stimata raggiunge il budget
      della pipeline; se le coppie bastano si addestra comunque su quelle.
    - Risultato: l'adapter (PipelinePhase.outputModel), da cui il fine-tuning
      sui casi reali riparte; le coppie generate in run_dir/synthetic.jsonl.
    - Metriche provvisorie: coppie generate, costo del teacher, loss e
      perplexity (gli esempi di astensione sono nel log). Quelle della specifica (compressione, perdita di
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
from lib.runners.abstention import generate_abstention_examples, read_questions
from lib.runners.context import RunContext
from lib.runners.evaluate import load_benchmark
from lib.runners.example_plan import NEAR_MISS, build_plan, parse_types_param, types_text
from lib.runners.distill_data import (
    add_retrieved_context,
    adopt_previous_attempt,
    generate_pairs,
    generation_fingerprint,
    training_pairs,
)
from lib.runners.hf_download import download_model
from lib.runners.judge import Judge
from lib.runners.rag_build import build_chunks
from lib.runners.rag_documents import TEXT_SUFFIXES, extract_documents
from lib.runners.sft_data import MIN_EXAMPLES, SftDataset, load_sft_dataset
from lib.runners.sft_finetune import GRADIENT_ACCUMULATION_STEPS, ensure_training_device, sft_metrics, train_sft
from lib.teacher import teacher_budget_eur, teacher_client_from_spec

# Brani dati al teacher: abbastanza contesto per domande sensate, abbastanza
# brevi da tenere il costo per chiamata contenuto.
CHUNK_TOKENS = 400
CHUNK_OVERLAP = 40
SOURCE_SUFFIXES = {".pdf", *TEXT_SUFFIXES}
SYNTHETIC_FILE = "synthetic.jsonl"
ABSTENTION_FILE = "abstention.jsonl"
ABSTENTION_RATIO = 0.35
CONTEXT_FILE = "training_context.jsonl"
CONTEXT_SHARE = 0.5
# generation_mode "piano": sezioni fino a questa lunghezza (token dello student).
PLAN_SECTION_TOKENS = 600
COVERAGE_TARGET = 0.95
COVERAGE_MIN = 0.80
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
    if str(config.get("generation_mode", "piano")) == "piano":
        chunks = build_chunks(tokenizer, documents, PLAN_SECTION_TOKENS, 0, mode="sezioni")
        _run_planned(ctx, teacher, budget, chunks, config, target)
        return
    chunks = build_chunks(tokenizer, documents, CHUNK_TOKENS, CHUNK_OVERLAP, mode="finestra")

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
    print(
        f"Generate {generation.pairs} coppie da {generation.chunks_used} brani "
        f"(risposte illeggibili: {generation.unparsable_replies})",
        flush=True,
    )
    if generation.pairs < MIN_EXAMPLES:
        reason = "budget della pipeline esaurito" if generation.stopped_by_budget else "testo insufficiente"
        raise RunRejected(
            JobErrorCode.missing_training_data,
            f"Il teacher ha generato solo {generation.pairs} coppie ({reason}): ne servono almeno {MIN_EXAMPLES}.",
        )

    training_files = [training_pairs(synthetic_path, target)]
    abstention_count = round(float(config.get("abstention_ratio", ABSTENTION_RATIO)) * min(generation.pairs, target))
    if abstention_count > 0:
        ctx.report_progress(GENERATION_PROGRESS_END, "domande senza risposta per l'astensione")
        examples = _pairs(training_files[0])
        random.Random(_seed(ctx, config)).shuffle(examples)
        written, discarded = generate_abstention_examples(
            Judge(teacher, budget), examples, chunks, abstention_count, ctx.run_dir / ABSTENTION_FILE
        )
        print(f"Esempi di astensione: {written} (scartati {discarded}, il corpus rispondeva)", flush=True)
        if written:
            training_files.append(ctx.run_dir / ABSTENTION_FILE)
    context_share = float(config.get("context_share", CONTEXT_SHARE))
    if context_share > 0:
        training_files[0] = add_retrieved_context(
            training_files[0], chunks, context_share, _seed(ctx, config), ctx.run_dir / CONTEXT_FILE
        )
    cost = teacher.usage.cost_eur(teacher.option)
    print(
        f"Teacher: {teacher.usage.requests} richieste, {teacher.usage.input_tokens}+{teacher.usage.output_tokens} "
        f"token, circa {cost:.2f} €",
        flush=True,
    )

    dataset = load_sft_dataset(training_files, seed=_seed(ctx, config))
    result = train_sft(
        ctx,
        dataset,
        config,
        progress_start=GENERATION_PROGRESS_END,
        progress_end=99,
        gradient_accumulation=_gradient_accumulation(config),
        seed=_seed(ctx, config),
    )
    if ctx.run_dir / ABSTENTION_FILE in training_files:
        result.model["abstentionQuestions"] += read_questions(ctx.run_dir / ABSTENTION_FILE)
        result.model["abstentionFiles"] += [str((ctx.run_dir / ABSTENTION_FILE).resolve())]
    ctx.set_outputs(
        metrics=[
            pairs_metric(generation.pairs, target, generation.stopped_by_budget),
            cost_metric(cost, budget),
            *sft_metrics(result.start_loss, result.final_loss),
        ],
        model=result.model,
        cost=cost,
    )


def _run_planned(ctx: RunContext, teacher, budget: float | None, chunks, config: dict, cap: int) -> None:
    """generation_mode "piano": esempi progettati dalla mappa del corpus
    (lib.runners.example_plan), divisi per entità, iperparametri dal piano."""
    spec = ctx.spec
    excluded = [item.question for item in load_benchmark(get_corpus_storage().local_files(spec.pipeline_id))[0]]
    plan = build_plan(
        teacher, chunks, ctx.run_dir,
        budget_eur=budget, max_examples=cap, excluded_questions=excluded, seed=_seed(ctx, config),
        profile=spec.task_profile, types=parse_types_param(config.get("example_types")),
        on_progress=lambda done, total: ctx.report_progress(
            2 + (GENERATION_PROGRESS_END - 2) * done / total, f"mappa del corpus: sezione {done}/{total}"
        ),
    )
    for name, rows in (("plan_train.jsonl", plan.train), ("plan_eval.jsonl", plan.eval)):
        with open(ctx.run_dir / name, "w", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Tipi di domanda ({plan.types_source}): {types_text(plan.types)}", flush=True)
    print(
        f"Piano: {len(plan.facts)} fatti da {len(chunks)} sezioni; {len(plan.train)} esempi di addestramento e "
        f"{len(plan.eval)} di verifica (entità mai viste); per tipo: {plan.counts}; copertura dei fatti "
        f"{plan.coverage:.0%}" + (" (budget esaurito: piano parziale)" if plan.stopped_by_budget else ""),
        flush=True,
    )
    cost = teacher.usage.cost_eur(teacher.option)
    print(f"Teacher: {teacher.usage.requests} richieste, circa {cost:.2f} €", flush=True)
    if len(plan.train) < MIN_EXAMPLES:
        raise RunRejected(
            JobErrorCode.missing_training_data,
            f"Il piano ha prodotto solo {len(plan.train)} esempi di addestramento: ne servono almeno {MIN_EXAMPLES}.",
        )

    # Le domande quasi vere servono anche al fine-tuning (lib.runners.abstention).
    abstention = [r for r in plan.train if r["type"] == NEAR_MISS]
    abstention_path = ctx.run_dir / ABSTENTION_FILE
    with open(abstention_path, "w", encoding="utf-8") as file:
        for row in abstention:
            file.write(json.dumps({"messages": row["messages"], "abstention": True}, ensure_ascii=False) + "\n")

    dataset = SftDataset(
        train=[r["messages"] for r in plan.train], eval=[r["messages"] for r in plan.eval] or [plan.train[0]["messages"]]
    )
    result = train_sft(
        ctx, dataset, {**config, "hyperparameters": config.get("hyperparameters", "auto")},
        progress_start=GENERATION_PROGRESS_END, progress_end=99,
        gradient_accumulation=_gradient_accumulation(config), seed=_seed(ctx, config),
    )
    if abstention:
        result.model["abstentionQuestions"] += read_questions(abstention_path)
        result.model["abstentionFiles"] += [str(abstention_path.resolve())]
    examples = len(plan.train) + len(plan.eval)
    ctx.set_outputs(
        metrics=[
            {"type": MetricType.synthetic_pairs.value, "value": f"{examples} esempi progettati",
             "thresholdStatus": (ThresholdStatus.at_limit if plan.stopped_by_budget else ThresholdStatus.above).value},
            coverage_metric(plan.coverage),
            cost_metric(cost, budget),
            *sft_metrics(result.start_loss, result.final_loss),
        ],
        model=result.model,
        cost=cost,
        report={"plan": plan.counts, "facts": len(plan.facts), "train": len(plan.train), "eval": len(plan.eval),
                "coverage": round(plan.coverage, 3), "exampleTypes": types_text(plan.types),
                "exampleTypesSource": plan.types_source},
    )


def coverage_metric(coverage: float) -> dict:
    if coverage >= COVERAGE_TARGET:
        status = ThresholdStatus.above
    elif coverage >= COVERAGE_MIN:
        status = ThresholdStatus.at_limit
    else:
        status = ThresholdStatus.below
    return {"type": MetricType.fact_coverage.value, "value": f"{coverage:.0%}", "thresholdStatus": status.value}


def _pairs(path) -> list[tuple[str, str]]:
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            messages = json.loads(line)["messages"]
            pairs.append((messages[0]["content"], messages[1]["content"]))
    return pairs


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
