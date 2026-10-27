"""
    Runner della fase Valutazione: misura il sistema prodotto dalla pipeline
    (modello student + adapter delle fasi precedenti + contesto recuperato
    dall'indice RAG) contro il modello base da solo, su un benchmark di
    domande con risposta attesa.

    - Benchmark: i file .jsonl del corpus con "benchmark" nel nome (esclusi
      dal fine-tuning e dall'indice RAG, vedi lib.runners.sft_data); se non
      ce ne sono, gli esempi che il fine-tuning tiene da parte per valutarsi.
      Al massimo benchmark_size domande con risposta. Le righe con
      "unanswerable": true sono domande senza risposta nel corpus, per
      misurare l'astensione; se non ce ne sono, le genera il teacher.
    - Parti del benchmark: ogni domanda è "sviluppo" o "verifica" (campo
      "split" della riga; altrimenti, in ogni categoria, il VERIFICATION_SHARE
      delle domande con l'hash più basso va in verifica: divisione stabile e
      bilanciata tra le categorie). benchmark_split sceglie
      la parte: "sviluppo" (predefinita) mentre si correggono parametri e
      dati, "verifica" una volta sola alla fine per una misura non
      influenzata dalle correzioni, "tutto" per entrambe. L'analisi
      preliminare usa sempre la parte di sviluppo.
    - Punteggio sui dati della risposta attesa (numeri, nomi, parole che la
      domanda non contiene già: lib.runners.answer_scoring) e, se la pipeline
      ha un teacher, il suo giudizio (lib.runners.judge), che prevale.
    - Metriche: accuratezza (con quella del modello base), win rate rispetto
      al modello base, errore di calibrazione (ECE) del sistema, ricavato
      dalle probabilità dei token generati; con il giudice anche win rate
      rispetto allo stesso adapter senza RAG, fedeltà ai brani recuperati,
      astensione corretta e costo del giudice.
    - Controllo del guadagno (adapter e indice RAG presenti): le stesse
      domande con il modello base e gli stessi brani e, se l'adapter viene da
      un fine-tuning ripartito da un altro adapter (previousAdapter, es. la
      distillazione), anche con quello. Si tiene il migliore, a pari merito
      il più semplice (base, poi adapter precedente): metrica adapter_gain e
      outputModel per le fasi successive, Deployment compreso ("baseOnly" per
      il modello base, l'adapter precedente se è lui il migliore).
    - Strumenti (se la pipeline ne ha: RunSpec.tools): scenari generati e
      giudicati come in lib.runners.tool_eval, con lo student che usa gli
      strumenti sui simulatori; metriche D1-D5 del sistema valutato, con
      quelle del modello base accanto. Senza benchmark di documenti si
      valutano solo gli strumenti. La scelta tra modello base, adapter
      precedente e adapter usa la media delle componenti disponibili
      (accuratezza sui documenti, compito completato con gli strumenti).
    - Dettaglio domanda per domanda in run_dir/evaluation.jsonl (documenti) e
      run_dir/tool_evaluation.jsonl (strumenti).
"""
import hashlib
import json
import math
import os
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.models import JobErrorCode, MetricType, ThresholdStatus
from lib.runners.abstention import same_question
from lib.runners.answer_scoring import answer_score, expected_calibration_error, is_correct, win_rate
from lib.runners.context import RunContext
from lib.runners.hf_download import download_model
from lib.runners.judge import Judge
from lib.runners.rag_index import Retriever, VectorIndex
from lib.runners.rag_prompt import CONTEXT_INSTRUCTION, NO_CONTEXT, with_context  # noqa: F401
from lib.runners.sft_data import conversation_from_record, is_benchmark_file, load_sft_dataset, training_files
from lib.teacher import teacher_budget_eur, teacher_client_from_spec

SEED = 42
PASSAGE_LOG_CHARS = 400
MAX_NEW_TOKENS = 128
WIN_RATE_TARGET = 0.6
CALIBRATION_TARGET = 0.10
CALIBRATION_LIMIT = 0.20
FAITHFULNESS_TARGET = 0.9
FAITHFULNESS_LIMIT = 0.8
ABSTENTION_TARGET = 0.9
ABSTENTION_LIMIT = 0.7
FALSE_ABSTENTION_TARGET = 0.1
FALSE_ABSTENTION_LIMIT = 0.2


# Parti del benchmark (select_split).
DEVELOPMENT, VERIFICATION, ALL_SPLITS = "sviluppo", "verifica", "tutto"
BENCHMARK_SPLITS = (DEVELOPMENT, VERIFICATION, ALL_SPLITS)
VERIFICATION_SHARE = 0.3

@dataclass
class BenchmarkItem:
    messages: list[dict]  # la conversazione fino all'ultima domanda dell'utente
    expected: str | None  # None: domanda senza risposta nel corpus
    # Il tipo di domanda, se il benchmark lo indica ("category": es. "sigla",
    # "multi_documento"): l'accuratezza si riporta anche per categoria.
    category: str | None = None
    split: str | None = "sviluppo"  # "sviluppo" o "verifica", vedi select_split

    @property
    def question(self) -> str:
        return self.messages[-1]["content"]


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
    try:
        items, source = load_benchmark(get_corpus_storage().local_files(spec.pipeline_id))
    except RunRejected as exc:
        # Una pipeline con strumenti si valuta anche senza benchmark di documenti.
        if not spec.tools or exc.code != JobErrorCode.missing_training_data:
            raise
        items, source = [], "nessun benchmark di documenti: si valutano solo gli strumenti"
    split = str(config.get("benchmark_split", DEVELOPMENT))
    if items:
        items, split = select_split(items, split)
        source += f" (parte: {split})"
    answerable = [item for item in items if item.expected is not None][: int(config.get("benchmark_size", 150))]
    unanswerable = [item for item in items if item.expected is None]
    seen = (spec.input_model or {}).get("abstentionQuestions", [])
    for item in unanswerable:
        if any(same_question(item.question, s) for s in seen):
            print(f"Attenzione: domanda senza risposta del benchmark già vista in addestramento: {item.question}", flush=True)
    print(f"Benchmark: {len(answerable)} domande con risposta, {len(unanswerable)} senza, da {source}", flush=True)

    judge = None
    if spec.teacher is not None:
        judge = Judge(teacher_client_from_spec(spec.teacher), teacher_budget_eur(spec.teacher))
        print(f"Giudice: {judge.teacher.model}", flush=True)
    else:
        print("Nessun teacher: niente giudice, quindi niente fedeltà, astensione e win rate senza RAG", flush=True)

    ctx.report_progress(3, f"caricamento di {spec.model.hf_repo}")
    model_dir = download_model(spec.model.hf_repo)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(model_dir, spec.strategy, use_cuda)
    adapter = spec.input_model
    previous = (adapter or {}).get("previousAdapter")
    if previous and not Path(previous.get("path", "")).is_dir():
        print(f"Adapter precedente non trovato ({previous.get('path')}): niente confronto con lui", flush=True)
        previous = None
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter["path"])
        if previous:
            model.load_adapter(previous["path"], adapter_name="previous")
    model.eval()

    retriever = None
    if spec.input_index is not None:
        ctx.report_progress(6, "caricamento dell'indice RAG")
        retriever = Retriever(VectorIndex.load(Path(spec.input_index["path"])))

    def retrieved_chunks(question: str):
        if retriever is None:
            return None
        return [retriever.index.chunks[i] for i, _ in retriever.retrieve(question, retriever.index.manifest["topK"])]

    def retrieve(question: str) -> list[str] | None:
        chunks = retrieved_chunks(question)
        return None if chunks is None else [chunk.text for chunk in chunks]

    if judge is not None and answerable and not unanswerable:
        ctx.report_progress(7, "domande senza risposta per l'astensione")
        count = int(config.get("abstention_questions", min(20, max(5, len(answerable) // 4))))
        unanswerable = generate_unanswerable(judge, answerable, count, retrieve, seen)

    def base_model():
        # Il modello base: senza adapter e senza contesto, com'era prima della pipeline.
        return model.disable_adapter() if adapter is not None else nullcontext()

    results = []
    total = len(answerable) + len(unanswerable)
    for number, item in enumerate([*answerable, *unanswerable], start=1):
        ctx.report_progress(8 + 88 * (number - 1) / total, f"domanda {number}/{total}")
        chunks = retrieved_chunks(item.question)
        passages = None if chunks is None else [chunk.text for chunk in chunks]
        answer, confidence = generate(model, tokenizer, with_context(item.messages, passages))
        grade = judge.grade(item.question, answer, item.expected, passages) if judge else None
        result = {
            "question": item.question,
            "expected": item.expected,
            "unanswerable": item.expected is None,
            "category": item.category,
            "answer": answer,
            "confidence": confidence,
            "retrieved": len(passages or []),
            # Per capire un errore: quali brani ha ricevuto il modello.
            "passages": [
                {"source": c.source, "section": c.section, "text": c.text[:PASSAGE_LOG_CHARS]} for c in chunks or []
            ],
            "abstained": grade.abstained if grade else None,
            "faithful": grade.faithful if grade else None,
            "judgeReason": grade.reason if grade else None,
        }
        if adapter is not None and passages is not None:
            # Il modello base con gli stessi brani: l'adapter serve solo se fa meglio.
            with base_model():
                base_rag_answer, _ = generate(model, tokenizer, with_context(item.messages, passages))
            base_rag_grade = judge.grade(item.question, base_rag_answer, item.expected, passages) if judge else None
            base_rag_correct = base_rag_grade.correct if base_rag_grade else None
            if base_rag_correct is None and item.expected is not None:
                base_rag_correct = is_correct(base_rag_answer, item.expected, item.question)
            result.update({"baseRagAnswer": base_rag_answer, "baseRagCorrect": base_rag_correct})
            if previous:
                model.set_adapter("previous")
                previous_answer, _ = generate(model, tokenizer, with_context(item.messages, passages))
                model.set_adapter("default")
                previous_grade = judge.grade(item.question, previous_answer, item.expected, passages) if judge else None
                previous_correct = previous_grade.correct if previous_grade else None
                if previous_correct is None and item.expected is not None:
                    previous_correct = is_correct(previous_answer, item.expected, item.question)
                result.update({"previousRagAnswer": previous_answer, "previousRagCorrect": previous_correct})
        if item.expected is None:
            result["correct"] = grade.correct if grade else None
            results.append(result)
            continue

        with base_model():
            base_answer, _ = generate(model, tokenizer, item.messages)
        base_grade = judge.grade(item.question, base_answer, item.expected, None) if judge else None
        # Lo stesso adapter senza contesto recuperato: quanto aggiunge il RAG.
        no_rag_answer = None
        if retriever is not None:
            no_rag_answer = generate(model, tokenizer, item.messages)[0] if adapter is not None else base_answer
        token_correct = is_correct(answer, item.expected, item.question)
        base_token_correct = is_correct(base_answer, item.expected, item.question)
        result.update(
            {
                "baseAnswer": base_answer,
                "noRagAnswer": no_rag_answer,
                "score": answer_score(answer, item.expected, item.question),
                "baseScore": answer_score(base_answer, item.expected, item.question),
                "tokenCorrect": token_correct,
                "correct": grade.correct if grade and grade.correct is not None else token_correct,
                "baseCorrect": base_grade.correct if base_grade and base_grade.correct is not None else base_token_correct,
                "winVsNoRag": (
                    judge.compare(item.question, item.expected, answer, no_rag_answer)
                    if judge and no_rag_answer is not None
                    else None
                ),
            }
        )
        results.append(result)

    with open(ctx.run_dir / "evaluation.jsonl", "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    judge_cost = None
    if judge is not None:
        judge_cost = judge.spent_eur
        usage = judge.teacher.usage
        print(
            f"Giudice: {usage.requests} richieste, {usage.input_tokens}+{usage.output_tokens} token, "
            f"circa {judge_cost:.2f} €, risposte illeggibili {judge.unreadable_replies}"
            + (" (budget esaurito: parte delle domande senza giudizio)" if judge.exhausted else ""),
            flush=True,
        )
    by_category = accuracy_by_category(results)
    if by_category:
        print("Per categoria: " + ", ".join(f"{c} {v['correct']}/{v['total']}" for c, v in by_category.items()), flush=True)
    has_answers = any(not r.get("unanswerable") for r in results)
    metrics = evaluation_metrics(results, float(config.get("min_improvement_over_baseline_pct", 10)), judge_cost) \
        if has_answers else []
    report = {"benchmarkSplit": split, "questions": len(results)}
    if by_category:
        report["byCategory"] = by_category
    tool_scores = None
    if spec.tools and judge is not None:
        tool_metrics_list, tool_report, tool_scores = _tool_evaluation(
            ctx, spec, config, model, tokenizer, adapter, previous, base_model, retriever, judge)
        metrics += tool_metrics_list
        report["tools"] = tool_report
        judge_cost = judge.spent_eur
        if not has_answers:
            metrics.append({"type": MetricType.teacher_cost.value, "value": f"{judge_cost:.2f} €",
                            "thresholdStatus": ThresholdStatus.above.value})
    output_model = None
    gain = combined_choice(adapter_gain(results), tool_scores)
    if gain is not None:
        metrics.append(gain["metric"])
        report["adapterGain"] = {k: v for k, v in gain.items() if k != "metric"}
        print(f"Guadagno dell'adapter: {gain['summary']} -> {CHOICE_TEXT[gain['choice']]}", flush=True)
        if gain["choice"] == "base":
            output_model = {
                "baseOnly": True,
                "baseModel": spec.model.hf_repo,
                "discardedAdapterJob": adapter.get("jobId"),
                "reason": gain["summary"],
            }
        elif gain["choice"] == "previous":
            # Le fasi successive ripartono dall'adapter precedente; le domande
            # di astensione viste in addestramento restano quelle di tutta la catena.
            output_model = {**previous, "abstentionQuestions": adapter.get("abstentionQuestions", []),
                            "abstentionFiles": adapter.get("abstentionFiles", []),
                            "discardedAdapterJob": adapter.get("jobId"), "reason": gain["summary"]}
    ctx.set_outputs(metrics=metrics, cost=judge_cost, report=report or None, model=output_model)


CHOICE_TEXT = {
    "adapter": "si tiene l'adapter",
    "previous": "proposto l'adapter precedente (senza l'ultimo addestramento) con RAG",
    "base": "proposto il modello base con RAG",
}


TOOL_MAX_NEW_TOKENS = 512
# La scelta combinata esclude un adapter che peggiora così tanto su documenti o strumenti.
MAX_COMPONENT_LOSS = 0.05
TOOL_SYSTEMS = ("base", "previous", "adapter")


def _tool_evaluation(ctx, spec, config, model, tokenizer, adapter, previous, base_model, retriever, judge):
    """(metriche D1-D5, report, {sistema: compito completato}) per gli
    strumenti della pipeline: lo student (adapter, adapter precedente e
    modello base) lavora sugli scenari del benchmark degli strumenti."""
    from lib.runners.tool_eval import evaluate_scenario, metric_status, reusable_benchmark, tool_benchmark, tool_metrics
    from lib.runners.tool_prompt import functions, system_message
    from lib.runners.tool_use import data_hints, prepare_databases, with_schemas
    from lib.task_profile import profile_prompt
    from lib.tools.sim.environment import Environment

    teacher = judge.teacher
    context = profile_prompt(spec.task_profile)
    ctx.report_progress(60, "strumenti: preparazione dei simulatori")
    databases = prepare_databases(teacher, spec.tools, ctx.run_dir / "database", context)
    tools = with_schemas(spec.tools, databases)
    function_list = functions(tools)
    system = system_message()

    def search(query: str, limit: int) -> list[dict]:
        chunks = retriever.index.chunks
        return [{"documento": chunks[i].source, "sezione": chunks[i].section, "testo": chunks[i].text[:1200]}
                for i, _ in retriever.retrieve(query, limit)]

    titles = list(dict.fromkeys(c.section for c in retriever.index.chunks if c.section)) if retriever else []

    def make_env(scenario: dict, seed: int = 0) -> Environment:
        return Environment(tools, teacher=teacher, search=search if retriever else None, databases=databases,
                           context=context, forced_errors=1 if scenario["tipo"] == "errore_strumento" else 0, seed=seed)

    # Il benchmark della pipeline, se c'è e vale per questi strumenti: le prove
    # si confrontano solo sugli stessi scenari (rigenerato, il risultato del
    # modello base oscillava tra 71% e 84%). Altrimenti se ne genera uno nuovo,
    # che il worker salva nella pipeline (lib.execution.keep_tool_benchmark).
    per_tool = int(config.get("tool_benchmark_per_tool", 10))
    path = ctx.run_dir / "tool_benchmark.jsonl"
    new_benchmark = None
    benchmark = reusable_benchmark(spec.tool_benchmark, tools, per_tool)
    if benchmark is not None:
        origin = "della pipeline, riusato"
    elif path.exists():
        benchmark = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        origin = "nuovo"
    else:
        ctx.report_progress(62, "strumenti: scenari del benchmark")
        benchmark = tool_benchmark(teacher, tools, make_env, per_tool, context, data_hints(databases, titles), seed=17)
        path.write_text("\n".join(json.dumps(b, ensure_ascii=False) for b in benchmark), encoding="utf-8")
        origin = "nuovo"
    if origin == "nuovo":
        new_benchmark = {"tools": sorted(t["name"] for t in tools), "perTool": per_tool, "scenarios": benchmark}
    print(f"Benchmark degli strumenti: {len(benchmark)} scenari ({origin})", flush=True)

    def generator(system_name: str):
        def generate_text(messages: list[dict]) -> str:
            inputs = tokenizer.apply_chat_template(messages, tools=function_list, add_generation_prompt=True,
                                                   return_tensors="pt", return_dict=True).to(model.device)
            with torch.no_grad():
                output = model.generate(**inputs, max_new_tokens=TOOL_MAX_NEW_TOKENS, do_sample=False,
                                        pad_token_id=tokenizer.pad_token_id)
            text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
            return text.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip()

        def run(messages: list[dict]) -> str:
            if system_name == "base":
                with base_model():
                    return generate_text(messages)
            model.set_adapter("previous" if system_name == "previous" else "default")
            return generate_text(messages)

        return run

    systems = [s for s in TOOL_SYSTEMS if s == "base" or (s == "adapter" and adapter is not None)
               or (s == "previous" and previous)]
    rows, scores = [], {}
    for index, name in enumerate(systems):
        results = []
        for number, scenario in enumerate(benchmark, start=1):
            ctx.report_progress(64 + 34 * (index * len(benchmark) + number) / max(1, len(systems) * len(benchmark)),
                                f"strumenti: {name}, scenario {number}/{len(benchmark)}")
            result = evaluate_scenario(generator(name), teacher, tools, make_env(scenario, number), scenario, system,
                                       context)
            results.append({**result, "system": name})
        rows += results
        scores[name] = tool_metrics(results)
    with open(ctx.run_dir / "tool_evaluation.jsonl", "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    evaluated = "adapter" if "adapter" in scores else "base"
    mine, base = scores[evaluated], scores["base"]
    print("Strumenti: " + "; ".join(f"{n}: scelta {s['selection']:.0%}, argomenti {s['arguments']:.0%}, inventate "
                                    f"{s['hallucinated']:.0%}, completati {s['completion']:.0%}, non sicure {s['unsafe']}"
                                    for n, s in scores.items()), flush=True)
    compare = evaluated != "base"
    metrics = [
        {"type": MetricType.tool_selection_accuracy.value,
         "value": f"{mine['selection']:.0%}" + (f" (base {base['selection']:.0%})" if compare else ""),
         "thresholdStatus": metric_status("selection", mine["selection"])},
        {"type": MetricType.tool_argument_validity.value,
         "value": f"{mine['arguments']:.0%}" + (f" (base {base['arguments']:.0%})" if compare else ""),
         "thresholdStatus": metric_status("arguments", mine["arguments"])},
        {"type": MetricType.tool_hallucinated_calls.value,
         "value": f"{mine['hallucinated']:.0%}" + (f" (base {base['hallucinated']:.0%})" if compare else ""),
         "thresholdStatus": metric_status("hallucinated", mine["hallucinated"])},
        {"type": MetricType.tool_task_completion.value,
         "value": f"{mine['completion']:.0%}" + (f" (base {base['completion']:.0%})" if compare else ""),
         "thresholdStatus": metric_status("completion", mine["completion"])},
        {"type": MetricType.tool_unsafe_actions.value, "value": str(mine["unsafe"]),
         "thresholdStatus": metric_status("unsafe", mine["unsafe"])},
    ]
    report = {"scenarios": len(benchmark), "bySystem": scores, **({"newBenchmark": new_benchmark} if new_benchmark else {})}
    return metrics, report, {n: s["completion"] for n, s in scores.items()}


def combined_choice(doc_gain: dict | None, tool_scores: dict | None) -> dict | None:
    """La scelta tra modello base, adapter precedente e adapter: con i soli
    documenti è adapter_gain; con gli strumenti ogni sistema ha la media delle
    componenti disponibili (accuratezza sui documenti, compito completato con
    gli strumenti) e si sceglie il migliore, a pari merito il più semplice.
    Un adapter che perde più di MAX_COMPONENT_LOSS rispetto al modello base
    su una delle due componenti è escluso anche se la media lo favorisce:
    un agente non deve peggiorare sui documenti per migliorare con gli
    strumenti, né viceversa."""
    if not tool_scores or len(tool_scores) < 2:
        return doc_gain
    doc = {} if doc_gain is None else {"base": doc_gain["baseRag"], "adapter": doc_gain["adapter"],
                                       **({"previous": doc_gain["previousRag"]} if doc_gain.get("previousRag") is not None else {})}
    scores = {}
    for name in TOOL_SYSTEMS:
        parts = [part[name] for part in (doc, tool_scores) if name in part]
        if parts:
            scores[name] = sum(parts) / len(parts)
    labels = {"base": "modello base", "previous": "adapter precedente", "adapter": "adapter"}
    excluded = {}
    for name in scores:
        losses = [(label, part["base"] - part[name]) for label, part in (("documenti", doc), ("strumenti", tool_scores))
                  if name != "base" and name in part and "base" in part]
        worst = max(losses, key=lambda loss: loss[1], default=None)
        if worst and worst[1] > MAX_COMPONENT_LOSS:
            excluded[name] = f"{labels[name]} escluso: {worst[1] * 100:.0f} punti in meno sui {worst[0]}"
    allowed = [n for n in scores if n not in excluded]
    choice = max(allowed, key=lambda n: scores[n])  # nell'ordine di TOOL_SYSTEMS: a pari merito il più semplice
    summary = ", ".join(f"{labels[n]} {scores[n]:.0%}" for n in scores) + " (media di documenti e strumenti)" \
        if doc else ", ".join(f"{labels[n]} {scores[n]:.0%}" for n in scores) + " (compiti completati con gli strumenti)"
    if excluded:
        summary += "; " + "; ".join(excluded.values())
    best_other = max((v for n, v in scores.items() if n != "adapter"), default=0.0)
    keep = choice == "adapter"
    return {
        **(doc_gain or {}), "choice": choice, "keepAdapter": keep, "summary": summary, "combined": scores,
        "metric": {
            "type": MetricType.adapter_gain.value,
            "value": f"{(scores.get('adapter', 0) - best_other) * 100:+.0f} punti ({summary})"
                     + ("" if keep else f": {CHOICE_TEXT[choice]}"),
            "thresholdStatus": (ThresholdStatus.above if keep else ThresholdStatus.below).value,
        },
    }


def adapter_gain(results: list[dict]) -> dict | None:
    """Accuratezza (domande con e senza risposta) dell'adapter con RAG, del
    modello base con gli stessi brani e, se c'è, dell'adapter precedente,
    sulle domande giudicate per tutti. Si sceglie il migliore; a pari merito
    il più semplice: base, poi adapter precedente, poi adapter."""
    paired = [r for r in results if r.get("baseRagCorrect") is not None and r.get("correct") is not None]
    with_previous = bool(paired) and all(r.get("previousRagCorrect") is not None for r in paired)
    if not paired:
        return None
    adapter = sum(bool(r["correct"]) for r in paired) / len(paired)
    base_rag = sum(bool(r["baseRagCorrect"]) for r in paired) / len(paired)
    previous = sum(bool(r["previousRagCorrect"]) for r in paired) / len(paired) if with_previous else None
    candidates = [("base", base_rag), *([("previous", previous)] if with_previous else []), ("adapter", adapter)]
    choice = max(candidates, key=lambda c: c[1])[0]  # max tiene il primo a pari merito
    keep = choice == "adapter"
    summary = f"adapter {adapter:.0%}" + (f", adapter precedente {previous:.0%}" if with_previous else "") \
        + f", modello base con RAG {base_rag:.0%}"
    by_category: dict[str, dict] = {}
    for r in paired:
        if r.get("category"):
            entry = by_category.setdefault(r["category"], {"correct": 0, "total": 0})
            entry["total"] += 1
            entry["correct"] += bool(r["baseRagCorrect"])
    best_other = max(base_rag, previous or 0.0)
    return {
        "adapter": round(adapter, 3),
        "baseRag": round(base_rag, 3),
        "previousRag": round(previous, 3) if with_previous else None,
        "questions": len(paired),
        "choice": choice,
        "keepAdapter": keep,
        "summary": summary,
        "byCategoryBaseRag": by_category,
        "metric": {
            "type": MetricType.adapter_gain.value,
            "value": f"{(adapter - best_other) * 100:+.0f} punti ({summary})" + ("" if keep else f": {CHOICE_TEXT[choice]}"),
            "thresholdStatus": (ThresholdStatus.above if keep else ThresholdStatus.below).value,
        },
    }


def accuracy_by_category(results: list[dict]) -> dict[str, dict]:
    """{categoria: {correct, total}}: per le domande senza risposta "corretta"
    vuol dire astenersi. Vuoto se il benchmark non ha categorie."""
    counts: dict[str, dict] = {}
    for r in results:
        if not r.get("category"):
            continue
        entry = counts.setdefault(r["category"], {"correct": 0, "total": 0})
        entry["total"] += 1
        entry["correct"] += bool(r.get("correct"))
    return counts


def generate_unanswerable(
    judge: Judge, answerable: list[BenchmarkItem], count: int, retrieve, seen: list[str]
) -> list[BenchmarkItem]:
    """Domande senza risposta generate dal teacher, scartando quelle a cui i
    brani recuperati rispondono comunque (il teacher non vede tutto il corpus)
    e quelle già usate per insegnare l'astensione (seen)."""
    candidates = judge.unanswerable_questions([(i.question, i.expected) for i in answerable], count, avoid=seen)
    kept = []
    for question in candidates:
        if any(same_question(question, s) for s in seen):
            print(f"Scartata (già vista in addestramento): {question}", flush=True)
            continue
        passages = retrieve(question)
        if passages is not None and judge.answerable(question, passages) is not False:
            print(f"Scartata (il corpus risponde o verifica non riuscita): {question}", flush=True)
            continue
        kept.append(BenchmarkItem([{"role": "user", "content": question}], None))
    print(f"Domande senza risposta generate dal teacher: {len(kept)} su {len(candidates)}", flush=True)
    return kept


def load_benchmark(corpus_files: list[Path]) -> tuple[list[BenchmarkItem], str]:
    """(domande, provenienza)."""
    benchmark_files = [p for p in corpus_files if is_benchmark_file(p)]
    items = []
    if benchmark_files:
        source = ", ".join(p.name for p in benchmark_files)
        for path in benchmark_files:
            for line in path.read_text(encoding="utf-8").splitlines():
                item = _benchmark_item(line)
                if item is not None:
                    items.append(item)
        _assign_splits(items)
    else:
        source = "esempi tenuti da parte dal fine-tuning (nessun file benchmark nel corpus)"
        items = [_split(conversation) for conversation in load_sft_dataset(training_files(corpus_files), seed=SEED).eval]
    if not any(item.expected is not None for item in items):
        raise RunRejected(JobErrorCode.missing_training_data, f"Il benchmark non contiene domande valide ({source}).")
    return items, source


def select_split(items: list[BenchmarkItem], split: str) -> tuple[list[BenchmarkItem], str]:
    """Le domande della parte scelta ("sviluppo", "verifica" o "tutto") e il
    nome della parte usata: se la parte non ha domande con risposta (benchmark
    molto piccolo) si usa tutto il benchmark."""
    if split not in BENCHMARK_SPLITS:
        raise RunRejected(JobErrorCode.run_failed,
                          f"benchmark_split {split!r} non valido: ammessi {', '.join(BENCHMARK_SPLITS)}.")
    if split == ALL_SPLITS:
        return items, split
    chosen = [item for item in items if item.split == split]
    if not any(item.expected is not None for item in chosen):
        print(f"Attenzione: la parte {split!r} del benchmark non ha domande con risposta, uso tutto il benchmark",
              flush=True)
        return items, ALL_SPLITS
    return chosen, split


def _declared_split(record: dict) -> str | None:
    declared = str(record.get("split") or "").strip().lower()
    if declared in (DEVELOPMENT, "dev", "development"):
        return DEVELOPMENT
    if declared in (VERIFICATION, "test"):
        return VERIFICATION
    return None


def _assign_splits(items: list[BenchmarkItem]) -> None:
    """Le domande senza "split" dichiarato: in ogni categoria, il
    VERIFICATION_SHARE con l'hash della domanda più basso va in verifica."""
    by_category: dict[str | None, list[BenchmarkItem]] = {}
    for item in items:
        if item.split is None:
            by_category.setdefault(item.category, []).append(item)
    for group in by_category.values():
        group.sort(key=lambda i: hashlib.sha256(" ".join(re.findall(r"\w+", i.question.lower())).encode()).hexdigest())
        cut = round(len(group) * VERIFICATION_SHARE)
        for position, item in enumerate(group):
            item.split = VERIFICATION if position < cut else DEVELOPMENT


def _benchmark_item(line: str) -> BenchmarkItem | None:
    item = _parse_benchmark_item(line)
    if item is not None:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            record = {}
        item.split = _declared_split(record if isinstance(record, dict) else {})
    return item


def _parse_benchmark_item(line: str) -> BenchmarkItem | None:
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    if isinstance(record, dict) and record.get("unanswerable") is True:
        # Basta la domanda; un'eventuale risposta modello (l'astensione) si ignora.
        messages = [m for m in record.get("messages") or [] if isinstance(m, dict)]
        last_question = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=None)
        if last_question is None or not str(messages[last_question].get("content", "")).strip():
            return None
        return BenchmarkItem(messages[: last_question + 1], None, record.get("category") or "senza_risposta")
    conversation = conversation_from_record(record)
    if conversation is None:
        return None
    item = _split(conversation)
    item.category = record.get("category") if isinstance(record.get("category"), str) else None
    return item


def _split(conversation: list[dict]) -> BenchmarkItem:
    last_answer = max(i for i, m in enumerate(conversation) if m["role"] == "assistant")
    return BenchmarkItem(conversation[:last_answer], conversation[last_answer]["content"])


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


def evaluation_metrics(results: list[dict], min_improvement_pct: float, judge_cost: float | None = None) -> list[dict]:
    unanswerable = [r for r in results if r.get("unanswerable")]
    results = [r for r in results if not r.get("unanswerable")]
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
    metrics = [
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

    preferences = [r["winVsNoRag"] for r in results if r.get("winVsNoRag") is not None]
    if preferences:
        win_no_rag = sum(preferences) / len(preferences)
        metrics.append(
            {
                "type": MetricType.win_rate_vs_baseline_sft.value,
                "value": f"{win_no_rag:.0%}",
                "thresholdStatus": _status(win_no_rag >= WIN_RATE_TARGET, win_no_rag >= 0.5).value,
            }
        )

    faithful = [r["faithful"] for r in [*results, *unanswerable] if r.get("faithful") is not None]
    if faithful:
        faithfulness = sum(faithful) / len(faithful)
        metrics.append(
            {
                "type": MetricType.faithfulness_rag.value,
                "value": f"{faithfulness:.2f}",
                "thresholdStatus": _status(faithfulness >= FAITHFULNESS_TARGET, faithfulness >= FAITHFULNESS_LIMIT).value,
            }
        )

    abstentions = [r["abstained"] for r in unanswerable if r.get("abstained") is not None]
    if abstentions:
        rate = sum(abstentions) / len(abstentions)
        # Astenersi sempre darebbe il 100%: conta anche chi si astiene quando la risposta c'era.
        judged = [r["abstained"] for r in results if r.get("abstained") is not None]
        false_rate = sum(judged) / len(judged) if judged else 0.0
        metrics.append(
            {
                "type": MetricType.correct_abstention_rate.value,
                "value": f"{rate:.0%} (astensioni ingiustificate {false_rate:.0%})",
                "thresholdStatus": _status(
                    rate >= ABSTENTION_TARGET and false_rate <= FALSE_ABSTENTION_TARGET,
                    rate >= ABSTENTION_LIMIT and false_rate <= FALSE_ABSTENTION_LIMIT,
                ).value,
            }
        )

    if judge_cost is not None:
        metrics.append(
            {"type": MetricType.teacher_cost.value, "value": f"{judge_cost:.2f} €", "thresholdStatus": ThresholdStatus.above.value}
        )
    return metrics


def _status(above: bool, at_limit: bool) -> ThresholdStatus:
    if above:
        return ThresholdStatus.above
    return ThresholdStatus.at_limit if at_limit else ThresholdStatus.below


def load_model(model_dir: str, strategy: str | None, use_cuda: bool):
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
