"""
    Runner dell'analisi preliminare: la prova rapida dei modelli student
    candidati, prima della distillazione (fase student_trial, indice -1).

    In un solo job:
    1. costruisce l'indice RAG del corpus con i parametri della fase RAG
       (lib.runners.rag_build.build_index); l'indice resta come outputIndex,
       disponibile alle fasi successive;
    2. valuta ogni candidato *senza adapter*, dal più piccolo, sulle domande
       del benchmark con il contesto recuperato: risposte corrette, fedeltà ai
       brani, astensione sulle domande senza risposta (se il benchmark non ne
       ha le genera il teacher), astensioni ingiustificate, calibrazione;
    3. raccomanda il più piccolo che supera tutte le soglie (TRIAL_THRESHOLDS):
       la dimensione giusta per il compito, non la più grande possibile. Se
       nessuno le supera, il migliore, con l'avvertenza.

    Parametri (phaseConfig, scritti da lib.student_trial): candidates
    [{id, hf_repo, params_billion}], rag {parametri della fase RAG},
    benchmark_size. Senza teacher non c'è giudice: solo l'accuratezza, con il
    punteggio a token critici.
    Risultato: PipelinePhase.report = {candidates: [...], recommended, reason,
    thresholds}; il dettaglio domanda per domanda in run_dir/trial.jsonl.
"""
import gc
import json
import os
import time
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer

from lib.backends.errors import RunRejected
from lib.corpus_storage import get_corpus_storage
from lib.feasibility import INFERENCE_STRATEGIES, estimate_vram_gb
from lib.model_catalog import StudentModel
from lib.models import JobErrorCode
from lib.runners.answer_scoring import expected_calibration_error, is_correct
from lib.runners.context import RunContext
from lib.runners.evaluate import (
    DEVELOPMENT,
    accuracy_by_category,
    generate,
    generate_unanswerable,
    load_benchmark,
    load_model,
    select_split,
)
from lib.runners.hf_download import download_model
from lib.runners.judge import Judge
from lib.runners.rag_build import build_index, save_index
from lib.runners.rag_prompt import with_context
from lib.teacher import teacher_budget_eur, teacher_client_from_spec

# Soglie per dire che un candidato basta per il compito.
TRIAL_THRESHOLDS = {
    "accuracy": 0.90,  # minimo
    "faithfulness": 0.90,  # minimo
    "abstention": 0.90,  # minimo
    "falseAbstention": 0.10,  # massimo
}
INDEX_PROGRESS_END = 15


@dataclass
class CandidateResult:
    id: str
    paramsBillion: float
    strategy: str
    accuracy: float
    faithfulness: float | None
    abstention: float | None
    falseAbstention: float | None
    ece: float
    failed: list[str]
    seconds: float
    byCategory: dict | None = None

    @property
    def passed(self) -> bool:
        return not self.failed

    def as_dict(self) -> dict:
        return {**self.__dict__, "passed": self.passed}


def run(ctx: RunContext) -> None:
    try:
        _run(ctx)
    except torch.cuda.OutOfMemoryError as exc:
        raise RunRejected(JobErrorCode.gpu_oom, f"Memoria GPU esaurita durante la prova degli student ({exc}).") from exc


def _run(ctx: RunContext) -> None:
    spec = ctx.spec
    config = spec.config
    use_cuda = torch.cuda.is_available()
    if not use_cuda and os.environ.get("LLMA_ALLOW_CPU_TRAINING") != "1":
        raise RunRejected(JobErrorCode.no_gpu, "La prova degli student genera risposte e richiede una GPU.")
    candidates = sorted(
        (StudentModel(**c) for c in config.get("candidates", [])), key=lambda m: m.params_billion
    )
    if not candidates:
        raise RunRejected(JobErrorCode.run_failed, "Nessun modello candidato da provare.")

    corpus_files = get_corpus_storage().local_files(spec.pipeline_id)
    index, retriever = build_index(
        corpus_files, config.get("rag", {}),
        lambda percent, message: ctx.report_progress(percent * INDEX_PROGRESS_END / 100, message),
    )
    index_ref = save_index(index, ctx.run_dir / "index", spec.job_id)

    items, source = load_benchmark(corpus_files)
    # La parte di verifica resta per la misura finale (lib.runners.evaluate).
    items, _ = select_split(items, DEVELOPMENT)
    answerable = [i for i in items if i.expected is not None][: int(config.get("benchmark_size", 150))]
    unanswerable = [i for i in items if i.expected is None]

    def retrieved(question: str) -> list:
        return [index.chunks[i] for i, _ in retriever.retrieve(question, index.manifest["topK"])]

    judge = None
    if spec.teacher is not None:
        judge = Judge(teacher_client_from_spec(spec.teacher), teacher_budget_eur(spec.teacher))
        if not unanswerable:
            count = int(config.get("abstention_questions", min(20, max(5, len(answerable) // 4))))
            unanswerable = generate_unanswerable(
                judge, answerable, count, lambda q: [c.text for c in retrieved(q)], seen=[]
            )
    else:
        print("Nessun teacher: senza giudice si misura solo l'accuratezza", flush=True)
    questions = [*answerable, *unanswerable]
    print(f"Benchmark: {len(answerable)} domande con risposta, {len(unanswerable)} senza, da {source}", flush=True)
    # I brani si recuperano una volta sola: sono gli stessi per tutti i candidati.
    contexts = [retrieved(item.question) for item in questions]

    results: list[CandidateResult] = []
    details = []
    span = (99 - INDEX_PROGRESS_END) / len(candidates)
    for number, candidate in enumerate(candidates):
        base = INDEX_PROGRESS_END + span * number

        def progress(done: int, total: int, label=candidate.id, base=base) -> None:
            ctx.report_progress(base + span * done / total, f"{label}: domanda {done}/{total}")

        result, answers = evaluate_candidate(candidate, questions, contexts, judge, use_cuda, progress)
        results.append(result)
        details += [{"candidate": candidate.id, **a} for a in answers]
        print(
            f"{candidate.id}: accuratezza {result.accuracy:.0%}, fedeltà {_pct(result.faithfulness)}, "
            f"astensione {_pct(result.abstention)}, astensioni ingiustificate {_pct(result.falseAbstention)}, "
            f"ECE {result.ece:.2f} -> {'supera le soglie' if result.passed else 'non supera: ' + ', '.join(result.failed)}"
            f" ({result.seconds:.0f}s)",
            flush=True,
        )

    with open(ctx.run_dir / "trial.jsonl", "w", encoding="utf-8") as file:
        for row in details:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    recommended, reason = recommend(results)
    cost = judge.spent_eur if judge is not None else None
    ctx.set_outputs(
        index=index_ref,
        cost=cost,
        report={
            "candidates": [r.as_dict() for r in results],
            "recommended": recommended,
            "reason": reason,
            "thresholds": TRIAL_THRESHOLDS,
            "questions": {"answerable": len(answerable), "unanswerable": len(unanswerable)},
            "judged": judge is not None,
        },
    )


def evaluate_candidate(candidate: StudentModel, questions, contexts, judge, use_cuda: bool, progress):
    """(risultato, risposte) di un candidato senza adapter, con il contesto recuperato."""
    start = time.time()
    strategy = inference_strategy(candidate, use_cuda)
    model_dir = download_model(candidate.hf_repo)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_model(model_dir, strategy, use_cuda).eval()
    answers = []
    try:
        for number, (item, chunks) in enumerate(zip(questions, contexts), start=1):
            progress(number - 1, len(questions))
            passages = [c.text for c in chunks]
            answer, confidence = generate(model, tokenizer, with_context(item.messages, passages))
            grade = judge.grade(item.question, answer, item.expected, passages) if judge else None
            if item.expected is None:
                correct = grade.correct if grade else None
            else:
                token_correct = is_correct(answer, item.expected, item.question)
                correct = grade.correct if grade and grade.correct is not None else token_correct
            answers.append(
                {
                    "question": item.question,
                    "expected": item.expected,
                    "unanswerable": item.expected is None,
                    "category": item.category,
                    "answer": answer,
                    "confidence": confidence,
                    "correct": correct,
                    "abstained": grade.abstained if grade else None,
                    "faithful": grade.faithful if grade else None,
                }
            )
    finally:
        # Libera la GPU per il candidato successivo.
        del model
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
    return trial_result(candidate, strategy, answers, time.time() - start), answers


def trial_result(candidate: StudentModel, strategy: str, answers: list[dict], seconds: float) -> CandidateResult:
    answerable = [a for a in answers if not a["unanswerable"]]
    unanswerable = [a for a in answers if a["unanswerable"]]
    accuracy = sum(bool(a["correct"]) for a in answerable) / len(answerable) if answerable else 0.0
    faithful = [a["faithful"] for a in answers if a["faithful"] is not None]
    abstained = [a["abstained"] for a in unanswerable if a["abstained"] is not None]
    false_abstained = [a["abstained"] for a in answerable if a["abstained"] is not None]
    result = CandidateResult(
        id=candidate.id,
        paramsBillion=candidate.params_billion,
        strategy=strategy,
        accuracy=round(accuracy, 3),
        faithfulness=_share(faithful),
        abstention=_share(abstained),
        falseAbstention=_share(false_abstained),
        ece=round(
            expected_calibration_error([a["confidence"] for a in answerable], [bool(a["correct"]) for a in answerable]),
            3,
        ) if answerable else 1.0,
        failed=[],
        seconds=round(seconds, 1),
    )
    result.failed = failed_thresholds(result)
    result.byCategory = accuracy_by_category(answers) or None
    return result


def failed_thresholds(result: CandidateResult) -> list[str]:
    """Le soglie non superate; quelle senza misura (niente giudice) non contano."""
    failed = []
    for name in ("accuracy", "faithfulness", "abstention"):
        value = getattr(result, name)
        if value is not None and value < TRIAL_THRESHOLDS[name]:
            failed.append(name)
    if result.falseAbstention is not None and result.falseAbstention > TRIAL_THRESHOLDS["falseAbstention"]:
        failed.append("falseAbstention")
    return failed


def recommend(results: list[CandidateResult]) -> tuple[str, str]:
    """Il più piccolo che supera le soglie; se nessuno, il migliore per
    numero di soglie superate e accuratezza."""
    passing = sorted((r for r in results if r.passed), key=lambda r: r.paramsBillion)
    if passing:
        best = passing[0]
        larger = [r.id for r in results if r.paramsBillion > best.paramsBillion]
        why = "È il più piccolo che supera tutte le soglie"
        return best.id, why + (f": i più grandi ({', '.join(larger)}) non servono." if larger else ".")
    best = min(results, key=lambda r: (len(r.failed), -r.accuracy, r.paramsBillion))
    return best.id, (
        "Nessun candidato supera tutte le soglie: è quello che ci va più vicino. Valuta un modello più grande "
        "o di un'altra famiglia, oppure se le soglie mancate dipendono dal recupero dei brani."
    )


def inference_strategy(model: StudentModel, use_cuda: bool) -> str:
    """16 bit se entra nella memoria libera della GPU, altrimenti 4 bit."""
    if not use_cuda:
        return "inference_16bit"
    free_gb = torch.cuda.mem_get_info()[0] / 1024**3
    for strategy in INFERENCE_STRATEGIES:
        if estimate_vram_gb(model, strategy) <= free_gb:
            return strategy.name
    return INFERENCE_STRATEGIES[-1].name


def _share(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def _pct(value: float | None) -> str:
    return "n/d" if value is None else f"{value:.0%}"
