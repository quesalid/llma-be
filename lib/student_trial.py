"""
    Analisi preliminare di una pipeline: la prova rapida dei modelli student
    candidati (runner lib.runners.student_trial), prima della distillazione.

    È una fase fuori dalle 9 (PipelinePhaseType.student_trial, indice
    STUDENT_TRIAL_PHASE_INDEX = -1), creata solo quando l'utente prepara la
    prova: così riusa job, backend locale/cloud, stima, pausa e ripresa delle
    fasi normali (lib.jobs), senza comparire nell'elenco delle fasi.

    - prepare_student_trial: crea (o ripristina, se non è in corso) la fase
      con i candidati e i parametri RAG e di benchmark della pipeline; poi la
      si avvia come ogni fase (lib.jobs.start_phase con indice -1).
    - choose_student: cambia lo student della pipeline con il candidato
      scelto; possibile solo finché la distillazione non è partita, perché
      dopo gli adapter sono legati al modello.
    - Candidati predefiniti: tre taglie della stessa famiglia dello student
      attuale (lo stesso nome a meno della taglia, es. Qwen2.5-*-Instruct):
      quella attuale, la più vicina più piccola e la più vicina più grande.
"""
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.feasibility import CLOUD_GPU_FLAVORS, INFERENCE_STRATEGIES, estimate_vram_gb
from lib.model_catalog import StudentModel
from lib.models import (
    STUDENT_TRIAL_PHASE_INDEX,
    Job,
    JobStatus,
    Pipeline,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
    StudentModelEntry,
    User,
)
from lib.pipelines import PipelineNotFoundError, PipelineNotOwnedError
from lib.student_models import snapshot_for

MAX_CANDIDATES = 4
_SIZE = re.compile(r"-\d+(?:\.\d+)?[Bb](?=-|$)")


class StudentTrialError(Exception):
    """Operazione non consentita sulla prova degli student (messaggio per l'utente)."""


def family_key(model_id: str) -> str:
    """Il nome del modello senza la taglia: "Qwen/Qwen2.5-3B-Instruct" ->
    "Qwen/Qwen2.5-Instruct". Le varianti (Coder, base, Instruct) restano
    famiglie diverse."""
    return _SIZE.sub("", model_id)


def fits_largest_gpu(entry: StudentModelEntry) -> bool:
    lightest = INFERENCE_STRATEGIES[-1]
    model = StudentModel(entry.id, entry.id, entry.paramsBillion)
    return estimate_vram_gb(model, lightest) <= CLOUD_GPU_FLAVORS[-1].vram_gb


def propose_candidates(entries: list[StudentModelEntry], current: str) -> list[StudentModelEntry]:
    """Lo student attuale e le taglie più vicine della stessa famiglia, una
    più piccola e una più grande (o due dallo stesso lato se dall'altro non
    ce ne sono). Ordinati per dimensione."""
    family = sorted(
        (e for e in entries if family_key(e.id) == family_key(current) and fits_largest_gpu(e)),
        key=lambda e: e.paramsBillion,
    )
    position = next((i for i, e in enumerate(family) if e.id == current), None)
    if position is None:
        return family[:3]
    smaller, larger = family[:position], family[position + 1 :]
    chosen = [family[position]]
    if smaller:
        chosen.append(smaller.pop())
    if larger:
        chosen.append(larger.pop(0))
    while len(chosen) < 3 and (smaller or larger):
        chosen.append(larger.pop(0) if larger else smaller.pop())
    return sorted(chosen, key=lambda e: e.paramsBillion)


async def _owned_pipeline(db: AsyncSession, user: User, pipeline_id: str) -> Pipeline:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)
    return pipeline


async def _phases(db: AsyncSession, pipeline_id: str) -> dict[int, PipelinePhase]:
    result = await db.execute(select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id))
    return {p.index: p for p in result.scalars().all()}


def student_changeable(phases: dict[int, PipelinePhase]) -> bool:
    """Lo student si può cambiare finché nessuna fase che addestra o usa il
    modello è partita (la prima è la distillazione)."""
    first = phases.get(0)
    return first is None or first.status == PipelinePhaseStatus.todo


async def get_student_trial(db: AsyncSession, user: User, pipeline_id: str) -> dict:
    pipeline = await _owned_pipeline(db, user, pipeline_id)
    phases = await _phases(db, pipeline_id)
    entries = list((await db.execute(select(StudentModelEntry))).scalars().all())
    trial = phases.get(STUDENT_TRIAL_PHASE_INDEX)
    job = None
    if trial is not None:
        job_result = await db.execute(
            select(Job)
            .where(Job.pipeline == pipeline_id, Job.phaseIndex == STUDENT_TRIAL_PHASE_INDEX, Job.status != JobStatus.archived)
            .order_by(Job.createdAt.desc())
        )
        job = job_result.scalars().first()
    return {
        "currentStudent": pipeline.agentModel,
        "studentChangeable": student_changeable(phases),
        "proposedCandidates": [_entry_dict(e) for e in propose_candidates(entries, pipeline.agentModel)],
        "trial": None
        if trial is None
        else {
            "status": trial.status,
            "candidates": trial.phaseConfig.get("candidates", []),
            "report": trial.report,
            "cloudCostIncurred": trial.cloudCostIncurred,
            "jobStatus": job.status if job else None,
            "progressPercent": job.progressPercent if job else None,
            "errorCode": job.errorCode if job else None,
            "errorMessage": job.errorMessage if job else None,
        },
    }


async def prepare_student_trial(
    db: AsyncSession, user: User, pipeline_id: str, candidate_ids: list[str] | None
) -> dict:
    """Crea o ripristina la fase della prova con i candidati: poi si avvia
    con lib.jobs.start_phase(..., STUDENT_TRIAL_PHASE_INDEX, location)."""
    pipeline = await _owned_pipeline(db, user, pipeline_id)
    phases = await _phases(db, pipeline_id)
    if not student_changeable(phases):
        raise StudentTrialError("La distillazione è già partita: lo student non si può più cambiare.")
    entries = {e.id: e for e in (await db.execute(select(StudentModelEntry))).scalars().all()}
    if candidate_ids:
        missing = [i for i in candidate_ids if i not in entries]
        if missing:
            raise StudentTrialError(f"Modelli non presenti nel catalogo: {', '.join(missing)}")
        chosen = sorted((entries[i] for i in dict.fromkeys(candidate_ids)), key=lambda e: e.paramsBillion)
    else:
        chosen = propose_candidates(list(entries.values()), pipeline.agentModel)
    if not chosen or len(chosen) > MAX_CANDIDATES:
        raise StudentTrialError(f"Servono da 1 a {MAX_CANDIDATES} modelli candidati.")
    too_big = [e.id for e in chosen if not fits_largest_gpu(e)]
    if too_big:
        raise StudentTrialError(f"Troppo grandi per una singola GPU: {', '.join(too_big)}")

    trial = phases.get(STUDENT_TRIAL_PHASE_INDEX)
    if trial is not None and trial.status == PipelinePhaseStatus.in_progress:
        raise StudentTrialError("La prova è in corso: attendi che finisca o mettila in pausa.")
    config = {
        "candidates": [{"id": e.id, "hf_repo": e.id, "params_billion": e.paramsBillion} for e in chosen],
        # Lo stesso recupero e lo stesso benchmark che userà la pipeline.
        "rag": dict(phases[2].phaseConfig) if 2 in phases else {},
        "benchmark_size": (phases[5].phaseConfig.get("benchmark_size", 150) if 5 in phases else 150),
    }
    if trial is None:
        trial = PipelinePhase(
            id=f"{pipeline_id}-student-trial",
            pipeline=pipeline_id,
            index=STUDENT_TRIAL_PHASE_INDEX,
            phaseType=PipelinePhaseType.student_trial,
            status=PipelinePhaseStatus.todo,
            phaseConfig=config,
        )
        db.add(trial)
    else:
        # Una nuova prova sostituisce la precedente.
        trial.status = PipelinePhaseStatus.todo
        trial.phaseConfig = config
        trial.configLocked = False
        trial.report = None
        trial.metrics = None
        trial.outputIndex = None
        trial.cloudCostIncurred = None
        trial.completedAt = None
    await db.commit()
    return await get_student_trial(db, user, pipeline_id)


async def choose_student(db: AsyncSession, user: User, pipeline_id: str, model_id: str) -> dict:
    pipeline = await _owned_pipeline(db, user, pipeline_id)
    phases = await _phases(db, pipeline_id)
    if not student_changeable(phases):
        raise StudentTrialError("La distillazione è già partita: lo student non si può più cambiare.")
    entry = await db.get(StudentModelEntry, model_id)
    if entry is None:
        raise StudentTrialError(f"Il modello {model_id} non è nel catalogo.")
    pipeline.agentModel = entry.id
    pipeline.agentModelInfo = snapshot_for(entry)
    await db.commit()
    return await get_student_trial(db, user, pipeline_id)


def _entry_dict(entry: StudentModelEntry) -> dict:
    return {"id": entry.id, "paramsBillion": entry.paramsBillion, "tier": entry.tier}
