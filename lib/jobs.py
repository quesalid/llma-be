import asyncio
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.backends import EXECUTION_MODE
from lib.feasibility import Feasibility
from lib.model_catalog import student_model_for
from lib.models import (
    ComputeLocation,
    JobErrorCode,
    DeploymentFormat,
    Job,
    JobStatus,
    Pipeline,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
    User,
)
from lib.pipelines import (
    SIMPLE_START_PHASE_TYPES,
    PhaseNotFoundError,
    PipelineNotFoundError,
    PipelineNotOwnedError,
)
from lib.population import reset_model_class
from lib.preflight import PhaseNotRunnableError, ensure_runnable
from lib.plugins import PHASE_TO_PLUGIN
from lib.tasks import enqueue_job


class PhaseInvalidTransitionError(Exception):
    pass


class JobNotFoundError(Exception):
    pass


class JobInvalidTransitionError(Exception):
    pass


def _serialize_job(job: Job) -> dict:
    return {
        "id": job.id,
        "name": job.name,
        "status": job.status,
        "pluginType": job.pluginType,
        "progressPercent": job.progressPercent,
        "pipelineId": job.pipeline,
        "phaseIndex": job.phaseIndex,
        "location": job.location,
        "startedAt": job.startedAt,
        "errorCode": job.errorCode,
        "errorMessage": job.errorMessage,
    }


async def _get_current_job_row(db: AsyncSession, pipeline_id: str, phase_index: int) -> Job | None:
    result = await db.execute(
        select(Job)
        .where(Job.pipeline == pipeline_id, Job.phaseIndex == phase_index, Job.status != JobStatus.archived)
        .order_by(Job.createdAt.desc())
    )
    return result.scalars().first()


async def get_current_job(db: AsyncSession, pipeline_id: str, phase_index: int) -> dict | None:
    job = await _get_current_job_row(db, pipeline_id, phase_index)
    return _serialize_job(job) if job is not None else None


async def _archive_current_job(db: AsyncSession, pipeline_id: str, phase_index: int) -> None:
    current = await _get_current_job_row(db, pipeline_id, phase_index)
    if current is not None:
        current.status = JobStatus.archived


async def _create_job(
    db: AsyncSession,
    pipeline_id: str,
    phase_index: int,
    phase_type: PipelinePhaseType,
    location: ComputeLocation | None,
) -> Job:
    await _archive_current_job(db, pipeline_id, phase_index)

    job = Job(
        id=str(uuid4()),
        name=f"{phase_type.value} run",
        status=JobStatus.waiting,
        pluginType=PHASE_TO_PLUGIN[phase_type],
        pipeline=pipeline_id,
        phaseIndex=phase_index,
        location=location,
    )
    db.add(job)
    return job


async def start_phase(
    db: AsyncSession,
    user: User,
    pipeline_id: str,
    phase_index: int,
    location: ComputeLocation | None,
) -> None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    phase_result = await db.execute(
        select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id, PipelinePhase.index == phase_index)
    )
    phase = phase_result.scalar_one_or_none()
    if phase is None:
        raise PhaseNotFoundError((pipeline_id, phase_index))
    if phase.status != PipelinePhaseStatus.todo:
        raise PhaseInvalidTransitionError((pipeline_id, phase_index))
    # Prima di toccare qualunque stato: se la fase non può girare dove
    # l'utente ha scelto, niente job e la fase resta 'todo' (PhaseNotRunnableError).
    await asyncio.to_thread(ensure_runnable, student_model_for(pipeline), phase.phaseType, location)

    phase.status = PipelinePhaseStatus.in_progress
    phase.configLocked = True  # da qui in poi le Impostazioni restano bloccate per sempre
    phase.estimatedMinutes = 30

    # Qui si crea solo il job 'waiting': l'avvio vero sul backend di
    # esecuzione (submit) avviene nel worker, sulla coda della location,
    # perché può essere lento e deve girare sulla macchina con la GPU.
    job = await _create_job(db, pipeline_id, phase_index, phase.phaseType, location)

    await db.commit()
    enqueue_job(job.id, location)


async def export_deployment(
    db: AsyncSession,
    user: User,
    pipeline_id: str,
    deployment_format: DeploymentFormat,
) -> None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    phase_result = await db.execute(
        select(PipelinePhase).where(
            PipelinePhase.pipeline == pipeline_id, PipelinePhase.phaseType == PipelinePhaseType.deployment
        )
    )
    phase = phase_result.scalar_one_or_none()
    if phase is None:
        raise PhaseNotFoundError((pipeline_id, "deployment"))
    if deployment_format == DeploymentFormat.cloud_endpoint and EXECUTION_MODE != "simulated":
        raise PhaseNotRunnableError(
            Feasibility.rejected(
                JobErrorCode.backend_not_available,
                "L'endpoint cloud non è ancora disponibile: scegli Container Docker o Solo pesi.",
            )
        )
    await asyncio.to_thread(ensure_runnable, student_model_for(pipeline), phase.phaseType, None)

    # A differenza di start_phase, il Deployment è già 'in_progress' (avviato da
    # advance_phase o da population.start/skip): qui si sceglie solo il formato
    # di export e si avvia il job vero e proprio, senza richiedere status 'todo'.
    phase.deploymentFormat = deployment_format

    job = await _create_job(db, pipeline_id, phase.index, phase.phaseType, None)

    await db.commit()
    enqueue_job(job.id, None)


async def _load_pipeline_and_current_job(
    db: AsyncSession, user: User, pipeline_id: str, phase_index: int
) -> Job:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    job = await _get_current_job_row(db, pipeline_id, phase_index)
    if job is None:
        raise JobNotFoundError((pipeline_id, phase_index))
    return job


async def pause_job(db: AsyncSession, user: User, pipeline_id: str, phase_index: int) -> dict:
    job = await _load_pipeline_and_current_job(db, user, pipeline_id, phase_index)
    if job.status not in (JobStatus.waiting, JobStatus.in_progress):
        raise JobInvalidTransitionError(job.id)

    job.status = JobStatus.paused

    phase_result = await db.execute(
        select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id, PipelinePhase.index == phase_index)
    )
    phase = phase_result.scalar_one_or_none()
    if phase is not None:
        phase.status = PipelinePhaseStatus.paused

    await db.commit()
    await db.refresh(job)
    return _serialize_job(job)


async def resume_job(db: AsyncSession, user: User, pipeline_id: str, phase_index: int) -> dict:
    job = await _load_pipeline_and_current_job(db, user, pipeline_id, phase_index)
    if job.status != JobStatus.paused:
        raise JobInvalidTransitionError(job.id)

    job.status = JobStatus.ready

    phase_result = await db.execute(
        select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id, PipelinePhase.index == phase_index)
    )
    phase = phase_result.scalar_one_or_none()
    if phase is not None:
        phase.status = PipelinePhaseStatus.in_progress

    await db.commit()
    await db.refresh(job)
    # Il task Celery del job si era fermato per sempre quando è entrato in
    # 'paused' (run_job_step non ripianifica un job non attivo): va rimesso in
    # coda esplicitamente, non basta cambiare lo stato in DB.
    enqueue_job(job.id, job.location)
    return _serialize_job(job)


async def rerun_phase(db: AsyncSession, user: User, pipeline_id: str, phase_index: int) -> None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    phases_result = await db.execute(select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id))
    phases_by_index = {p.index: p for p in phases_result.scalars().all()}
    phase = phases_by_index.get(phase_index)
    if phase is None:
        raise PhaseNotFoundError((pipeline_id, phase_index))

    is_simple_phase = phase.phaseType in SIMPLE_START_PHASE_TYPES

    await _archive_current_job(db, pipeline_id, phase_index)

    # Le fasi "semplici" tornano 'todo' e aspettano un nuovo click su "Avvia
    # fase", sbloccando anche la configurazione: magari i parametri usati nel
    # run precedente hanno prodotto una metrica insoddisfacente e l'utente
    # vuole correggerli prima di ripartire. Popolazione/Deployment restano
    # 'in_progress' perché hanno una loro schermata di setup che riparte
    # subito (configLocked resta quindi quello che era).
    phase.status = PipelinePhaseStatus.todo if is_simple_phase else PipelinePhaseStatus.in_progress
    if is_simple_phase:
        phase.configLocked = False
        phase.estimatedMinutes = None
    else:
        phase.estimatedMinutes = 30
    phase.metrics = None
    phase.deploymentFormat = None
    phase.populationCostSummary = None
    phase.artifacts = None
    phase.outputModel = None
    phase.outputIndex = None
    phase.completedAt = None

    if any(
        p.phaseType == PipelinePhaseType.population for index, p in phases_by_index.items() if index >= phase_index
    ):
        # Riparte dalla schermata di setup, non dalla classe (già conclusa) del
        # tentativo precedente — altrimenti il polling la ritroverebbe ancora
        # con mergeStatus 'completed' e continuerebbe a ricaricare il dettaglio
        # in loop (vedi rerun_phase nel mock frontend: MODEL_CLASSES.delete(id)).
        # Vale anche quando si rilancia una fase precedente: la Popolazione
        # viene invalidata e, al successivo advance_phase, deve ripartire dal
        # setup invece di mostrare la classe del giro precedente.
        await reset_model_class(db, pipeline)

    # Tutto ciò che veniva dopo questa fase non è più valido: si ricomincia da qui.
    for index, later_phase in phases_by_index.items():
        if index <= phase_index:
            continue
        await _archive_current_job(db, pipeline_id, index)
        later_phase.status = PipelinePhaseStatus.invalidated
        later_phase.metrics = None
        later_phase.estimatedMinutes = None
        later_phase.cloudCostIncurred = None
        later_phase.artifacts = None
        later_phase.outputModel = None
        later_phase.outputIndex = None
        later_phase.completedAt = None
        # Se non si azzera anche questo, un ciclo Popolazione -> Deployment
        # successivo ritrova il formato scelto nel giro precedente: la
        # schermata di scelta del formato viene saltata (deploymentFormat
        # sembra già impostato) ma nessun job esiste per il nuovo tentativo
        # (tutti archiviati), quindi il polling su .../job resta bloccato su
        # null per sempre senza alcun modo di far ripartire il Deployment.
        later_phase.deploymentFormat = None

    pipeline.currentPhaseIndex = phase_index

    await db.commit()
