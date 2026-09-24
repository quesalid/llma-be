import asyncio
import os

from celery import Celery
from dotenv import load_dotenv
from sqlalchemy import select

from lib.db import async_session
from lib.models import ComputeLocation, Job, JobStatus, MergeStatus, ModelClass, PipelinePhase
from lib.plugins import get_plugin
from lib.population import advance_one_class_tick

load_dotenv()

CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", CELERY_BROKER_URL)

# Unico punto che traduce "dove gira il calcolo" in una coda Celery (Asse 2,
# §11.1/DEC-20 della Specifica Tecnico-Funzionale): un worker dedicato può
# essere puntato sulla coda "local" (GPU della macchina) o "cloud" (API di un
# provider esterno) senza che l'orchestratore o i plugin sappiano quale dei
# due sta effettivamente eseguendo il job.
celery_app = Celery("llma", broker=CELERY_BROKER_URL, backend=CELERY_RESULT_BACKEND)
celery_app.conf.update(
    task_default_queue="default",
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

JOB_TICK_INTERVAL_SECONDS = 2.5
POPULATION_TICK_INTERVAL_SECONDS = 2.5


def _queue_for_location(location: ComputeLocation | None) -> str:
    if location is None:
        return "default"
    return location.value


@celery_app.task(name="lib.tasks.run_job_step")
def run_job_step(job_id: str) -> None:
    asyncio.run(_run_job_step_async(job_id))


async def _run_job_step_async(job_id: str) -> None:
    async with async_session() as db:
        job = await db.get(Job, job_id)
        if job is None or job.status not in (JobStatus.waiting, JobStatus.ready, JobStatus.in_progress):
            return  # rimosso, terminale, in pausa o archiviato: niente da fare, niente reschedule

        phase_result = await db.execute(
            select(PipelinePhase).where(PipelinePhase.pipeline == job.pipeline, PipelinePhase.index == job.phaseIndex)
        )
        phase = phase_result.scalar_one_or_none()
        if phase is None:
            return

        plugin = get_plugin(job.pluginType)
        plugin.progress(job, phase)

        still_active = job.status in (JobStatus.waiting, JobStatus.ready, JobStatus.in_progress)
        location = job.location
        await db.commit()

    if still_active:
        run_job_step.apply_async(args=[job_id], countdown=JOB_TICK_INTERVAL_SECONDS, queue=_queue_for_location(location))


def enqueue_job(job_id: str, location: ComputeLocation | None) -> None:
    """Punto unico da cui l'orchestratore (lib.jobs) mette in coda il primo
    passo di un job — sostituisce lo sweep periodico globale: da qui in poi
    è il task stesso a ripianificarsi finché il job non è in uno stato
    terminale o in pausa."""
    run_job_step.apply_async(args=[job_id], countdown=0, queue=_queue_for_location(location))


@celery_app.task(name="lib.tasks.run_population_class_step")
def run_population_class_step(model_class_id: str) -> None:
    asyncio.run(_run_population_class_step_async(model_class_id))


async def _run_population_class_step_async(model_class_id: str) -> None:
    async with async_session() as db:
        still_pending = await advance_one_class_tick(db, model_class_id)

    if still_pending:
        run_population_class_step.apply_async(
            args=[model_class_id], countdown=POPULATION_TICK_INTERVAL_SECONDS, queue="default"
        )


def enqueue_population_tick(model_class_id: str) -> None:
    """Punto unico da cui lib.population mette in coda l'avanzamento di una
    classe di modelli appena avviata — stesso principio di enqueue_job."""
    run_population_class_step.apply_async(args=[model_class_id], countdown=0, queue="default")


async def reconcile_pending_work() -> None:
    """Ripianifica il lavoro rimasto "in volo" all'avvio del backend: se il
    broker/worker Celery sono stati fermi (riavvio, crash), i job e le classi
    ancora attivi in DB non hanno più un task schedulato che li faccia
    avanzare. Rimette in coda ciascuno da zero — rischedulare un job/classe
    già in esecuzione è innocuo (avanza al più di un passo in anticipo), non
    farlo lascerebbe il lavoro bloccato per sempre."""
    async with async_session() as db:
        jobs_result = await db.execute(
            select(Job).where(Job.status.in_([JobStatus.waiting, JobStatus.ready, JobStatus.in_progress]))
        )
        jobs = list(jobs_result.scalars().all())

        classes_result = await db.execute(select(ModelClass).where(ModelClass.mergeStatus == MergeStatus.pending))
        classes = list(classes_result.scalars().all())

    for job in jobs:
        enqueue_job(job.id, job.location)
    for model_class in classes:
        enqueue_population_tick(model_class.id)
