import asyncio
import os
import threading

from celery import Celery
from celery.signals import worker_ready, worker_shutdown
from dotenv import load_dotenv
from sqlalchemy import select

from lib.backends import get_backend
from lib.capabilities import start_heartbeat, unpublish_capabilities
from lib.db import async_session
from lib.execution import ACTIVE_JOB_STATUSES, advance_job, stop_job_run
from lib.model_lineage import input_index_for, input_model_for
from lib.models import ComputeLocation, Job, JobStatus, MergeStatus, ModelClass, Pipeline, PipelinePhase
from lib.plugins import get_plugin
from lib.population import advance_one_class_tick
from lib.tools.registry import pipeline_tool_specs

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

POPULATION_TICK_INTERVAL_SECONDS = 2.5

_capabilities_heartbeat_stop = threading.Event()
_capabilities_heartbeat: threading.Thread | None = None


@worker_ready.connect
def _start_capabilities_heartbeat(sender, **kwargs) -> None:
    global _capabilities_heartbeat
    # Solo il worker che esegue i job locali pubblica le capacità della
    # propria macchina (vedi lib.capabilities): un worker dedicato al cloud
    # su un'altra macchina non deve farle sembrare disponibili.
    if "local" in sender.app.amqp.queues.consume_from:
        _capabilities_heartbeat = start_heartbeat(_capabilities_heartbeat_stop)


@worker_shutdown.connect
def _stop_capabilities_heartbeat(**kwargs) -> None:
    # Solo chi le ha pubblicate le ritira: lo spegnimento di un worker cloud
    # non deve cancellare le capacità del worker locale.
    if _capabilities_heartbeat is not None:
        _capabilities_heartbeat_stop.set()
        _capabilities_heartbeat.join(timeout=5)
        # Senza aspettare la scadenza della chiave: FastAPI deve accorgersi
        # subito che non c'è più un worker locale.
        try:
            unpublish_capabilities()
        except Exception:
            pass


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
        if job is None:
            return
        backend = get_backend(job.location)
        if job.status not in ACTIVE_JOB_STATUSES:
            # In pausa o archiviato: si ferma il run sul backend (gira sulla
            # coda della sua location, quindi sulla macchina giusta) e la
            # catena di tick finisce qui. Terminale: niente da fare.
            stop_job_run(job, backend)
            return

        phases_result = await db.execute(select(PipelinePhase).where(PipelinePhase.pipeline == job.pipeline))
        phases = list(phases_result.scalars().all())
        phase = next((p for p in phases if p.index == job.phaseIndex), None)
        pipeline = await db.get(Pipeline, job.pipeline)
        if phase is None or pipeline is None:
            return

        advance_job(
            job,
            phase,
            pipeline,
            get_plugin(job.pluginType),
            backend,
            input_model_for(phases, job.phaseIndex),
            input_index_for(phases, job.phaseIndex),
            await pipeline_tool_specs(db, job.pipeline),
        )

        still_active = job.status in ACTIVE_JOB_STATUSES
        location = job.location
        await db.commit()

    if still_active:
        run_job_step.apply_async(
            args=[job_id], countdown=backend.poll_interval_seconds, queue=_queue_for_location(location)
        )


def enqueue_job(job_id: str, location: ComputeLocation | None) -> None:
    """Punto unico da cui l'orchestratore (lib.jobs) mette in coda il primo
    passo di un job — sostituisce lo sweep periodico globale: da qui in poi
    è il task stesso a ripianificarsi finché il job non è in uno stato
    terminale o in pausa."""
    run_job_step.apply_async(args=[job_id], countdown=0, queue=_queue_for_location(location))


@celery_app.task(name="lib.tasks.cancel_run")
def cancel_run(job_id: str, external_run_id: str | None, location: str | None) -> None:
    # Il job non esiste più nel DB (cancellato con la sua pipeline): il
    # backend riceve una riga ricostruita con i soli dati che gli servono.
    compute_location = ComputeLocation(location) if location else None
    job = Job(id=job_id, externalRunId=external_run_id, location=compute_location, status=JobStatus.archived)
    get_backend(compute_location).cancel(job)


def enqueue_cancel_run(job: Job) -> None:
    """Ferma il run di un job che sta per essere cancellato dal DB. Senza
    questo, il tick successivo non troverebbe più il job e il run (es. un
    processo sulla GPU locale) continuerebbe fino alla fine. Va sulla coda
    della location del job, quindi sul worker della macchina che lo esegue;
    se quel worker è fermo, il messaggio aspetta in Redis che riparta."""
    location = job.location.value if job.location else None
    cancel_run.apply_async(
        args=[job.id, job.externalRunId, location], queue=_queue_for_location(job.location)
    )


@celery_app.task(name="lib.tasks.purge_run")
def purge_run(job_id: str, external_run_id: str | None) -> None:
    from lib.backends.cloud import purge_cloud_run
    from lib.backends.local_gpu import purge_run as purge_local_run

    purge_local_run(job_id, external_run_id)
    # Anche i file nel bucket, se il job era girato in cloud (senza
    # configurazione cloud non fa nulla).
    purge_cloud_run(job_id, external_run_id)


def enqueue_purge_run(job: Job) -> None:
    """Cancella i file di un job (adapter, checkpoint, log) che sta per
    essere eliminato con la sua pipeline. Sempre sulla coda "local": le
    cartelle dei run stanno sulla macchina del worker locale, anche quando
    il job è stato eseguito in simulazione e non ne ha una (nessun effetto)."""
    purge_run.apply_async(args=[job.id, job.externalRunId], queue=ComputeLocation.local.value)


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
            select(Job).where(Job.status.in_(ACTIVE_JOB_STATUSES))
        )
        jobs = list(jobs_result.scalars().all())

        classes_result = await db.execute(select(ModelClass).where(ModelClass.mergeStatus == MergeStatus.pending))
        classes = list(classes_result.scalars().all())

    for job in jobs:
        enqueue_job(job.id, job.location)
    for model_class in classes:
        enqueue_population_tick(model_class.id)
