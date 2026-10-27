import logging
from datetime import datetime, timezone

from lib.backends import ExecutionBackend, RunState
from lib.backends.errors import RunRejected
from lib.models import Job, JobErrorCode, JobStatus, Pipeline, PipelinePhase, PipelinePhaseStatus, PipelinePhaseType
from lib.plugins import Plugin

ACTIVE_JOB_STATUSES = (JobStatus.waiting, JobStatus.ready, JobStatus.in_progress)
STOPPED_JOB_STATUSES = (JobStatus.paused, JobStatus.archived)

logger = logging.getLogger(__name__)


def advance_job(
    job: Job,
    phase: PipelinePhase,
    pipeline: Pipeline,
    plugin: Plugin,
    backend: ExecutionBackend,
    input_model: dict | None = None,
    input_index: dict | None = None,
    tools: list[dict] | None = None,
) -> None:
    """Un passo della macchina a stati di un job attivo, chiamato a ogni tick
    del worker (lib.tasks.run_job_step):

    waiting -> ready -> (submit al backend) -> in_progress -> (poll) -> completed/errored

    'ready' = in attesa di risorse: ci resta finché backend.submit() ritorna
    None (es. GPU locale occupata) ed è anche lo stato da cui si riparte dopo
    una pausa (lib.jobs.resume_job). Qualunque eccezione del backend manda il
    job in 'errored' invece di far fallire il task: un task fallito non si
    ripianificherebbe e il job resterebbe attivo per sempre senza avanzare.
    RunRejected porta con sé il proprio codice; ogni altra eccezione è un
    errore non previsto (internal_error) e finisce anche nel log del worker.
    """
    try:
        if job.status == JobStatus.waiting:
            job.status = JobStatus.ready
        elif job.status == JobStatus.ready:
            handle = backend.submit(job, plugin.build_spec(job, phase, pipeline, input_model, input_index, tools))
            if handle is None:
                return
            job.externalRunId = handle
            job.status = JobStatus.in_progress
            # Non azzeriamo progressPercent qui: se il job era stato
            # interrotto durante l'esecuzione e poi ripreso, deve ripartire
            # da dove si era fermato, non da zero.
            if job.progressPercent is None:
                job.progressPercent = 0
            # startedAt si valorizza solo la prima volta: se il job riprende
            # da una pausa, il tempo trascorso deve continuare a contare da
            # quando è davvero iniziato, non ripartire da zero.
            if job.startedAt is None:
                job.startedAt = datetime.now(timezone.utc)
        elif job.status == JobStatus.in_progress:
            status = backend.poll(job)
            job.progressPercent = status.progress_percent
            if status.state == RunState.completed:
                outputs = backend.collect_outputs(job, plugin.build_spec(job, phase, pipeline, input_model, input_index, tools))
                plugin.finalize(job, phase, outputs)
                keep_tool_benchmark(phase, pipeline)
                keep_guardrail_policy(phase, pipeline)
                job.status = JobStatus.completed
            elif status.state == RunState.failed:
                _mark_errored(
                    job,
                    phase,
                    status.error_code or JobErrorCode.run_failed,
                    status.error or "Run fallito senza messaggio di errore",
                )
    except RunRejected as exc:
        _mark_errored(job, phase, exc.code, exc.message)
    except Exception as exc:
        logger.exception("Errore non previsto avanzando il job %s", job.id)
        _mark_errored(job, phase, JobErrorCode.internal_error, f"{type(exc).__name__}: {exc}")
    if job.status == JobStatus.errored and job.externalRunId is not None:
        # Un job che finisce in errore mentre il suo run potrebbe essere ancora
        # vivo (es. errore nel leggerne lo stato): si ferma il run, altrimenti
        # continuerebbe a girare, e in cloud a costare, senza che nessuno ne
        # raccolga i risultati.
        try:
            backend.cancel(job)
        except Exception:
            logger.warning("Impossibile fermare il run del job %s finito in errore", job.id, exc_info=True)


def stop_job_run(job: Job, backend: ExecutionBackend) -> None:
    """Interrompe il run di un job messo in pausa o archiviato: cambiare lo
    stato in DB (lib.jobs.pause_job/rerun_phase) non basta, un run reale
    continuerebbe a girare (e, in cloud, a costare)."""
    if job.status in STOPPED_JOB_STATUSES and job.externalRunId is not None:
        backend.cancel(job)


def may_have_live_run(job: Job) -> bool:
    """Il job potrebbe avere un run ancora in esecuzione sul backend: attivo
    (anche 'waiting'/'ready', il cui submit può essere in corso proprio ora) o
    fermato da poco senza che il worker abbia ancora eseguito il cancel."""
    return job.status in ACTIVE_JOB_STATUSES or (
        job.status in STOPPED_JOB_STATUSES and job.externalRunId is not None
    )


def _mark_errored(job: Job, phase: PipelinePhase, code: JobErrorCode, message: str) -> None:
    job.status = JobStatus.errored
    job.errorCode = code
    job.errorMessage = message
    phase.status = PipelinePhaseStatus.errored


def keep_tool_benchmark(phase: PipelinePhase, pipeline: Pipeline) -> None:
    """Un benchmark degli strumenti appena generato dalla Valutazione passa
    dal report della fase alla pipeline (Pipeline.toolBenchmark): le
    valutazioni successive lo riusano invece di rigenerarlo."""
    tools = (phase.report or {}).get("tools") or {}
    if not tools.get("newBenchmark"):
        return
    pipeline.toolBenchmark = tools["newBenchmark"]
    phase.report = {**phase.report, "tools": {k: v for k, v in tools.items() if k != "newBenchmark"}}


def keep_guardrail_policy(phase: PipelinePhase, pipeline: Pipeline) -> None:
    """La politica dei guardrail decisa dalla fase Guardrail passa alla
    pipeline (Pipeline.guardrailPolicy), da cui il Deployment la scrive nel
    pacchetto."""
    policy = (phase.report or {}).get("policy")
    if phase.phaseType == PipelinePhaseType.guardrails and policy:
        pipeline.guardrailPolicy = policy
