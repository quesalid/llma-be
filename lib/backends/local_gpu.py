import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import psutil

from lib.backends.base import ExecutionBackend, RunOutputs, RunSpec, RunState, RunStatus
from lib.backends.errors import RunRejected
from lib.capabilities import detect_local_capabilities
from lib.feasibility import check_local_feasibility, fits_in_free_vram
from lib.models import Job, JobErrorCode
from lib.runners.files import (
    LOG_FILE,
    OUTPUTS_FILE,
    SPEC_FILE,
    STATUS_FILE,
    read_json,
    spec_to_dict,
    write_json_atomic,
)
from lib.runners.registry import runner_module_for

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GPU_LOCK_FILE = "gpu.lock"
LOG_TAIL_LINES = 20
PURGE_ATTEMPTS = 5


class LocalGpuBackend(ExecutionBackend):
    """Esegue le fasi sulla GPU della macchina del worker, ciascuna in un
    processo runner separato (`python -m lib.runners <run_dir>`, vedi
    lib.runners): il tick Celery lo avvia, ne legge lo stato da file e lo
    termina, ma non esegue mai il lavoro dentro di sé.

    Il processo è staccato dal worker: sopravvive a un suo riavvio e il nuovo
    worker lo ritrova tramite l'handle "<pid>:<create_time>" salvato in
    Job.externalRunId (create_time evita di scambiarlo per un altro processo
    che ha riusato lo stesso pid).

    Un solo run alla volta sulla GPU, garantito da un file di lock nella
    cartella dei run. Il controllo non è atomico: presuppone un unico worker
    sulla coda "local" (come oggi con --pool=solo).
    """

    poll_interval_seconds = 5

    def submit(self, job: Job, spec: RunSpec) -> str | None:
        # Stessa verifica fatta da FastAPI prima dell'avvio (lib.preflight), ma
        # sulle capacità rilevate adesso: nel frattempo la macchina può essere
        # cambiata, e un job creato prima di questi controlli arriva qui senza
        # esserci mai passato.
        capabilities = detect_local_capabilities()
        feasibility = check_local_feasibility(spec.model, spec.phase_type, capabilities)
        if not feasibility.ok:
            raise RunRejected(feasibility.code, feasibility.message)
        if runner_module_for(spec.phase_type) is None:
            raise RunRejected(
                JobErrorCode.no_local_runner, f"Nessun runner locale per la fase {spec.phase_type.value}"
            )

        holder = _read_lock()
        if holder is not None:
            if holder["job_id"] != job.id:
                return None  # GPU occupata da un altro job: resta 'ready' e riprova
            # Stesso job con il processo ancora vivo (es. due catene di tick
            # per lo stesso job): non si lancia un secondo processo.
            return holder["handle"]

        if not fits_in_free_vram(feasibility, capabilities):
            # La GPU regge il run ma ora è occupata da un processo esterno a
            # llma: impedimento temporaneo, resta 'ready' e riprova.
            return None

        spec = replace(spec, strategy=feasibility.strategy)
        run_dir = _run_dir(job.id)
        run_dir.mkdir(parents=True, exist_ok=True)
        # Via lo stato del tentativo precedente (ripresa dopo una pausa):
        # altrimenti il primo poll leggerebbe ancora 'failed' o 'completed'.
        (run_dir / STATUS_FILE).unlink(missing_ok=True)
        (run_dir / OUTPUTS_FILE).unlink(missing_ok=True)
        write_json_atomic(run_dir / SPEC_FILE, spec_to_dict(spec))

        with open(run_dir / LOG_FILE, "ab") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "lib.runners", str(run_dir)],
                cwd=PROJECT_ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                **_detached_process_kwargs(),
            )

        handle = _make_handle(process.pid)
        write_json_atomic(_runs_dir() / GPU_LOCK_FILE, {"job_id": job.id, "handle": handle})
        return handle

    def poll(self, job: Job) -> RunStatus:
        run_dir = _run_dir(job.id)
        status = read_json(run_dir / STATUS_FILE)

        if _process_for(job.externalRunId) is None:
            # Il processo può aver scritto lo stato finale subito dopo la
            # lettura qui sopra: si rilegge prima di dichiararlo morto.
            status = read_json(run_dir / STATUS_FILE)
            _release_lock(job.id)
            if status is None or status.get("state") == "running":
                return RunStatus(
                    state=RunState.failed,
                    progress_percent=job.progressPercent or 0,
                    error="Il processo runner è terminato senza uno stato finale. "
                    f"Ultime righe di {LOG_FILE}:\n{_log_tail(run_dir)}",
                    error_code=JobErrorCode.runner_crashed,
                )

        if status is None:
            return RunStatus(state=RunState.running, progress_percent=job.progressPercent or 0)
        if status["state"] == "completed":
            _release_lock(job.id)
            return RunStatus(state=RunState.completed, progress_percent=100)
        if status["state"] == "failed":
            _release_lock(job.id)
            return RunStatus(
                state=RunState.failed,
                progress_percent=job.progressPercent or 0,
                error=status.get("error"),
                error_code=_error_code_from_status(status),
            )
        return RunStatus(state=RunState.running, progress_percent=status.get("progress", job.progressPercent or 0))

    def cancel(self, job: Job) -> None:
        handle = job.externalRunId
        holder = _read_lock()
        if holder is not None and holder["job_id"] == job.id:
            # Il lock ha l'handle del submit più recente, anche se non è
            # ancora (o non sarà mai) salvato in Job.externalRunId: es. job
            # cancellato insieme alla pipeline mentre il suo submit era in corso.
            handle = holder["handle"]
        process = _process_for(handle)
        if process is not None:
            # Anche i figli (es. worker del dataloader), che altrimenti
            # resterebbero a occupare la GPU.
            processes = [process, *process.children(recursive=True)]
            for p in processes:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(processes, timeout=10)
        _release_lock(job.id)

    def collect_outputs(self, job: Job, spec: RunSpec) -> RunOutputs:
        outputs = read_json(_run_dir(job.id) / OUTPUTS_FILE) or {}
        return RunOutputs(
            metrics=outputs.get("metrics", []),
            artifacts=outputs.get("artifacts", []),
            model=outputs.get("model"),
            index=outputs.get("index"),
            cost=outputs.get("cost"),
            report=outputs.get("report"),
        )


def _runs_dir() -> Path:
    return Path(os.environ.get("LLMA_RUNS_DIR", PROJECT_ROOT / "data" / "runs"))


def _run_dir(job_id: str) -> Path:
    return _runs_dir() / job_id


def run_dir_for(job_id: str) -> Path:
    """La cartella locale dei file di un run (anche dei run cloud, che vi
    scaricano risultati e log)."""
    return _run_dir(job_id)


def _detached_process_kwargs() -> dict:
    if sys.platform == "win32":
        # Nuovo process group: il Ctrl+C dato al worker non arriva al runner.
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def _make_handle(pid: int) -> str:
    return f"{pid}:{psutil.Process(pid).create_time()}"


def _process_for(handle: str | None) -> psutil.Process | None:
    """Il processo del run se è ancora vivo, altrimenti None."""
    if handle is None:
        return None
    try:
        pid, create_time = handle.split(":", 1)
        process = psutil.Process(int(pid))
        if abs(process.create_time() - float(create_time)) > 0.01:
            return None  # pid riusato da un altro processo
        if process.status() == psutil.STATUS_ZOMBIE:
            return None
        return process
    except (psutil.NoSuchProcess, ValueError):
        # ValueError: handle non di questo backend (es. "sim-..." di un job
        # eseguito in simulazione).
        return None


def purge_run(job_id: str, external_run_id: str | None) -> None:
    """Cancella la cartella del run (adapter, checkpoint, log), fermando
    prima il processo se è ancora vivo. Per i job cancellati insieme alla
    loro pipeline: gli adapter dei modelli veri pesano centinaia di MB."""
    LocalGpuBackend().cancel(Job(id=job_id, externalRunId=external_run_id))
    run_dir = _run_dir(job_id)
    # Su Windows i file di un processo appena terminato possono restare
    # bloccati per qualche istante.
    for attempt in range(PURGE_ATTEMPTS):
        try:
            shutil.rmtree(run_dir)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == PURGE_ATTEMPTS - 1:
                raise
            time.sleep(1)


def _read_lock() -> dict | None:
    """Chi occupa la GPU, se il suo processo è ancora vivo. Un lock rimasto
    da un processo morto (crash, riavvio della macchina) non conta."""
    holder = read_json(_runs_dir() / GPU_LOCK_FILE)
    if holder is None or _process_for(holder.get("handle")) is None:
        return None
    return holder


def _release_lock(job_id: str) -> None:
    lock_path = _runs_dir() / GPU_LOCK_FILE
    holder = read_json(lock_path)
    if holder is not None and holder.get("job_id") == job_id:
        lock_path.unlink(missing_ok=True)


def _error_code_from_status(status: dict) -> JobErrorCode:
    try:
        return JobErrorCode(status.get("code"))
    except ValueError:
        return JobErrorCode.run_failed


def _log_tail(run_dir: Path) -> str:
    try:
        lines = (run_dir / LOG_FILE).read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return "(log assente)"
    return "\n".join(lines[-LOG_TAIL_LINES:])
