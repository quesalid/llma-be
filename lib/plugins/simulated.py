from datetime import datetime, timezone

from lib.models import Job, JobStatus, PipelinePhase, PipelinePhaseStatus
from lib.plugins.base import ComputeEstimate, Plugin
from lib.plugins.fake_metrics import generate_deployment_artifacts, generate_fake_metrics
from lib.system_info import get_backend_info

JOB_PROGRESS_INCREMENT = 20


class SimulatedPlugin(Plugin):
    """Implementazione demo/placeholder in attesa dei motori di esecuzione
    reali (vedi nota nella classe base). execute()/progress() riproducono
    esattamente tickJobs()/estimateForPhase() del mock frontend: nessun
    lavoro viene davvero svolto, il job avanza a tempo con un incremento
    fisso di progresso."""

    plugin_version = "0.1.0"

    def __init__(
        self,
        plugin_id: str,
        display_name: str,
        description: str,
        local_minutes: int,
        cloud_minutes: int,
        cloud_cost: float,
        has_gate: bool = True,
    ):
        self.plugin_id = plugin_id
        self.display_name = display_name
        self.description = description
        self._local_minutes = local_minutes
        self._cloud_minutes = cloud_minutes
        self._cloud_cost = cloud_cost
        # Deployment non ha soglie da superare: produce solo artefatti finali.
        self._has_gate = has_gate

    def estimate(self, phase: PipelinePhase) -> ComputeEstimate:
        local_available = get_backend_info()["GPU"] == "available"
        return ComputeEstimate(
            local_minutes=self._local_minutes,
            cloud_minutes=self._cloud_minutes,
            cloud_cost=self._cloud_cost,
            local_available=local_available,
        )

    def execute(self, job: Job, phase: PipelinePhase) -> None:
        # Nessun lavoro reale da avviare: l'avanzamento simulato è interamente
        # gestito da progress(), chiamato periodicamente in background.
        pass

    def progress(self, job: Job, phase: PipelinePhase) -> None:
        if job.status == JobStatus.waiting:
            job.status = JobStatus.ready
        elif job.status == JobStatus.ready:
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
            job.progressPercent = min(100, (job.progressPercent or 0) + JOB_PROGRESS_INCREMENT)
            if job.progressPercent >= 100:
                job.status = JobStatus.completed
                phase.completedAt = datetime.now(timezone.utc)
                if self._has_gate:
                    phase.status = PipelinePhaseStatus.gate_passed
                    phase.metrics = generate_fake_metrics(phase.phaseType)
                else:
                    # Deployment non ha soglie da superare: produce artefatti finali
                    # invece di metriche.
                    phase.status = PipelinePhaseStatus.completed
                    phase.artifacts = generate_deployment_artifacts(phase.deploymentFormat)
        # 'paused', 'completed', 'errored', 'archived' -> nessuna transizione automatica.
