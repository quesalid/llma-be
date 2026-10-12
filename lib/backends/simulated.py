from lib.backends.base import ExecutionBackend, RunOutputs, RunSpec, RunState, RunStatus
from lib.backends.fake_metrics import generate_deployment_artifacts, generate_fake_metrics, generate_fake_trial_report
from lib.models import Job, PipelinePhaseType

JOB_PROGRESS_INCREMENT = 20


class SimulatedBackend(ExecutionBackend):
    """Backend demo/test: nessun lavoro viene davvero svolto, il run avanza a
    tempo di un incremento fisso a ogni poll e produce metriche/artefatti
    casuali — riproduce tickJobs() del mock frontend. Non ha stato proprio:
    l'avanzamento vive in job.progressPercent, quindi sopravvive a pause e
    riavvii del worker come farebbe un run reale."""

    poll_interval_seconds = 2.5

    def submit(self, job: Job, spec: RunSpec) -> str | None:
        return f"sim-{job.id}"

    def poll(self, job: Job) -> RunStatus:
        progress = min(100, (job.progressPercent or 0) + JOB_PROGRESS_INCREMENT)
        state = RunState.completed if progress >= 100 else RunState.running
        return RunStatus(state=state, progress_percent=progress)

    def cancel(self, job: Job) -> None:
        pass

    def collect_outputs(self, job: Job, spec: RunSpec) -> RunOutputs:
        if spec.phase_type == PipelinePhaseType.deployment:
            return RunOutputs(artifacts=generate_deployment_artifacts(spec.deployment_format))
        if spec.phase_type == PipelinePhaseType.student_trial:
            return RunOutputs(report=generate_fake_trial_report(spec.config.get("candidates", [])))
        return RunOutputs(metrics=generate_fake_metrics(spec.phase_type))
