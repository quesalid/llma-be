from lib.backends.base import ExecutionBackend, RunOutputs, RunSpec, RunState, RunStatus
from lib.backends.errors import RunRejected
from lib.execution import advance_job
from lib.models import Job, JobErrorCode, JobStatus, Pipeline, PipelinePhase, PipelinePhaseStatus, PipelinePhaseType


class BrokenPollBackend(ExecutionBackend):
    def __init__(self):
        self.cancelled: list[str] = []

    def submit(self, job: Job, spec: RunSpec) -> str | None:
        return "run-1"

    def poll(self, job: Job) -> RunStatus:
        raise RunRejected(JobErrorCode.cloud_unavailable, "irraggiungibile da troppo tempo")

    def cancel(self, job: Job) -> None:
        self.cancelled.append(job.externalRunId)

    def collect_outputs(self, job: Job, spec: RunSpec) -> RunOutputs:
        return RunOutputs()


class NoSpecPlugin:
    def build_spec(self, *args):
        return None


def test_a_job_that_errors_while_running_has_its_run_stopped():
    backend = BrokenPollBackend()
    job = Job(id="j", status=JobStatus.in_progress, externalRunId="run-1", progressPercent=30)
    phase = PipelinePhase(index=0, phaseType=PipelinePhaseType.distillation, status=PipelinePhaseStatus.in_progress)

    advance_job(job, phase, Pipeline(id="p"), NoSpecPlugin(), backend)

    assert job.status == JobStatus.errored
    # Altrimenti il run continuerebbe (e in cloud costerebbe) senza nessuno che ne raccolga i risultati.
    assert backend.cancelled == ["run-1"]


def test_a_job_rejected_at_submit_has_nothing_to_stop():
    class RejectingBackend(BrokenPollBackend):
        def submit(self, job, spec):
            raise RunRejected(JobErrorCode.no_gpu, "nessuna GPU")

    backend = RejectingBackend()
    job = Job(id="j", status=JobStatus.ready)
    phase = PipelinePhase(index=0, phaseType=PipelinePhaseType.distillation, status=PipelinePhaseStatus.in_progress)

    advance_job(job, phase, Pipeline(id="p"), NoSpecPlugin(), backend)

    assert job.status == JobStatus.errored and backend.cancelled == []
