from lib.backends.base import ExecutionBackend, RunOutputs, RunSpec, RunStatus
from lib.backends.errors import RunRejected
from lib.models import Job, JobErrorCode


class UnavailableBackend(ExecutionBackend):
    """Segnaposto per una location senza backend utilizzabile: submit()
    rifiuta il run e lib.execution.advance_job manda il job in 'errored' con
    il motivo, invece di lasciarlo attivo per sempre."""

    def __init__(self, reason: str):
        self._reason = reason

    def submit(self, job: Job, spec: RunSpec) -> str | None:
        raise RunRejected(JobErrorCode.backend_not_available, self._reason)

    def poll(self, job: Job) -> RunStatus:
        raise RunRejected(JobErrorCode.backend_not_available, self._reason)

    def cancel(self, job: Job) -> None:
        pass

    def collect_outputs(self, job: Job, spec: RunSpec) -> RunOutputs:
        raise RunRejected(JobErrorCode.backend_not_available, self._reason)
