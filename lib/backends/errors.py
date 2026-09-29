from lib.models import JobErrorCode


class RunRejected(Exception):
    """Il run non può partire o proseguire per un motivo noto e classificato
    (modello non supportato, GPU assente, dipendenze mancanti, ...). La
    sollevano plugin, backend e runner; lib.execution.advance_job la traduce
    in Job.errorCode/errorMessage, il runner in status.json."""

    def __init__(self, code: JobErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
