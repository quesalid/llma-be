"""
    Verifica, lato FastAPI e prima di creare il job, se una fase può girare
    nella location scelta. Usa le capacità che il worker locale pubblica su
    Redis (lib.capabilities), non la macchina di FastAPI. Il worker ripete
    la stessa verifica al submit (LocalGpuBackend), perché nel frattempo le
    condizioni possono cambiare: questa serve a non creare job destinati a
    fallire e a spiegare all'utente perché, prima che clicchi.
"""
from lib.backends import EXECUTION_MODE
from lib.backends.cloud import CloudConfig, cloud_not_configured_message
from lib.capabilities import read_published_capabilities
from lib.feasibility import CloudPlacement, Feasibility, check_cloud_feasibility, check_local_feasibility
from lib.model_catalog import StudentModel
from lib.models import ComputeLocation, JobErrorCode, PipelinePhaseType
from lib.runners.registry import runner_module_for


class PhaseNotRunnableError(Exception):
    def __init__(self, feasibility: Feasibility):
        super().__init__(feasibility.message)
        self.feasibility = feasibility


def check_location(
    model: StudentModel | None, phase_type: PipelinePhaseType, location: ComputeLocation | None
) -> Feasibility:
    """model = lib.model_catalog.student_model_for(pipeline); None se la
    pipeline non ha un modello student riconoscibile."""
    if EXECUTION_MODE == "simulated":
        # La simulazione gira ovunque: nessun vincolo di GPU o provider.
        return Feasibility(ok=True)

    if model is None:
        return Feasibility.rejected(
            JobErrorCode.unknown_student_model, "La pipeline non ha un modello student riconoscibile"
        )

    if location == ComputeLocation.cloud:
        return _check_cloud(model, phase_type)

    # location None (export del Deployment) = macchina locale, come in
    # lib.backends.get_backend.
    feasibility = check_local_feasibility(model, phase_type, read_published_capabilities())
    if feasibility.ok and runner_module_for(phase_type) is None:
        return Feasibility.rejected(
            JobErrorCode.no_local_runner, f"La fase {phase_type.value} non è ancora eseguibile in locale."
        )
    return feasibility


def _check_cloud(model: StudentModel, phase_type: PipelinePhaseType) -> Feasibility:
    if CloudConfig.from_env() is None:
        return Feasibility.rejected(JobErrorCode.backend_not_available, cloud_not_configured_message())
    placement = check_cloud_feasibility(model, phase_type)
    if not isinstance(placement, CloudPlacement):
        return placement
    if runner_module_for(phase_type) is None:
        return Feasibility.rejected(
            JobErrorCode.no_local_runner, f"La fase {phase_type.value} non è ancora eseguibile."
        )
    return placement.feasibility


def cloud_gpu_for(model: StudentModel | None, phase_type: PipelinePhaseType) -> str | None:
    """La GPU cloud su cui girerebbe la fase (es. "NVIDIA L4"), per la stima mostrata all'utente."""
    if model is None or CloudConfig.from_env() is None:
        return None
    placement = check_cloud_feasibility(model, phase_type)
    return placement.flavor.gpu if isinstance(placement, CloudPlacement) else None


def ensure_runnable(
    model: StudentModel | None, phase_type: PipelinePhaseType, location: ComputeLocation | None
) -> None:
    feasibility = check_location(model, phase_type, location)
    if not feasibility.ok:
        raise PhaseNotRunnableError(feasibility)


def feasibility_to_api(feasibility: Feasibility) -> dict | None:
    """Motivo dell'indisponibilità nel formato delle risposte API, None se
    la fase è eseguibile."""
    if feasibility.ok:
        return None
    return {"code": feasibility.code, "message": feasibility.message}
