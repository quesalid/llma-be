import importlib
import os
from typing import Callable

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode, PipelinePhaseType

# Modulo (con una funzione run(ctx)) che esegue ciascun tipo di fase in
# locale. Le fasi senza voce non sono eseguibili sulla GPU locale:
# LocalGpuBackend.submit fallisce subito invece di lanciare un processo.
RUNNER_MODULES: dict[PipelinePhaseType, str] = {}


def runner_module_for(phase_type: PipelinePhaseType) -> str | None:
    # LLMA_LOCAL_RUNNER=dummy esegue ogni fase con il runner finto (attesa a
    # tempo, nessuna GPU): serve a provare processo, pausa e ripresa di
    # LocalGpuBackend su una macchina qualunque. Letta a ogni chiamata, non
    # all'import, così vale anche se il .env viene caricato dopo.
    if os.environ.get("LLMA_LOCAL_RUNNER") == "dummy":
        return "lib.runners.dummy"
    return RUNNER_MODULES.get(phase_type)


def load_runner(phase_type: PipelinePhaseType) -> Callable:
    module_name = runner_module_for(phase_type)
    if module_name is None:
        raise RunRejected(JobErrorCode.no_local_runner, f"Nessun runner locale per la fase {phase_type.value}")
    return importlib.import_module(module_name).run
