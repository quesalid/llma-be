import importlib
import os
from typing import Callable

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode, PipelinePhaseType

# Modulo (con una funzione run(ctx)) che esegue ciascun tipo di fase in
# locale. Le fasi senza voce non sono eseguibili sulla GPU locale:
# LocalGpuBackend.submit fallisce subito invece di lanciare un processo.
RUNNER_MODULES: dict[PipelinePhaseType, str] = {
    PipelinePhaseType.distillation: "lib.runners.distill",
    PipelinePhaseType.fine_tuning: "lib.runners.sft_finetune",
    PipelinePhaseType.rag: "lib.runners.rag_build",
    PipelinePhaseType.tool_use: "lib.runners.tool_use",
    PipelinePhaseType.evaluation: "lib.runners.evaluate",
    PipelinePhaseType.guardrails: "lib.runners.guardrails",
    PipelinePhaseType.deployment: "lib.runners.deploy",
    PipelinePhaseType.student_trial: "lib.runners.student_trial",
}


def runner_module_for(phase_type: PipelinePhaseType) -> str | None:
    # LLMA_LOCAL_RUNNER (letta a ogni chiamata, non all'import, così vale
    # anche se il .env viene caricato dopo):
    # - "dummy": ogni fase con il runner finto (attesa a tempo, nessuna GPU),
    #   per provare processo, pausa e ripresa di LocalGpuBackend ovunque;
    # - "dummy_fallback": runner finto solo per le fasi che non hanno ancora
    #   un runner reale, così una pipeline si può percorrere tutta e provare
    #   davvero le fasi che invece ce l'hanno.
    mode = os.environ.get("LLMA_LOCAL_RUNNER")
    if mode == "dummy":
        return "lib.runners.dummy"
    module = RUNNER_MODULES.get(phase_type)
    if module is None and mode == "dummy_fallback":
        return "lib.runners.dummy"
    return module


def load_runner(phase_type: PipelinePhaseType) -> Callable:
    module_name = runner_module_for(phase_type)
    if module_name is None:
        raise RunRejected(JobErrorCode.no_local_runner, f"Nessun runner locale per la fase {phase_type.value}")
    return importlib.import_module(module_name).run
