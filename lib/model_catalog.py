"""
    Il modello student come lo vedono fattibilità, backend e runner, e le
    regole che non dipendono da dove viene: tier in base ai parametri,
    snapshot salvato sulla pipeline, vecchi id da migrare.

    L'elenco dei modelli disponibili non è qui: viene da Hugging Face ed è
    nella tabella StudentModelEntry (vedi lib.student_models). Questo modulo
    non importa nulla da lib oltre ai modelli: lo usa anche il processo runner.
"""
from dataclasses import asdict, dataclass

from lib.models import AgentModelTier, Pipeline

# Soglie dei tier in miliardi di parametri: fast < 10B, balanced 10-100B,
# max_quality oltre.
FAST_MAX_PARAMS_BILLION = 10
BALANCED_MAX_PARAMS_BILLION = 100


@dataclass(frozen=True)
class StudentModel:
    id: str
    hf_repo: str
    params_billion: float


def tier_for_params(params_billion: float) -> AgentModelTier:
    if params_billion < FAST_MAX_PARAMS_BILLION:
        return AgentModelTier.fast
    if params_billion <= BALANCED_MAX_PARAMS_BILLION:
        return AgentModelTier.balanced
    return AgentModelTier.max_quality


def model_snapshot(model: StudentModel, *, license: str | None, gated: bool | None) -> dict:
    """Ciò che si salva in Pipeline.agentModelInfo alla creazione."""
    return {
        **asdict(model),
        "tier": tier_for_params(model.params_billion).value,
        "license": license,
        "gated": gated,
    }


# Id usati prima del catalogo HF (Pipeline.agentModel = "phi-mini-instruct",
# ...): servono solo a migrare le pipeline esistenti (vedi
# lib.student_models.migrate_legacy_agent_models).
LEGACY_STUDENT_MODELS: dict[str, StudentModel] = {
    "phi-mini-instruct": StudentModel(
        id="microsoft/Phi-3.5-mini-instruct", hf_repo="microsoft/Phi-3.5-mini-instruct", params_billion=3.8
    ),
    "llama-70b-instruct": StudentModel(
        id="meta-llama/Llama-3.3-70B-Instruct", hf_repo="meta-llama/Llama-3.3-70B-Instruct", params_billion=70.6
    ),
    "llama-405b-instruct": StudentModel(
        id="meta-llama/Llama-3.1-405B-Instruct", hf_repo="meta-llama/Llama-3.1-405B-Instruct", params_billion=405
    ),
}


def student_model_for(pipeline: Pipeline) -> StudentModel | None:
    """Il modello student di una pipeline, dallo snapshot salvato alla
    creazione. None se la pipeline non ne ha uno riconoscibile."""
    info = pipeline.agentModelInfo
    if info:
        return StudentModel(id=info["id"], hf_repo=info["hf_repo"], params_billion=info["params_billion"])
    return LEGACY_STUDENT_MODELS.get(pipeline.agentModel)
