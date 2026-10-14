"""
    Da quale modello parte una fase: l'output dell'ultima fase precedente che
    ne ha prodotto uno ed è ancora valida, altrimenti il modello student
    originale. Le fasi di training lavorano tutte sullo stesso adapter LoRA,
    che ciascuna riprende dalla precedente e continua ad addestrare.
"""
from lib.models import PipelinePhase, PipelinePhaseStatus

# Solo le fasi concluse con successo contano: una fase invalidata (rerun di
# una fase precedente), in errore o ancora da eseguire non ha un output valido.
_VALID_OUTPUT_STATUSES = {PipelinePhaseStatus.gate_passed, PipelinePhaseStatus.completed}


def input_model_for(phases: list[PipelinePhase], phase_index: int) -> dict | None:
    """L'outputModel da cui parte la fase phase_index, None = modello originale.
    Un outputModel con "baseOnly" (la Valutazione ha visto che l'adapter non
    batte il modello base con RAG) riporta al modello originale."""
    model = _latest_output(phases, phase_index, "outputModel")
    return None if model and model.get("baseOnly") else model


def input_index_for(phases: list[PipelinePhase], phase_index: int) -> dict | None:
    """L'indice RAG (outputIndex) disponibile per la fase phase_index, None = nessuno."""
    return _latest_output(phases, phase_index, "outputIndex")


def _latest_output(phases: list[PipelinePhase], phase_index: int, attribute: str) -> dict | None:
    earlier = sorted(
        (
            p
            for p in phases
            if p.index < phase_index and p.status in _VALID_OUTPUT_STATUSES and getattr(p, attribute)
        ),
        key=lambda p: p.index,
    )
    return getattr(earlier[-1], attribute) if earlier else None
