from lib.backends.base import RunOutputs
from lib.model_lineage import input_model_for
from lib.models import Job, PipelinePhase, PipelinePhaseStatus, PipelinePhaseType
from lib.plugins import get_plugin_for_phase


def adapter(name: str) -> dict:
    return {"kind": "lora_adapter", "path": f"/runs/{name}/adapter", "baseModel": "org/model", "jobId": name}


def phase(index: int, status: PipelinePhaseStatus, output: dict | None = None) -> PipelinePhase:
    return PipelinePhase(
        index=index,
        phaseType=list(PipelinePhaseType)[index],
        status=status,
        phaseConfig={},
        outputModel=output,
    )


def test_first_training_phase_starts_from_the_original_model():
    phases = [phase(0, PipelinePhaseStatus.completed), phase(1, PipelinePhaseStatus.in_progress)]

    assert input_model_for(phases, 1) is None


def test_starts_from_the_latest_valid_output_before_it():
    phases = [
        phase(0, PipelinePhaseStatus.completed, adapter("distill")),
        phase(1, PipelinePhaseStatus.completed, adapter("finetune")),
        phase(2, PipelinePhaseStatus.completed),  # RAG: nessun modello prodotto
        phase(3, PipelinePhaseStatus.in_progress),
    ]

    assert input_model_for(phases, 3) == adapter("finetune")


def test_ignores_invalid_and_later_phases():
    phases = [
        phase(0, PipelinePhaseStatus.completed, adapter("distill")),
        phase(1, PipelinePhaseStatus.errored, adapter("broken")),
        phase(2, PipelinePhaseStatus.in_progress),
        phase(3, PipelinePhaseStatus.invalidated, adapter("stale")),
    ]

    assert input_model_for(phases, 2) == adapter("distill")


def test_gate_passed_output_is_already_usable():
    phases = [phase(0, PipelinePhaseStatus.gate_passed, adapter("distill")), phase(1, PipelinePhaseStatus.todo)]

    assert input_model_for(phases, 1) == adapter("distill")


def test_finalize_records_the_produced_model():
    fine_tuning = phase(1, PipelinePhaseStatus.in_progress)

    get_plugin_for_phase(PipelinePhaseType.fine_tuning).finalize(
        Job(id="j"), fine_tuning, RunOutputs(metrics=[], model=adapter("finetune"))
    )

    assert fine_tuning.outputModel == adapter("finetune")
    assert fine_tuning.status == PipelinePhaseStatus.gate_passed


def test_evaluation_that_rejects_the_adapter_sends_later_phases_to_the_base_model():
    phases = [
        phase(0, PipelinePhaseStatus.completed, adapter("distill")),
        phase(5, PipelinePhaseStatus.gate_passed, {"baseOnly": True, "discardedAdapterJob": "distill"}),
        phase(8, PipelinePhaseStatus.todo),
    ]

    assert input_model_for(phases, 8) is None
