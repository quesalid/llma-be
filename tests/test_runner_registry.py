import pytest

from lib.models import PipelinePhaseType
from lib.runners.registry import runner_module_for


@pytest.mark.parametrize(
    ("mode", "fine_tuning", "dpo"),
    [
        (None, "lib.runners.sft_finetune", None),
        ("dummy", "lib.runners.dummy", "lib.runners.dummy"),
        ("dummy_fallback", "lib.runners.sft_finetune", "lib.runners.dummy"),
    ],
)
def test_local_runner_modes(monkeypatch, mode, fine_tuning, dpo):
    if mode is None:
        monkeypatch.delenv("LLMA_LOCAL_RUNNER", raising=False)
    else:
        monkeypatch.setenv("LLMA_LOCAL_RUNNER", mode)

    assert runner_module_for(PipelinePhaseType.fine_tuning) == fine_tuning
    # DPO non ha ancora un runner reale.
    assert runner_module_for(PipelinePhaseType.rlhf_dpo) == dpo
