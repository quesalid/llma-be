import pytest

from lib.capabilities import GpuInfo, LocalCapabilities
from lib.feasibility import check_local_feasibility, fits_in_free_vram
from lib.model_catalog import LEGACY_STUDENT_MODELS
from lib.models import JobErrorCode, PipelinePhaseType

PHI = LEGACY_STUDENT_MODELS["phi-mini-instruct"]
LLAMA_70B = LEGACY_STUDENT_MODELS["llama-70b-instruct"]
LLAMA_405B = LEGACY_STUDENT_MODELS["llama-405b-instruct"]

TRAINING = PipelinePhaseType.fine_tuning
INFERENCE = PipelinePhaseType.evaluation


def gpus(*vram_gb: float, free_gb: float | None = None) -> LocalCapabilities:
    return LocalCapabilities(
        gpus=[
            GpuInfo(name=f"GPU {vram:g}GB", vramTotalGb=vram, vramFreeGb=vram if free_gb is None else free_gb)
            for vram in vram_gb
        ]
    )


@pytest.mark.parametrize(
    ("model", "phase_type", "vram_gb", "strategy"),
    [
        (PHI, TRAINING, 24, "lora_16bit"),
        (PHI, TRAINING, 12, "lora_16bit"),
        (PHI, TRAINING, 8, "qlora_4bit"),
        (PHI, INFERENCE, 12, "inference_16bit"),
        (LLAMA_70B, TRAINING, 48, "qlora_4bit"),
        (LLAMA_70B, TRAINING, 80, "qlora_4bit"),
        (LLAMA_70B, INFERENCE, 48, "inference_4bit"),
    ],
)
def test_picks_most_precise_strategy_that_fits(model, phase_type, vram_gb, strategy):
    result = check_local_feasibility(model, phase_type, gpus(vram_gb))

    assert result.ok
    assert result.strategy == strategy
    assert result.estimated_vram_gb <= vram_gb


@pytest.mark.parametrize(("model", "vram_gb"), [(PHI, 4), (LLAMA_70B, 24)])
def test_rejects_model_that_does_not_fit_even_quantized(model, vram_gb):
    result = check_local_feasibility(model, TRAINING, gpus(vram_gb))

    assert not result.ok
    assert result.code == JobErrorCode.insufficient_vram
    assert model.id in result.message


def test_rejects_cloud_only_model_regardless_of_gpu():
    result = check_local_feasibility(LLAMA_405B, TRAINING, gpus(1000))

    assert result.code == JobErrorCode.model_not_supported_locally


def test_cloud_only_model_is_reported_before_missing_worker():
    # Il motivo più utile per l'utente: anche avviando il worker non cambierebbe nulla.
    result = check_local_feasibility(LLAMA_405B, TRAINING, None)

    assert result.code == JobErrorCode.model_not_supported_locally


def test_no_published_capabilities_means_no_local_worker():
    assert check_local_feasibility(PHI, TRAINING, None).code == JobErrorCode.no_local_worker


def test_worker_without_gpu():
    assert check_local_feasibility(PHI, TRAINING, LocalCapabilities(gpus=[])).code == JobErrorCode.no_gpu


def test_uses_the_largest_gpu():
    result = check_local_feasibility(LLAMA_70B, TRAINING, gpus(24, 48, 16))

    assert result.ok
    assert result.strategy == "qlora_4bit"


def test_fits_in_free_vram_distinguishes_busy_gpu():
    feasibility = check_local_feasibility(PHI, TRAINING, gpus(24))

    assert fits_in_free_vram(feasibility, gpus(24, free_gb=20))
    assert not fits_in_free_vram(feasibility, gpus(24, free_gb=4))


def test_rag_needs_no_gpu_and_no_vram():
    # Il RAG non carica il modello student: anche il 405B e una macchina senza GPU vanno bene.
    result = check_local_feasibility(LLAMA_405B, PipelinePhaseType.rag, LocalCapabilities(gpus=[]))

    assert result.ok
    assert fits_in_free_vram(result, LocalCapabilities(gpus=[]))


def test_rag_still_needs_a_local_worker():
    assert check_local_feasibility(PHI, PipelinePhaseType.rag, None).code == JobErrorCode.no_local_worker
