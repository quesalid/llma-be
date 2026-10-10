import pytest

import lib.preflight as preflight
from lib.capabilities import GpuInfo, LocalCapabilities
from lib.model_catalog import LEGACY_STUDENT_MODELS
from lib.models import ComputeLocation, JobErrorCode, PipelinePhaseType

TRAINING = PipelinePhaseType.fine_tuning
PHI = LEGACY_STUDENT_MODELS["phi-mini-instruct"]
LLAMA_405B = LEGACY_STUDENT_MODELS["llama-405b-instruct"]


@pytest.fixture
def real_mode(monkeypatch):
    monkeypatch.setattr(preflight, "EXECUTION_MODE", "real")
    monkeypatch.setenv("LLMA_LOCAL_RUNNER", "dummy")


def publish(monkeypatch, capabilities: LocalCapabilities | None) -> None:
    monkeypatch.setattr(preflight, "read_published_capabilities", lambda: capabilities)


def rtx_4090() -> LocalCapabilities:
    return LocalCapabilities(gpus=[GpuInfo(name="RTX 4090", vramTotalGb=24, vramFreeGb=24)])


def test_simulated_mode_runs_anywhere(monkeypatch):
    monkeypatch.setattr(preflight, "EXECUTION_MODE", "simulated")
    publish(monkeypatch, None)

    assert preflight.check_location(LLAMA_405B, TRAINING, ComputeLocation.local).ok


def test_local_uses_published_capabilities(real_mode, monkeypatch):
    publish(monkeypatch, rtx_4090())

    result = preflight.check_location(PHI, TRAINING, ComputeLocation.local)

    assert result.ok
    assert result.strategy == "lora_16bit"


def test_deployment_without_location_is_checked_as_local(real_mode, monkeypatch):
    publish(monkeypatch, None)

    result = preflight.check_location(PHI, PipelinePhaseType.deployment, None)

    assert result.code == JobErrorCode.no_local_worker


def test_phase_without_local_runner(real_mode, monkeypatch):
    monkeypatch.delenv("LLMA_LOCAL_RUNNER")
    publish(monkeypatch, rtx_4090())

    result = preflight.check_location(PHI, PipelinePhaseType.rlhf_dpo, ComputeLocation.local)

    assert result.code == JobErrorCode.no_local_runner


CLOUD_ENV = ("OVH_AI_TOKEN", "OVH_AI_REGION", "OVH_S3_ENDPOINT", "OVH_S3_REGION", "OVH_S3_ACCESS_KEY",
             "OVH_S3_SECRET_KEY", "OVH_S3_BUCKET")


@pytest.fixture
def cloud_configured(monkeypatch):
    for name in CLOUD_ENV:
        monkeypatch.setenv(name, "x")


def test_cloud_not_configured(real_mode, monkeypatch):
    for name in CLOUD_ENV:
        monkeypatch.delenv(name, raising=False)

    result = preflight.check_location(PHI, TRAINING, ComputeLocation.cloud)

    assert result.code == JobErrorCode.backend_not_available
    assert "OVH_AI_TOKEN" in result.message


def test_cloud_picks_a_strategy_without_a_local_worker(real_mode, cloud_configured, monkeypatch):
    publish(monkeypatch, None)  # nessun worker locale: in cloud non conta

    result = preflight.check_location(PHI, TRAINING, ComputeLocation.cloud)

    assert result.ok and result.strategy == "lora_16bit"


def test_cloud_rejects_models_larger_than_its_biggest_gpu(real_mode, cloud_configured):
    result = preflight.check_location(LLAMA_405B, TRAINING, ComputeLocation.cloud)

    assert result.code == JobErrorCode.insufficient_vram


def test_deployment_stays_local(real_mode, cloud_configured):
    result = preflight.check_location(PHI, PipelinePhaseType.deployment, ComputeLocation.cloud)

    assert result.code == JobErrorCode.backend_not_available


def test_pipeline_without_recognizable_model(real_mode, monkeypatch):
    publish(monkeypatch, rtx_4090())

    result = preflight.check_location(None, TRAINING, ComputeLocation.local)

    assert result.code == JobErrorCode.unknown_student_model


def test_ensure_runnable_raises_with_api_detail(real_mode, monkeypatch):
    publish(monkeypatch, LocalCapabilities(gpus=[]))

    with pytest.raises(preflight.PhaseNotRunnableError) as raised:
        preflight.ensure_runnable(PHI, TRAINING, ComputeLocation.local)

    detail = preflight.feasibility_to_api(raised.value.feasibility)
    assert detail["code"] == JobErrorCode.no_gpu
    assert "GPU" in detail["message"]
