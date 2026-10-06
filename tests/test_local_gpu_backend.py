import json
import time

import pytest

from lib.backends.errors import RunRejected
from lib.backends.local_gpu import LocalGpuBackend
from lib.execution import advance_job
from lib.models import (
    ComputeLocation,
    Job,
    JobErrorCode,
    JobStatus,
    Pipeline,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
    PluginType,
)
from lib.plugins import get_plugin


@pytest.fixture
def backend(monkeypatch, tmp_path):
    monkeypatch.setenv("LLMA_RUNS_DIR", str(tmp_path))
    monkeypatch.setenv("LLMA_LOCAL_RUNNER", "dummy")
    monkeypatch.setenv("LLMA_DUMMY_RUN_SECONDS", "1")
    monkeypatch.setenv("LLMA_FAKE_GPUS", "RTX 4090:24")
    return LocalGpuBackend()


def make_job(job_id: str, model_id: str = "phi-mini-instruct"):
    job = Job(
        id=job_id,
        name="test",
        status=JobStatus.ready,
        pluginType=PluginType.finetune_lora,
        pipeline="p",
        phaseIndex=1,
        location=ComputeLocation.local,
    )
    phase = PipelinePhase(
        id=f"phase-{job_id}",
        pipeline="p",
        index=1,
        phaseType=PipelinePhaseType.fine_tuning,
        status=PipelinePhaseStatus.in_progress,
        phaseConfig={},
    )
    return job, phase, Pipeline(id="p", agentModel=model_id)


def spec_for(job, phase, pipeline):
    return get_plugin(job.pluginType).build_spec(job, phase, pipeline)


def test_model_too_big_for_gpu_is_rejected_without_launching(backend, tmp_path):
    job, phase, pipeline = make_job("big", "llama-70b-instruct")

    with pytest.raises(RunRejected) as raised:
        backend.submit(job, spec_for(job, phase, pipeline))

    assert raised.value.code == JobErrorCode.insufficient_vram
    assert not (tmp_path / "big").exists()


def test_machine_without_gpu_is_rejected(backend, monkeypatch):
    monkeypatch.setenv("LLMA_FAKE_GPUS", "")
    job, phase, pipeline = make_job("nogpu")

    with pytest.raises(RunRejected) as raised:
        backend.submit(job, spec_for(job, phase, pipeline))

    assert raised.value.code == JobErrorCode.no_gpu


def test_busy_gpu_postpones_instead_of_failing(backend, monkeypatch):
    from lib.capabilities import GpuInfo, LocalCapabilities

    busy = LocalCapabilities(gpus=[GpuInfo(name="RTX 4090", vramTotalGb=24, vramFreeGb=2)])
    monkeypatch.setattr("lib.backends.local_gpu.detect_local_capabilities", lambda: busy)
    job, phase, pipeline = make_job("busy")

    assert backend.submit(job, spec_for(job, phase, pipeline)) is None


def test_strategy_chosen_at_submit_reaches_the_runner(backend, tmp_path):
    job, phase, pipeline = make_job("ok")
    plugin = get_plugin(job.pluginType)

    for _ in range(40):
        advance_job(job, phase, pipeline, plugin, backend)
        if job.status not in (JobStatus.ready, JobStatus.in_progress):
            break
        time.sleep(0.25)

    assert job.status == JobStatus.completed, job.errorMessage
    assert phase.status == PipelinePhaseStatus.gate_passed
    spec = json.loads((tmp_path / "ok" / "spec.json").read_text())
    assert spec["strategy"] == "lora_16bit"
    assert spec["model"]["hf_repo"] == "microsoft/Phi-3.5-mini-instruct"


def test_cancel_finds_the_process_through_the_lock_when_handle_was_never_saved(backend, monkeypatch):
    # Scenario: job cancellato insieme alla pipeline mentre il suo submit era
    # in corso, quindi externalRunId non è mai arrivato nel DB.
    import psutil

    monkeypatch.setenv("LLMA_DUMMY_RUN_SECONDS", "30")
    job, phase, pipeline = make_job("orphan")
    handle = backend.submit(job, spec_for(job, phase, pipeline))
    pid = int(handle.split(":")[0])

    backend.cancel(Job(id="orphan", externalRunId=None, status=JobStatus.archived))

    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    # GPU di nuovo libera per un altro job.
    other, other_phase, other_pipeline = make_job("next")
    assert backend.submit(other, spec_for(other, other_phase, other_pipeline)) is not None
    backend.cancel(other)


def test_purge_stops_the_runner_and_deletes_its_files(backend, monkeypatch, tmp_path):
    import psutil

    from lib.backends.local_gpu import purge_run

    monkeypatch.setenv("LLMA_DUMMY_RUN_SECONDS", "30")
    job, phase, pipeline = make_job("to-purge")
    handle = backend.submit(job, spec_for(job, phase, pipeline))
    pid = int(handle.split(":")[0])

    purge_run("to-purge", handle)

    assert not (tmp_path / "to-purge").exists()
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_purge_of_a_simulated_job_is_harmless(backend):
    from lib.backends.local_gpu import purge_run

    purge_run("never-ran-locally", "sim-never-ran-locally")


def test_rejection_marks_job_errored_with_code(backend):
    job, phase, pipeline = make_job("big-job", "llama-405b-instruct")

    advance_job(job, phase, pipeline, get_plugin(job.pluginType), backend)

    assert job.status == JobStatus.errored
    assert job.errorCode == JobErrorCode.model_not_supported_locally
    assert phase.status == PipelinePhaseStatus.errored
