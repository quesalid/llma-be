import io
import json
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lib.backends.base import RunSpec, RunState
from lib.backends.cloud import MOUNT, CloudBackend, CloudConfig, job_command, remote_prefix
from lib.backends.errors import RunRejected
from lib.model_catalog import StudentModel
from lib.models import Job, JobErrorCode, PipelinePhaseType

SMALL = StudentModel("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", 0.5)
CONFIG = CloudConfig("token", "gra", "https://s3.gra.io.cloud.ovh.net", "gra", "AK", "SK", "bucket")


class FakeStore:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.copies: list[tuple[str, str]] = []

    def upload_bytes(self, key, data):
        self.objects[key] = data

    def upload_file(self, path, key):
        self.objects[key] = Path(path).read_bytes()

    def upload_dir(self, directory, prefix):
        for path in Path(directory).rglob("*"):
            if path.is_file():
                self.objects[prefix + path.relative_to(directory).as_posix()] = path.read_bytes()

    def read_bytes(self, key):
        return self.objects.get(key)

    def read_json(self, key):
        data = self.objects.get(key)
        return json.loads(data) if data is not None else None

    def keys(self, prefix):
        return [k for k in self.objects if k.startswith(prefix)]

    def download_prefix(self, prefix, directory, skip=()):
        for key in self.keys(prefix):
            relative = key[len(prefix):]
            if relative.startswith(skip):
                continue
            target = Path(directory) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.objects[key])

    def delete(self, key):
        self.objects.pop(key, None)

    def delete_prefix(self, prefix):
        for key in self.keys(prefix):
            del self.objects[key]

    def sizes(self, prefix):
        return {k: len(v) for k, v in self.objects.items() if k.startswith(prefix)}

    def copy(self, source_key, key):
        self.copies.append((source_key, key))
        self.objects[key] = self.objects[source_key]


class FakeClient:
    def __init__(self, states=()):
        self.states = list(states)
        self.jobs: list[dict] = []
        self.pushes: list[str] = []
        self.killed: list[str] = []
        self.datastores: list[str] = []
        self.duration = "0"
        self.data_sync: list[dict] = []

    def ensure_s3_datastore(self, alias, endpoint, region, access_key, secret_key):
        self.datastores.append(alias)

    def submit_job(self, spec):
        self.jobs.append(spec)
        return {"id": "ovh-job-1"}

    def get_job(self, job_id):
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return {"id": job_id, "status": {"state": state, "duration": self.duration, "dataSync": self.data_sync}}

    def kill_job(self, job_id):
        self.killed.append(job_id)

    def push_data(self, job_id):
        self.pushes.append(job_id)

    def job_log(self, job_id):
        return "log dal provider"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMA_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("CORPUS_STORAGE_LOCAL_ROOT", str(tmp_path / "corpus"))
    monkeypatch.setenv("LLMA_LOCAL_RUNNER", "off")
    monkeypatch.setenv("TEACHER_API_KEY_ENCRYPTION_KEY", "chiave-di-cifratura")
    monkeypatch.setenv("LLMA_SFT_MAX_LENGTH", "1024")
    monkeypatch.setenv("LLMA_CLOUD_MAX_MINUTES", "180")
    (tmp_path / "corpus" / "p").mkdir(parents=True)
    (tmp_path / "corpus" / "p" / "casi.jsonl").write_text("{}", encoding="utf-8")
    adapter = tmp_path / "prev" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"pesi")
    abstention = tmp_path / "prev" / "abstention.jsonl"
    abstention.write_text("{}", encoding="utf-8")
    return tmp_path


def spec(env: Path, phase=PipelinePhaseType.fine_tuning, budget=1.0) -> RunSpec:
    return RunSpec(
        job_id="J", pipeline_id="p", phase_type=phase, config={}, model=SMALL,
        input_model={"kind": "lora_adapter", "path": str(env / "prev" / "adapter"),
                     "abstentionFiles": [str(env / "prev" / "abstention.jsonl")]},
        teacher={"option": "mistral-large", "apiKeyEncrypted": "cifrata", "budgetEur": budget},
    )


def test_submit_uploads_the_run_and_starts_a_job_on_the_smallest_gpu_that_fits(env):
    store, client = FakeStore(), FakeClient()
    backend = CloudBackend(CONFIG, client, store)

    handle = backend.submit(Job(id="J"), spec(env))

    assert handle == "ovh-job-1"
    prefix = remote_prefix("J")
    remote_spec = json.loads(store.objects[prefix + "spec.json"])
    assert remote_spec["strategy"] == "lora_16bit"
    assert remote_spec["input_model"]["path"] == f"{MOUNT}/inputs/model"
    assert remote_spec["input_model"]["abstentionFiles"] == [f"{MOUNT}/inputs/abstention/0.jsonl"]
    assert store.objects[prefix + "inputs/model/adapter_model.safetensors"] == b"pesi"
    assert prefix + "corpus/p/casi.jsonl" in store.objects
    code = zipfile.ZipFile(io.BytesIO(store.objects[prefix + "code.zip"]))
    assert "lib/runners/__main__.py" in code.namelist()
    assert not any("__pycache__" in name for name in code.namelist())

    job = client.jobs[0]
    assert job["resources"] == {"flavor": "l4-1-gpu", "flavorCount": 1}
    assert job["volumes"][0]["volumeSource"]["dataStore"] == {"alias": "llma-s3", "container": "bucket", "prefix": prefix}
    env_vars = {e["name"]: e["value"] for e in job["envVars"]}
    assert env_vars["TEACHER_API_KEY_ENCRYPTION_KEY"] == "chiave-di-cifratura"
    assert env_vars["LLMA_SFT_MAX_LENGTH"] == "1024"
    assert env_vars["CORPUS_STORAGE_LOCAL_ROOT"] == f"{MOUNT}/corpus"
    # Le credenziali del cloud restano sulla macchina locale.
    assert not any(name.startswith("OVH_") for name in env_vars)
    assert client.datastores == ["llma-s3"]


def test_dummy_runner_phases_run_on_a_single_cpu(env, monkeypatch):
    monkeypatch.setenv("LLMA_LOCAL_RUNNER", "dummy_fallback")
    client = FakeClient()

    CloudBackend(CONFIG, client, FakeStore()).submit(Job(id="J"), spec(env, PipelinePhaseType.rlhf_dpo))

    assert client.jobs[0]["resources"] == {"flavor": "ai1-1-cpu", "flavorCount": 1}


def test_job_duration_is_capped_by_the_pipeline_budget(env):
    client = FakeClient()

    CloudBackend(CONFIG, client, FakeStore()).submit(Job(id="J"), spec(env, budget=0.5))

    # 0,50 € a ~0,75 €/h di L4 = 40 minuti, meno dei 180 configurati.
    assert client.jobs[0]["timeout"] == str(40 * 60)


def test_budget_too_small_for_a_gpu_job_is_rejected(env):
    with pytest.raises(RunRejected) as raised:
        CloudBackend(CONFIG, FakeClient(), FakeStore()).submit(Job(id="J"), spec(env, budget=0.05))

    assert raised.value.code == JobErrorCode.backend_not_available


def test_deployment_is_not_run_in_the_cloud(env):
    with pytest.raises(RunRejected):
        CloudBackend(CONFIG, FakeClient(), FakeStore()).submit(Job(id="J"), spec(env, PipelinePhaseType.deployment))


def started(env, states) -> tuple[CloudBackend, FakeStore, FakeClient, Job]:
    store, client = FakeStore(), FakeClient(states)
    backend = CloudBackend(CONFIG, client, store)
    job = Job(id="J", progressPercent=0)
    job.externalRunId = backend.submit(job, spec(env))
    return backend, store, client, job


def test_running_job_is_synced_to_read_its_progress(env, monkeypatch):
    backend, store, client, job = started(env, ["QUEUED", "RUNNING", "RUNNING"])
    store.upload_bytes(remote_prefix("J") + "status.json", b'{"state": "running", "progress": 42}')

    assert backend.poll(job).state == RunState.running  # in coda: nessuna sincronizzazione
    assert client.pushes == []
    status = backend.poll(job)
    assert (status.state, status.progress_percent) == (RunState.running, 42)
    backend.poll(job)
    assert client.pushes == ["ovh-job-1"]  # una sola per intervallo


@pytest.mark.parametrize(
    "state, status, code",
    [
        ("FAILED", {"state": "failed", "code": "gpu_oom", "error": "OOM"}, JobErrorCode.gpu_oom),
        ("TIMEOUT", None, JobErrorCode.run_timeout),
        ("DONE", None, JobErrorCode.runner_crashed),
        ("ERROR", None, JobErrorCode.runner_crashed),
    ],
)
def test_finished_job_failures(env, state, status, code):
    backend, store, _, job = started(env, [state])
    if status is not None:
        store.upload_bytes(remote_prefix("J") + "status.json", json.dumps(status).encode())

    result = backend.poll(job)

    assert (result.state, result.error_code) == (RunState.failed, code)


def test_outputs_come_back_with_local_paths_and_the_gpu_cost(env):
    backend, store, client, job = started(env, ["DONE"])
    client.duration = "1200"  # 20 minuti di L4
    prefix = remote_prefix("J")
    outputs = {
        "metrics": [{"type": "eval_loss", "value": "1.2", "thresholdStatus": "above"}],
        "model": {"kind": "lora_adapter", "path": f"{MOUNT}/adapter",
                  "abstentionFiles": [f"{MOUNT}/inputs/abstention/0.jsonl"]},
        "cost": 0.05,
    }
    store.upload_bytes(prefix + "outputs.json", json.dumps(outputs).encode())
    store.upload_bytes(prefix + "status.json", b'{"state": "completed", "progress": 100}')
    store.upload_bytes(prefix + "adapter/adapter_model.safetensors", b"nuovi pesi")
    store.upload_bytes(prefix + "checkpoints/trainer/x", b"pesante")

    assert backend.poll(job).state == RunState.completed
    result = backend.collect_outputs(job, spec(env))

    local = env / "runs" / "J"
    assert result.model["path"] == str(local / "adapter")
    assert (local / "adapter" / "adapter_model.safetensors").read_bytes() == b"nuovi pesi"
    # Il file ereditato torna al suo percorso locale originale.
    assert result.model["abstentionFiles"] == [str(env / "prev" / "abstention.jsonl")]
    assert not (local / "checkpoints" / "trainer").exists()
    assert result.cost == pytest.approx(0.05 + 0.75 * 20 / 60)
    # Anche il file locale ha i percorsi locali.
    assert json.loads((local / "outputs.json").read_text())["model"]["path"] == str(local / "adapter")


def test_missing_input_adapter_is_reported_instead_of_running_without_it(env):
    broken = spec(env)
    broken.input_model["path"] = str(env / "non-esiste")

    with pytest.raises(RunRejected) as raised:
        CloudBackend(CONFIG, FakeClient(), FakeStore()).submit(Job(id="J"), broken)

    assert "rieseguita" in raised.value.message


def test_inputs_of_a_previous_attempt_are_replaced(env):
    store = FakeStore()
    store.upload_bytes(remote_prefix("J") + "inputs/model/vecchio.safetensors", b"vecchi pesi")

    CloudBackend(CONFIG, FakeClient(), store).submit(Job(id="J"), spec(env))

    assert remote_prefix("J") + "inputs/model/vecchio.safetensors" not in store.objects


def test_cancel_kills_the_job(env):
    backend, _, client, job = started(env, ["RUNNING"])

    backend.cancel(job)
    backend.cancel(job)

    assert client.killed == ["ovh-job-1", "ovh-job-1"]


def test_job_command_reports_a_failed_dependency_install():
    command = job_command()

    assert "pip install" in command and "requirements-runner.txt" in command
    assert '"code": "dependency_missing"' in command
    assert command.strip().endswith("tee -a runner.log")


def test_feasibility_does_not_need_redis():
    # I runner nei job cloud la importano, e lì redis (lib.capabilities) non c'è.
    import subprocess
    import sys

    code = "import sys, lib.feasibility; print('lib.capabilities' in sys.modules, 'redis' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert out.stdout.split() == ["False", "False"]


class FlakyClient(FakeClient):
    """Un client che a comando non raggiunge OVH (rete giù, DNS)."""

    def __init__(self, states, error=None):
        super().__init__(states)
        self.error = error

    def get_job(self, job_id):
        if self.error is not None:
            raise self.error
        return super().get_job(job_id)


def test_network_outage_keeps_the_job_running_until_the_limit(env, monkeypatch):
    store, client = FakeStore(), FlakyClient(["RUNNING"])
    backend = CloudBackend(CONFIG, client, store)
    job = Job(id="J", progressPercent=40)
    job.externalRunId = backend.submit(job, spec(env))
    client.error = RunRejected(JobErrorCode.cloud_unavailable, "getaddrinfo failed")

    assert backend.poll(job).state == RunState.running  # appena irraggiungibile: si aspetta

    monkeypatch.setenv("LLMA_CLOUD_UNREACHABLE_MINUTES", "0")
    status = backend.poll(job)
    assert (status.state, status.error_code) == (RunState.failed, JobErrorCode.cloud_unavailable)


def test_connection_comes_back_and_the_outage_is_forgotten(env, monkeypatch):
    store, client = FakeStore(), FlakyClient(["RUNNING"])
    backend = CloudBackend(CONFIG, client, store)
    job = Job(id="J", progressPercent=40)
    job.externalRunId = backend.submit(job, spec(env))
    client.error = RunRejected(JobErrorCode.cloud_unavailable, "rete giù")
    backend.poll(job)
    client.error = None
    backend.poll(job)

    # Tornata la rete, il conteggio dell'interruzione si azzera.
    assert json.loads((env / "runs" / "J" / "cloud.json").read_text())["unreachableSince"] is None


def test_rejected_token_is_not_treated_as_an_outage(env):
    store, client = FakeStore(), FlakyClient(["RUNNING"])
    backend = CloudBackend(CONFIG, client, store)
    job = Job(id="J")
    job.externalRunId = backend.submit(job, spec(env))
    client.error = RunRejected(JobErrorCode.cloud_auth_failed, "token rifiutato")

    with pytest.raises(RunRejected):
        backend.poll(job)


def _sync(state: str, minutes_ago: float) -> dict:
    created = datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)
    return {"createdAt": created.isoformat().replace("+00:00", "Z"), "spec": {"direction": "push", "manual": True},
            "status": {"state": state}}


def test_no_new_sync_while_the_previous_one_is_running(env):
    backend, _, client, job = started(env, ["RUNNING"])
    client.data_sync = [_sync("DONE", 5), _sync("RUNNING", 1)]

    assert backend.poll(job).state == RunState.running
    assert client.pushes == []


def test_a_stuck_sync_stops_the_run_instead_of_losing_its_results(env):
    backend, _, client, job = started(env, ["RUNNING"])
    client.data_sync = [_sync("RUNNING", 20)]

    status = backend.poll(job)

    assert (status.state, status.error_code) == (RunState.failed, JobErrorCode.cloud_unavailable)
    assert "ferma" in status.error


def test_cancel_of_a_job_that_cannot_be_stopped_does_not_fail(env):
    backend, _, client, job = started(env, ["FINALIZING"])

    def refuse(job_id):
        raise RunRejected(JobErrorCode.cloud_unavailable, "HTTP 400: job can't be stopped")

    client.kill_job = refuse
    backend.cancel(job)


def test_inputs_produced_by_a_cloud_job_are_copied_inside_the_bucket(env):
    # L'adapter di un job cloud precedente, scaricato nella sua cartella locale del run.
    adapter = env / "runs" / "prev-job" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_model.safetensors").write_bytes(b"pesi addestrati")
    (adapter / "adapter_config.json").write_bytes(b"{}")
    store, client = FakeStore(), FakeClient(["RUNNING"])
    store.objects["runs/prev-job/adapter/adapter_model.safetensors"] = b"pesi addestrati"
    store.objects["runs/prev-job/adapter/adapter_config.json"] = b"{ diverso }"
    backend = CloudBackend(CONFIG, client, store)
    run_spec = spec(env)
    run_spec.input_model = {**run_spec.input_model, "path": str(adapter)}

    backend.submit(Job(id="J", progressPercent=0), run_spec)

    assert store.copies == [("runs/prev-job/adapter/adapter_model.safetensors", "runs/J/inputs/model/adapter_model.safetensors")]
    # Dimensione diversa nel bucket: si carica la versione locale.
    assert store.objects["runs/J/inputs/model/adapter_config.json"] == b"{}"
    # Fuori dalla cartella dei run (es. file dell'utente): sempre caricato.
    assert store.objects["runs/J/inputs/abstention/0.jsonl"] == b"{}"


def test_the_previous_adapter_reaches_the_job_for_the_comparison(env):
    previous = env / "prev" / "distill-adapter"
    previous.mkdir(parents=True)
    (previous / "adapter_model.safetensors").write_bytes(b"pesi della distillazione")
    store, client = FakeStore(), FakeClient(["RUNNING"])
    backend = CloudBackend(CONFIG, client, store)
    run_spec = spec(env)
    run_spec.input_model = {**run_spec.input_model, "previousAdapter": {"kind": "lora_adapter", "path": str(previous)}}

    backend.submit(Job(id="J", progressPercent=0), run_spec)

    sent = json.loads(store.objects["runs/J/spec.json"])
    assert sent["input_model"]["previousAdapter"]["path"] == "/workspace/run/inputs/previous"
    assert store.objects["runs/J/inputs/previous/adapter_model.safetensors"] == b"pesi della distillazione"
