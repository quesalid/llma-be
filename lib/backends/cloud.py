"""
    Backend cloud: esegue le fasi come job di OVHcloud AI Training su una GPU
    scelta in base alla VRAM stimata (lib.feasibility.check_cloud_feasibility).

    Lo stesso runner della GPU locale (`python -m lib.runners <run_dir>`)
    gira in un container pytorch/pytorch, con lo stesso protocollo su file
    (lib.runners.files). La cartella del run è un prefisso del bucket S3
    (runs/<job_id>/), montato nel job come MOUNT:
    - submit carica spec.json (con i percorsi in ingresso riscritti verso
      MOUNT), il codice di lib/ (code.zip), i file del corpus, l'adapter e
      l'indice delle fasi precedenti; poi crea il job, che installa le
      dipendenze (lib/cloud/requirements-runner.txt) e lancia il runner.
      Adapter, indice e file di astensione prodotti da un job cloud sono già
      nel bucket (runs/<job>/...): si copiano lì dentro invece di ricaricarli
      dalla macchina locale, che può avere poca banda in uscita;
    - poll chiede ogni SYNC_SECONDS una sincronizzazione del volume verso il
      bucket (altrimenti avverrebbe solo a fine job) e legge status.json. Una
      nuova sincronizzazione si chiede solo quando la precedente è finita:
      OVH a volte ne lascia una ferma, e allora anche quella di fine job
      resta in attesa e i risultati non arrivano nel bucket. Una
      sincronizzazione ferma da LLMA_CLOUD_SYNC_STUCK_MINUTES chiude il run
      con un errore, così la GPU non lavora per risultati che andrebbero persi;
    - collect_outputs scarica risultati e log nella cartella locale del run,
      riscrive i percorsi verso di essa e aggiunge al costo del run quello
      della GPU (durata x prezzo orario indicativo, LLMA_OVH_PRICE_<FLAVOR>).

    Pausa/ripresa: i checkpoint restano nel bucket, un nuovo job riparte da lì.
    Ogni job ha una durata massima (LLMA_CLOUD_MAX_MINUTES, ridotta perché il
    solo costo della GPU non superi il budget della pipeline), oltre la
    quale OVHcloud lo ferma: un job bloccato non costa all'infinito.
"""
import io
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from dataclasses import dataclass, replace
from pathlib import Path

from lib.backends.base import ExecutionBackend, RunOutputs, RunSpec, RunState, RunStatus
from lib.backends.errors import RunRejected
from lib.backends.local_gpu import run_dir_for
from lib.cloud.object_store import ObjectStore
from lib.cloud.ovh_ai import OvhAiClient
from lib.corpus_storage import get_corpus_storage
from lib.feasibility import CLOUD_CPU_FLAVOR, CloudPlacement, Feasibility, check_cloud_feasibility
from lib.models import Job, JobErrorCode
from lib.runners.files import OUTPUTS_FILE, SPEC_FILE, STATUS_FILE, read_json, spec_to_dict, write_json_atomic
from lib.runners.registry import runner_module_for

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOUNT = "/workspace/run"
CODE_DIR = "/tmp/llma-code"
# I container di AI Training non girano come root: le dipendenze vanno nella
# cartella utente di Python (pip --user), che vede anche i pacchetti
# dell'immagine (torch) e non li reinstalla. --break-system-packages: il
# Python dell'immagine è quello di sistema di Ubuntu (PEP 668), ma in un
# container usa e getta non c'è nulla da proteggere.
PYTHON_USER_BASE = "/tmp/llma-pyuser"
REMOTE_LOG = "runner.log"
CLOUD_STATE_FILE = "cloud.json"
DEFAULT_IMAGE = "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime"
DUMMY_RUNNER = "lib.runners.dummy"
DEFAULT_DATASTORE_ALIAS = "llma-s3"
DEFAULT_MAX_MINUTES = 180
MIN_MINUTES = 15
DEFAULT_SYNC_SECONDS = 60
# Dopo quanti minuti di OVH irraggiungibile un job in corso si dà per perso.
DEFAULT_UNREACHABLE_MINUTES = 60
# Dopo quanti minuti una sincronizzazione del volume ancora in corso è ferma.
DEFAULT_SYNC_STUCK_MINUTES = 15
SYNC_FINISHED_STATES = {"DONE", "FAILED", "ERROR", "INTERRUPTED"}
LOG_TAIL_LINES = 20
# Prezzi orari indicativi in euro (IVA esclusa) per unità di flavor, da
# verificare nel pannello OVHcloud: LLMA_OVH_PRICE_<FLAVOR> li sostituisce
# (es. LLMA_OVH_PRICE_L4_1_GPU=0.75).
DEFAULT_PRICES_EUR_PER_HOUR = {
    "l4-1-gpu": 0.75,
    "a10-1-gpu": 0.76,
    "l40s-1-gpu": 1.40,
    "h100-1-gpu": 2.80,
    "ai1-1-cpu": 0.04,
}
# File del run che non servono in locale: il codice, i dati in ingresso (già
# in locale) e i checkpoint (restano nel bucket per un'eventuale ripresa).
NOT_DOWNLOADED = ("code.zip", "corpus/", "inputs/", "checkpoints/")
# Variabili d'ambiente passate al job: segreti che servono al runner e
# impostazioni dei runner.
FORWARDED_ENV = ("TEACHER_API_KEY_ENCRYPTION_KEY", "HF_TOKEN", "LLMA_LOCAL_RUNNER")
FORWARDED_ENV_PREFIXES = ("LLMA_SFT_", "LLMA_RAG_", "LLMA_TEACHER_")

RUNNING_STATES = {"RUNNING"}
WAITING_STATES = {"QUEUED", "INITIALIZING", "PENDING", "RESTARTING", "FINALIZING", "INTERRUPTING", "STOPPING"}


@dataclass
class CloudConfig:
    token: str
    region: str
    s3_endpoint: str
    s3_region: str
    s3_access_key: str
    s3_secret_key: str
    bucket: str

    ENV = {
        "token": "OVH_AI_TOKEN",
        "region": "OVH_AI_REGION",
        "s3_endpoint": "OVH_S3_ENDPOINT",
        "s3_region": "OVH_S3_REGION",
        "s3_access_key": "OVH_S3_ACCESS_KEY",
        "s3_secret_key": "OVH_S3_SECRET_KEY",
        "bucket": "OVH_S3_BUCKET",
    }

    @classmethod
    def from_env(cls) -> "CloudConfig | None":
        values = {field: os.environ.get(name) for field, name in cls.ENV.items()}
        return cls(**values) if all(values.values()) else None

    @classmethod
    def missing(cls) -> list[str]:
        return [name for name in cls.ENV.values() if not os.environ.get(name)]


def cloud_not_configured_message() -> str:
    return "Esecuzione in cloud non configurata: mancano nel .env " + ", ".join(CloudConfig.missing()) + "."


class CloudBackend(ExecutionBackend):
    poll_interval_seconds = 15

    def __init__(self, config: CloudConfig, client: OvhAiClient | None = None, store: ObjectStore | None = None):
        self._config = config
        self._client = client or OvhAiClient(config.token, config.region)
        self._store = store or ObjectStore(
            config.s3_endpoint, config.s3_region, config.s3_access_key, config.s3_secret_key, config.bucket
        )
        self._datastore_ready = False
        # File in ingresso copiati dentro il bucket all'ultimo submit (non ricaricati).
        self.copied_from_bucket = 0

    # --- ExecutionBackend ---------------------------------------------------

    def submit(self, job: Job, spec: RunSpec) -> str | None:
        placement = check_cloud_feasibility(spec.model, spec.phase_type)
        if not isinstance(placement, CloudPlacement):
            raise RunRejected(placement.code, placement.message)
        runner = runner_module_for(spec.phase_type)
        if runner is None:
            raise RunRejected(JobErrorCode.no_local_runner, f"Nessun runner per la fase {spec.phase_type.value}")
        if runner == DUMMY_RUNNER:
            # Il runner finto (fasi senza runner reale, LLMA_LOCAL_RUNNER=dummy*)
            # aspetta e basta: una GPU sarebbe solo una spesa.
            placement = CloudPlacement(CLOUD_CPU_FLAVOR, 1, Feasibility(ok=True))
        timeout_seconds = self._timeout_seconds(placement, spec)
        self._ensure_datastore()

        prefix = remote_prefix(job.id)
        # Via lo stato del tentativo precedente (ripresa dopo una pausa);
        # i checkpoint restano.
        self._store.delete(prefix + STATUS_FILE)
        self._store.delete(prefix + OUTPUTS_FILE)
        # I dati in ingresso si ricaricano da zero: quelli di un tentativo
        # precedente potrebbero non corrispondere più alla spec di adesso.
        self._store.delete_prefix(prefix + "inputs/")
        remote_spec, uploaded = self._upload_inputs(replace(spec, strategy=placement.feasibility.strategy), prefix)
        self._store.upload_bytes(prefix + "code.zip", code_bundle())
        self._store.upload_bytes(prefix + SPEC_FILE, _json_bytes(spec_to_dict(remote_spec)))

        created = self._client.submit_job(self._job_spec(job, placement, timeout_seconds))
        handle = created["id"]
        local_dir = run_dir_for(job.id)
        local_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(local_dir / SPEC_FILE, spec_to_dict(remote_spec))
        write_json_atomic(
            local_dir / CLOUD_STATE_FILE,
            {"provider": "ovhcloud", "jobId": handle, "flavor": placement.flavor.id, "count": placement.count,
             "timeoutSeconds": timeout_seconds, "lastPush": 0, "uploaded": uploaded},
        )
        return handle

    def poll(self, job: Job) -> RunStatus:
        try:
            status = self._poll(job)
        except RunRejected as exc:
            if exc.code != JobErrorCode.cloud_unavailable:
                raise
            # Rete o provider momentaneamente irraggiungibili: il job su OVH
            # continua a girare, quindi non è un errore del run. Si riprova al
            # prossimo controllo; solo un'assenza lunga diventa un errore.
            return self._unreachable(job, exc)
        self._update_state(job, unreachableSince=None)
        return status

    def _unreachable(self, job: Job, exc: RunRejected) -> RunStatus:
        state = read_json(run_dir_for(job.id) / CLOUD_STATE_FILE) or {}
        since = state.get("unreachableSince") or time.time()
        self._update_state(job, unreachableSince=since)
        limit = int(os.environ.get("LLMA_CLOUD_UNREACHABLE_MINUTES", DEFAULT_UNREACHABLE_MINUTES)) * 60
        if time.time() - since >= limit:
            return _failed(job, JobErrorCode.cloud_unavailable,
                           f"OVHcloud irraggiungibile da oltre {limit // 60} minuti: {exc.message}")
        return RunStatus(state=RunState.running, progress_percent=job.progressPercent or 0)

    def _update_state(self, job: Job, **values) -> None:
        path = run_dir_for(job.id) / CLOUD_STATE_FILE
        state = read_json(path)
        if state is not None and any(state.get(k) != v for k, v in values.items()):
            write_json_atomic(path, {**state, **values})

    def _poll(self, job: Job) -> RunStatus:
        info = self._client.get_job(job.externalRunId)
        if info is None:
            return _failed(job, JobErrorCode.runner_crashed, "Il job non esiste più su OVHcloud AI Training.")
        state = (info.get("status") or {}).get("state", "")
        prefix = remote_prefix(job.id)

        if state in RUNNING_STATES:
            stuck = _stuck_push_minutes(info)
            limit = int(os.environ.get("LLMA_CLOUD_SYNC_STUCK_MINUTES", DEFAULT_SYNC_STUCK_MINUTES))
            if stuck is not None and stuck >= limit:
                return _failed(
                    job, JobErrorCode.cloud_unavailable,
                    f"La sincronizzazione del volume verso il bucket è ferma su OVHcloud da {stuck:.0f} minuti: "
                    "anche i risultati di fine job non arriverebbero. Il job viene fermato; riavvia la fase.",
                )
            if stuck is None:
                self._push_if_due(job)
            status = self._store.read_json(prefix + STATUS_FILE)
            progress = status.get("progress", job.progressPercent or 0) if status else (job.progressPercent or 0)
            return RunStatus(state=RunState.running, progress_percent=progress)
        if state in WAITING_STATES:
            return RunStatus(state=RunState.running, progress_percent=job.progressPercent or 0)

        # Job terminato: il volume è già stato copiato nel bucket.
        status = self._store.read_json(prefix + STATUS_FILE)
        if status is not None and status.get("state") == "completed" and state == "DONE":
            return RunStatus(state=RunState.completed, progress_percent=100)
        if status is not None and status.get("state") == "failed":
            message = status.get("error") or "Run fallito"
            if _error_code(status.get("code")) == JobErrorCode.dependency_missing:
                message += f"\nUltime righe del log:\n{self._log_tail(job)}"
            return _failed(job, _error_code(status.get("code")), message)
        if state == "TIMEOUT":
            minutes = round((read_json(run_dir_for(job.id) / CLOUD_STATE_FILE) or {}).get("timeoutSeconds", 0) / 60)
            return _failed(
                job, JobErrorCode.run_timeout,
                f"Il job ha superato la durata massima ({minutes} minuti) ed è stato fermato da OVHcloud.",
            )
        if state == "INTERRUPTED":
            return _failed(job, JobErrorCode.run_failed, "Il job è stato interrotto su OVHcloud AI Training.")
        detail = ((info.get("status") or {}).get("info") or {}).get("message") or state
        return _failed(
            job, JobErrorCode.runner_crashed,
            f"Il job su OVHcloud è terminato ({detail}) senza uno stato finale del runner. "
            f"Ultime righe del log:\n{self._log_tail(job)}",
        )

    def cancel(self, job: Job) -> None:
        handle = job.externalRunId or (read_json(run_dir_for(job.id) / CLOUD_STATE_FILE) or {}).get("jobId")
        if handle:
            try:
                self._client.kill_job(handle)
            except RunRejected as exc:
                if exc.code != JobErrorCode.cloud_unavailable:
                    raise
                # Es. un job in FINALIZING non si può fermare: lo chiude OVH
                # a fine copia o alla durata massima.
                print(f"Job OVH {handle} non fermato: {exc.message}", flush=True)

    def collect_outputs(self, job: Job, spec: RunSpec) -> RunOutputs:
        local_dir = run_dir_for(job.id)
        local_dir.mkdir(parents=True, exist_ok=True)
        self._store.download_prefix(remote_prefix(job.id), local_dir, skip=NOT_DOWNLOADED)
        state = read_json(local_dir / CLOUD_STATE_FILE) or {}
        outputs = _localize(read_json(local_dir / OUTPUTS_FILE) or {}, local_dir, state.get("uploaded", {}))
        # Anche il file locale con i percorsi della macchina locale, come
        # quello di un run della GPU locale.
        write_json_atomic(local_dir / OUTPUTS_FILE, outputs)
        info = self._client.get_job(job.externalRunId) or {}
        gpu_cost = gpu_cost_eur(state.get("flavor", ""), state.get("count", 1), _duration_seconds(info))
        write_json_atomic(local_dir / CLOUD_STATE_FILE, {**state, "gpuCostEur": round(gpu_cost, 4)})
        return RunOutputs(
            metrics=outputs.get("metrics", []),
            artifacts=outputs.get("artifacts", []),
            model=outputs.get("model"),
            index=outputs.get("index"),
            cost=round((outputs.get("cost") or 0) + gpu_cost, 4),
            report=outputs.get("report"),
        )

    # --- dettagli -------------------------------------------------------------

    def _ensure_datastore(self) -> None:
        if not self._datastore_ready:
            c = self._config
            self._client.ensure_s3_datastore(
                datastore_alias(), c.s3_endpoint, c.s3_region, c.s3_access_key, c.s3_secret_key
            )
            self._datastore_ready = True

    def _upload_inputs(self, spec: RunSpec, prefix: str) -> tuple[RunSpec, dict[str, str]]:
        """Carica nel bucket ciò che il runner legge dalla macchina locale.
        (spec con i percorsi riscritti verso il volume del job, percorso nel
        volume -> percorso locale originale): un runner può ripassare quei
        percorsi nei suoi risultati (es. i file di astensione ereditati) e al
        ritorno devono indicare di nuovo i file locali."""
        uploaded: dict[str, str] = {}
        for path in get_corpus_storage().local_files(spec.pipeline_id):
            self._store.upload_file(path, f"{prefix}corpus/{spec.pipeline_id}/{path.name}")
        self.copied_from_bucket = 0
        input_model = spec.input_model
        if input_model is not None:
            input_model = dict(input_model)
            if input_model.get("path"):
                _require_dir(input_model["path"], "l'adapter della fase precedente")
                self._put_dir(Path(input_model["path"]), prefix + "inputs/model/")
                uploaded[f"{MOUNT}/inputs/model"] = input_model["path"]
                input_model["path"] = f"{MOUNT}/inputs/model"
            previous = input_model.get("previousAdapter")
            if previous and previous.get("path") and Path(previous["path"]).is_dir():
                self._put_dir(Path(previous["path"]), prefix + "inputs/previous/")
                uploaded[f"{MOUNT}/inputs/previous"] = previous["path"]
                input_model["previousAdapter"] = {**previous, "path": f"{MOUNT}/inputs/previous"}
            remote_files = []
            for number, path in enumerate(input_model.get("abstentionFiles", [])):
                if Path(path).exists():
                    self._put_file(Path(path), f"{prefix}inputs/abstention/{number}.jsonl")
                    remote_files.append(f"{MOUNT}/inputs/abstention/{number}.jsonl")
                    uploaded[remote_files[-1]] = str(path)
            input_model["abstentionFiles"] = remote_files
        tools = None
        if spec.tools is not None:
            tools = []
            for number, tool in enumerate(spec.tools):
                sample = tool.get("samplePath")
                if sample and Path(sample).exists():
                    remote = f"{MOUNT}/inputs/tools/{number}/{Path(sample).name}"
                    self._put_file(Path(sample), f"{prefix}inputs/tools/{number}/{Path(sample).name}")
                    uploaded[remote] = sample
                    tool = {**tool, "samplePath": remote}
                tools.append(tool)
        input_index = spec.input_index
        if input_index is not None and input_index.get("path"):
            _require_dir(input_index["path"], "l'indice RAG")
            self._put_dir(Path(input_index["path"]), prefix + "inputs/index/")
            uploaded[f"{MOUNT}/inputs/index"] = input_index["path"]
            input_index = {**input_index, "path": f"{MOUNT}/inputs/index"}
        if self.copied_from_bucket:
            print(f"{self.copied_from_bucket} file in ingresso copiati dentro il bucket invece di ricaricarli", flush=True)
        return replace(spec, input_model=input_model, input_index=input_index, tools=tools), uploaded

    def _put_dir(self, directory: Path, prefix: str) -> None:
        source = _bucket_key(directory)
        sizes = self._store.sizes(source + "/") if source else {}
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                relative = path.relative_to(directory).as_posix()
                self._put_file(path, prefix + relative, sizes, f"{source}/{relative}" if source else None)

    def _put_file(self, path: Path, key: str, sizes: dict[str, int] | None = None, source: str | None = None) -> None:
        """Il file nel bucket: copiato dalla sua copia nel bucket se c'è, uguale
        per dimensione, altrimenti caricato dalla macchina locale."""
        if source is None:
            source = _bucket_key(path)
            sizes = self._store.sizes(source) if source else {}
        if source and (sizes or {}).get(source) == path.stat().st_size:
            self._store.copy(source, key)
            self.copied_from_bucket += 1
        else:
            self._store.upload_file(path, key)

    def _job_spec(self, job: Job, placement: CloudPlacement, timeout_seconds: int) -> dict:
        env = {name: os.environ[name] for name in FORWARDED_ENV if os.environ.get(name)}
        env.update({k: v for k, v in os.environ.items() if k.startswith(FORWARDED_ENV_PREFIXES)})
        env.update({"CORPUS_STORAGE_BACKEND": "local", "CORPUS_STORAGE_LOCAL_ROOT": f"{MOUNT}/corpus",
                    "PYTHONPATH": CODE_DIR, "PYTHONUNBUFFERED": "1", "PYTHONUSERBASE": PYTHON_USER_BASE,
                    # La home del container (/workspace) non è scrivibile:
                    # cache di Hugging Face, torch & co. in /tmp.
                    "HOME": "/tmp/llma-home", "HF_HOME": "/tmp/llma-hf", "XDG_CACHE_HOME": "/tmp/llma-cache"})
        return {
            "name": f"llma-{job.id[:8]}",
            "image": os.environ.get("LLMA_OVH_IMAGE", DEFAULT_IMAGE),
            "command": ["bash", "-c", job_command()],
            "resources": {"flavor": placement.flavor.id, "flavorCount": placement.count},
            "envVars": [{"name": k, "value": v} for k, v in sorted(env.items())],
            "volumes": [
                {
                    "mountPath": MOUNT,
                    "permission": "RW",
                    "volumeSource": {
                        "dataStore": {"alias": datastore_alias(), "container": self._config.bucket,
                                      "prefix": remote_prefix(job.id)}
                    },
                }
            ],
            "timeout": str(timeout_seconds),
            "labels": {"llma-job": job.id[:63]},
        }

    def _timeout_seconds(self, placement: CloudPlacement, spec: RunSpec) -> int:
        minutes = int(os.environ.get("LLMA_CLOUD_MAX_MINUTES", DEFAULT_MAX_MINUTES))
        budget = (spec.teacher or {}).get("budgetEur")
        price_per_minute = price_eur_per_hour(placement.flavor.id) * placement.count / 60
        if budget is not None and price_per_minute > 0:
            affordable = int(float(budget) / price_per_minute)
            if affordable < MIN_MINUTES:
                raise RunRejected(
                    JobErrorCode.backend_not_available,
                    f"Il budget della pipeline ({float(budget):.2f} €) non basta per {MIN_MINUTES} minuti di "
                    f"{placement.flavor.gpu} (~{price_per_minute * 60:.2f} €/h).",
                )
            minutes = min(minutes, affordable)
        return minutes * 60

    def _push_if_due(self, job: Job) -> None:
        state_path = run_dir_for(job.id) / CLOUD_STATE_FILE
        state = read_json(state_path) or {}
        interval = int(os.environ.get("LLMA_CLOUD_SYNC_SECONDS", DEFAULT_SYNC_SECONDS))
        if time.time() - state.get("lastPush", 0) < interval:
            return
        try:
            self._client.push_data(job.externalRunId)
        except RunRejected:
            return  # solo l'avanzamento resta indietro: si riprova al prossimo intervallo
        write_json_atomic(state_path, {**state, "lastPush": time.time()})

    def _log_tail(self, job: Job) -> str:
        """Le ultime righe del log del runner, salvato anche nella cartella
        locale del run perché resti consultabile; senza, quello del provider."""
        data = self._store.read_bytes(remote_prefix(job.id) + REMOTE_LOG)
        if data:
            local_dir = run_dir_for(job.id)
            local_dir.mkdir(parents=True, exist_ok=True)
            (local_dir / REMOTE_LOG).write_bytes(data)
        text = data.decode("utf-8", errors="replace") if data else self._client.job_log(job.externalRunId)
        return "\n".join(text.splitlines()[-LOG_TAIL_LINES:]) or "(log assente)"


def remote_prefix(job_id: str) -> str:
    return f"runs/{job_id}/"


def datastore_alias() -> str:
    return os.environ.get("LLMA_OVH_DATASTORE_ALIAS", DEFAULT_DATASTORE_ALIAS)


def price_eur_per_hour(flavor: str) -> float:
    configured = os.environ.get("LLMA_OVH_PRICE_" + flavor.upper().replace("-", "_"))
    return float(configured) if configured else DEFAULT_PRICES_EUR_PER_HOUR.get(flavor, 0.0)


def gpu_cost_eur(flavor: str, count: int, seconds: float) -> float:
    return price_eur_per_hour(flavor) * count * seconds / 3600


def job_command() -> str:
    """Lo script del container: estrae il codice, installa le dipendenze
    (se falliscono scrive uno stato finale leggibile dal backend) e lancia
    il runner, con l'output anche in runner.log nel volume."""
    failed = (
        '{"state": "failed", "code": "dependency_missing", '
        '"error": "Installazione delle dipendenze del runner non riuscita (vedi runner.log)"}'
    )
    return "\n".join(
        [
            "set -o pipefail",
            f"cd {MOUNT}",
            f"python -c \"import zipfile; zipfile.ZipFile('code.zip').extractall('{CODE_DIR}')\"",
            f"pip install --user --break-system-packages --no-cache-dir -q -r {CODE_DIR}/lib/cloud/requirements-runner.txt >> {REMOTE_LOG} 2>&1 "
            f"|| {{ echo '{failed}' > {STATUS_FILE}; exit 1; }}",
            f"python -m lib.runners {MOUNT} 2>&1 | tee -a {REMOTE_LOG}",
        ]
    )


def code_bundle() -> bytes:
    """lib/ compresso, senza cache di Python: il runner nel job usa lo
    stesso codice del worker che lo lancia."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((PROJECT_ROOT / "lib").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                archive.write(path, path.relative_to(PROJECT_ROOT).as_posix())
    return buffer.getvalue()


def purge_cloud_run(job_id: str, external_run_id: str | None) -> None:
    """Ferma il job e cancella i file del run dal bucket (pipeline cancellata)."""
    config = CloudConfig.from_env()
    if config is None:
        return
    backend = CloudBackend(config)
    try:
        backend.cancel(Job(id=job_id, externalRunId=external_run_id))
    except RunRejected:
        pass  # handle di un altro backend (es. pid locale) o job già sparito
    backend._store.delete_prefix(remote_prefix(job_id))


def _bucket_key(path: Path) -> str | None:
    """La chiave nel bucket della copia di un file o cartella della cartella
    locale dei run (runs/<job>/...: un run cloud vi ha scaricato i suoi
    risultati), None se il percorso è altrove."""
    root = run_dir_for("_").parent.resolve()
    try:
        relative = path.resolve().relative_to(root)
    except ValueError:
        return None
    return remote_prefix(relative.parts[0]) + "/".join(relative.parts[1:]) if len(relative.parts) > 1 else None


def _localize(value, local_dir: Path, uploaded: dict[str, str]):
    """I percorsi del volume del job (MOUNT/...) riscritti verso la macchina
    locale: i file caricati da qui tornano al loro percorso originale, quelli
    prodotti dal job alla cartella locale del run, dove li ha scaricati
    collect_outputs."""
    if isinstance(value, dict):
        return {k: _localize(v, local_dir, uploaded) for k, v in value.items()}
    if isinstance(value, list):
        return [_localize(v, local_dir, uploaded) for v in value]
    if isinstance(value, str) and value in uploaded:
        return uploaded[value]
    if isinstance(value, str) and value.startswith(MOUNT + "/"):
        return str(local_dir / value[len(MOUNT) + 1 :])
    return value


def _require_dir(path: str, what: str) -> None:
    if not Path(path).is_dir():
        raise RunRejected(
            JobErrorCode.run_failed, f"Non trovo {what} in {path}: la fase che lo ha prodotto va rieseguita."
        )


def _stuck_push_minutes(info: dict) -> float | None:
    """Da quanti minuti è in corso l'ultima sincronizzazione verso il bucket
    (None se non ce n'è una in corso)."""
    pushes = [
        d for d in (info.get("status") or {}).get("dataSync") or []
        if (d.get("spec") or {}).get("direction") == "push"
    ]
    if not pushes:
        return None
    last = max(pushes, key=lambda d: d.get("createdAt") or "")
    if ((last.get("status") or {}).get("state") or "") in SYNC_FINISHED_STATES:
        return None
    try:
        created = datetime.fromisoformat(str(last["createdAt"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return None
    return (datetime.now(timezone.utc) - created).total_seconds() / 60


def _duration_seconds(info: dict) -> float:
    try:
        return float((info.get("status") or {}).get("duration") or 0)
    except (TypeError, ValueError):
        return 0.0


def _failed(job: Job, code: JobErrorCode, message: str) -> RunStatus:
    return RunStatus(state=RunState.failed, progress_percent=job.progressPercent or 0, error=message, error_code=code)


def _error_code(value) -> JobErrorCode:
    try:
        return JobErrorCode(value)
    except ValueError:
        return JobErrorCode.run_failed


def _json_bytes(data: dict) -> bytes:
    return json.dumps(data).encode("utf-8")
