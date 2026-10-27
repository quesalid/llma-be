"""
    Protocollo su file tra LocalGpuBackend (nel worker Celery) e il processo
    runner che esegue davvero il lavoro. Ogni run ha una cartella propria
    (data/runs/<job_id>/) con:
    - spec.json     scritto dal backend: la RunSpec da eseguire;
    - status.json   scritto dal runner: {state, progress, message, error, code};
    - outputs.json  scritto dal runner a fine run: {metrics, artifacts};
    - runner.log    stdout/stderr del runner;
    - checkpoints/  a disposizione del runner per riprendere dopo una pausa.
    Solo il worker scrive sul DB: il runner comunica esclusivamente da qui.
"""
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from lib.backends.base import RunSpec
from lib.model_catalog import StudentModel
from lib.models import DeploymentFormat, PipelinePhaseType

SPEC_FILE = "spec.json"
STATUS_FILE = "status.json"
OUTPUTS_FILE = "outputs.json"
LOG_FILE = "runner.log"
CHECKPOINTS_DIR = "checkpoints"

_REPLACE_ATTEMPTS = 10


def write_json_atomic(path: Path, data: dict) -> None:
    # Scrittura su file temporaneo + rename, così chi legge non vede mai un
    # JSON a metà. Su Windows os.replace fallisce se in quell'istante il file
    # di destinazione è aperto in lettura dall'altro processo: si riprova.
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.05)


def read_json(path: Path) -> dict | None:
    """None se il file non esiste (ancora) o non è leggibile in questo
    istante: chi legge riprova al tick successivo."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, PermissionError, json.JSONDecodeError):
        return None


def spec_to_dict(spec: RunSpec) -> dict:
    return asdict(spec)


def spec_from_dict(data: dict) -> RunSpec:
    return RunSpec(
        job_id=data["job_id"],
        pipeline_id=data["pipeline_id"],
        phase_type=PipelinePhaseType(data["phase_type"]),
        config=data["config"],
        model=StudentModel(**data["model"]),
        deployment_format=DeploymentFormat(data["deployment_format"]) if data.get("deployment_format") else None,
        strategy=data.get("strategy"),
        input_model=data.get("input_model"),
        input_index=data.get("input_index"),
        teacher=data.get("teacher"),
        task_profile=data.get("task_profile"),
        tools=data.get("tools"),
        tool_benchmark=data.get("tool_benchmark"),
        guardrails=data.get("guardrails"),
    )
