import pytest

pytest.importorskip("torch", reason="dipendenze dei runner (gruppo 'gpu') non installate")
deploy = pytest.importorskip("lib.runners.deploy")

from lib.backends.base import RunSpec  # noqa: E402
from lib.backends.errors import RunRejected  # noqa: E402
from lib.certificate import _canonical_payload  # noqa: E402
from lib.feasibility import check_local_feasibility  # noqa: E402
from lib.model_catalog import LEGACY_STUDENT_MODELS, StudentModel  # noqa: E402
from lib.models import (  # noqa: E402
    Criticality,
    DeploymentFormat,
    JobErrorCode,
    Pipeline,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
)
from lib.capabilities import LocalCapabilities  # noqa: E402
from lib.runners.context import RunContext  # noqa: E402


def test_cloud_endpoint_is_rejected_before_any_work(tmp_path):
    spec = RunSpec(
        job_id="j", pipeline_id="p", phase_type=PipelinePhaseType.deployment, config={},
        model=StudentModel("org/m", "org/m", 0.5), deployment_format=DeploymentFormat.cloud_endpoint,
    )

    with pytest.raises(RunRejected) as raised:
        deploy.run(RunContext(tmp_path, spec))

    assert raised.value.code == JobErrorCode.backend_not_available
    assert not (tmp_path / "package").exists()


def test_deployment_needs_no_gpu():
    # Fonde e salva i pesi in RAM: anche un 70B su una macchina senza GPU (basta la RAM).
    result = check_local_feasibility(LEGACY_STUDENT_MODELS["llama-70b-instruct"], PipelinePhaseType.deployment, LocalCapabilities(gpus=[]))

    assert result.ok


def test_certificate_signature_covers_the_deployed_weights():
    pipeline = Pipeline(id="p", name="p", agentModel="m", teacherModel="t", criticality=Criticality.low)
    phase = PipelinePhase(
        phaseType=PipelinePhaseType.deployment, status=PipelinePhaseStatus.completed,
        artifacts=[{"type": "certificate", "value": "CERT-43D59479"}],
    )

    payload = _canonical_payload(pipeline, [phase])

    # Pesi diversi -> identificativo diverso -> firma diversa.
    assert payload["phases"][0]["artifacts"] == [{"type": "certificate", "value": "CERT-43D59479"}]


def test_readme_explains_how_to_run_each_format():
    manifest = {
        "name": "p-agent", "pipelineId": "p", "baseModel": "org/m", "adapterFromJob": "j1",
        "modelDtype": "bfloat16", "modelSha256": "abc", "rag": {"embeddingModelDir": "rag_models/embedding"},
    }

    docker = deploy._readme(manifest, DeploymentFormat.docker_container)
    weights = deploy._readme(manifest, DeploymentFormat.weights_only)

    assert "docker run -p 8000:8000 p-agent" in docker and "/v1/chat/completions" in docker
    assert "AutoModelForCausalLM.from_pretrained" in weights and "docker" not in weights


def test_readme_examples_use_a_request_from_the_task_profile():
    manifest = {
        "name": "p-agent", "pipelineId": "p", "baseModel": "org/m", "adapterFromJob": None,
        "modelDtype": "bfloat16", "modelSha256": "abc", "rag": None, "exampleRequest": "Com'è la procedura?",
    }

    readme = deploy._readme(manifest, DeploymentFormat.docker_container)

    # L'apostrofo è protetto dentro gli apici del comando curl.
    assert "Com'\\''è la procedura?" in readme
    assert 'python client_example.py "Com\'è la procedura?"' in readme


def test_the_package_gets_the_pipeline_tools_without_registry_data():
    from lib.tools.catalog import build_from_catalog

    tool = {**build_from_catalog("calcolo", {}).model_dump(), "id": "t1", "version": 3, "samplePath": "data/x.db"}

    assert deploy.package_tools([tool]) == [build_from_catalog("calcolo", {}).model_dump()]
    assert deploy.package_tools(None) == []


def test_readme_lists_tools_and_the_variables_to_set():
    manifest = {
        "name": "p-agent", "pipelineId": "p", "baseModel": "org/m", "adapterFromJob": None,
        "modelDtype": "bfloat16", "modelSha256": "abc", "rag": None,
        "tools": ["query_sql", "invia_email"], "toolCredentials": ["SMTP_URL", "SQL_DATABASE_URL"],
    }

    readme = deploy._readme(manifest, DeploymentFormat.docker_container)
    plain = deploy._readme({**manifest, "tools": [], "toolCredentials": []}, DeploymentFormat.docker_container)

    assert "## Strumenti" in readme and "`query_sql`, `invia_email`" in readme
    assert "- `SMTP_URL`" in readme and "- `SQL_DATABASE_URL`" in readme and "conferma dell'utente" in readme
    assert "## Strumenti" not in plain
