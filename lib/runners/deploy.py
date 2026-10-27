"""
    Runner della fase Deployment: produce il modello finale e il pacchetto
    per usarlo fuori dalla pipeline.

    - Modello: l'adapter LoRA dell'ultima fase di addestramento (se c'è) viene
      fuso nel modello student, salvato in 16 bit (bfloat16) nel formato
      standard di Hugging Face: un modello unico, senza dipendenza da peft.
      Nessuna quantizzazione (verrà con l'export GGUF).
    - Formato "weights_only": il modello e un README.
    - Formato "docker_container": in più l'indice RAG con i suoi modelli di
      embedding e reranking, il server con API compatibile OpenAI
      (lib/deploy_package/server.py) e il Dockerfile. Se la pipeline ha
      strumenti, anche tools.json e i moduli che li eseguono
      (lib/deploy_package/agent_tools.py e gli altri moduli di RUNTIME_MODULES); il
      manifest elenca le variabili d'ambiente con le credenziali, mai i
      valori. L'immagine si
      costruisce solo con LLMA_DEPLOY_BUILD_IMAGE=1 e Docker installato:
      con torch pesa diversi GB.
    - Formato "cloud_endpoint": non disponibile finché non c'è un backend cloud.
    - Fondere e salvare non richiede GPU: basta la RAM per il modello.
"""
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from lib.backends.errors import RunRejected
from lib.deploy_package import copy_runtime
from lib.models import ArtifactType, DeploymentFormat, JobErrorCode
from lib.runners.context import RunContext
from lib.runners.rag_prompt import CONTEXT_INSTRUCTION
from lib.runners.hf_download import download_model

PACKAGE_TEMPLATE = Path(__file__).resolve().parents[1] / "deploy_package"
TOOL_FIELDS = ("name", "description", "parameters", "result", "effect", "executor", "credentials", "source")
PACKAGE_VERSION = "1"
# Domanda degli esempi del README quando il profilo del compito non ne ha.
DEFAULT_EXAMPLE_REQUEST = "Che cosa puoi fare per me?"
DOCKER_BUILD_TIMEOUT_SECONDS = 3600


def run(ctx: RunContext) -> None:
    spec = ctx.spec
    deployment_format = spec.deployment_format or DeploymentFormat.weights_only
    if deployment_format == DeploymentFormat.cloud_endpoint:
        raise RunRejected(
            JobErrorCode.backend_not_available,
            "L'endpoint cloud non è ancora disponibile: scegli Container Docker o Solo pesi.",
        )

    package = ctx.run_dir / "package"
    # Una ripresa dopo la pausa ricomincia da capo: il pacchetto si
    # costruisce in pochi minuti e un salvataggio interrotto non è affidabile.
    shutil.rmtree(package, ignore_errors=True)
    package.mkdir(parents=True)

    ctx.report_progress(5, f"caricamento di {spec.model.hf_repo}")
    model_dir = package / "model"
    adapter = spec.input_model
    merge_model(spec.model.hf_repo, adapter, model_dir, lambda share, message: ctx.report_progress(5 + 45 * share, message))
    model_files = sorted(model_dir.glob("*.safetensors"))
    model_sha256 = _sha256_files(model_files)
    model_mb = sum(f.stat().st_size for f in model_files) / 1024**2

    rag, tools = None, []
    if deployment_format == DeploymentFormat.docker_container:
        rag = _add_rag(package, spec.input_index, lambda share, message: ctx.report_progress(55 + 30 * share, message))
        for name in ("server.py", "requirements.txt", "Dockerfile", "client_example.py"):
            shutil.copyfile(PACKAGE_TEMPLATE / name, package / name)
        copy_runtime(package)
        tools = package_tools(spec.tools)
        if tools:
            (package / "tools.json").write_text(json.dumps(tools, indent=2, ensure_ascii=False), encoding="utf-8")
        if spec.guardrails:
            (package / "guardrails.json").write_text(json.dumps(spec.guardrails, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")

    name = f"{spec.pipeline_id}-agent"
    manifest = {
        "name": name,
        "version": PACKAGE_VERSION,
        "pipelineId": spec.pipeline_id,
        "format": deployment_format.value,
        "baseModel": spec.model.hf_repo,
        "adapterFromJob": adapter["jobId"] if adapter else None,
        "modelSha256": model_sha256,
        "modelDtype": "bfloat16",
        "rag": rag,
        "contextInstruction": CONTEXT_INSTRUCTION,
        # Strumenti eseguiti dal server e variabili d'ambiente da impostare (solo i nomi).
        "tools": [t["name"] for t in tools],
        "toolCredentials": sorted({env for t in tools for env in t.get("credentials") or []}),
        # Comportamento dei guardrail nel pacchetto (None = nessuna fase Guardrail).
        "guardrails": (spec.guardrails or {}).get("violationBehavior") if deployment_format == DeploymentFormat.docker_container else None,
        # La prima richiesta d'esempio del profilo del compito, per gli esempi del README.
        "exampleRequest": next(iter((spec.task_profile or {}).get("exampleRequests") or []), DEFAULT_EXAMPLE_REQUEST),
        "createdAt": datetime.now(timezone.utc).isoformat(),
    }
    (package / "deployment.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (package / "README.md").write_text(_readme(manifest, deployment_format), encoding="utf-8")

    package_value = str(package.resolve())
    if deployment_format == DeploymentFormat.docker_container and os.environ.get("LLMA_DEPLOY_BUILD_IMAGE") == "1":
        ctx.report_progress(88, "costruzione dell'immagine Docker")
        package_value = build_image(package, f"llma/{name}:{model_sha256[:12]}")

    ctx.report_progress(97, "registrazione degli artefatti")
    ctx.set_outputs(
        artifacts=[
            {
                "type": ArtifactType.merged_model.value,
                "value": f"{model_dir.resolve()} ({model_mb:.0f} MB, bfloat16"
                + (", adapter fuso)" if adapter else ", modello base)"),
            },
            {"type": ArtifactType.package.value, "value": package_value},
            # Identificativo del certificato legato ai pesi: cambia se cambia il modello.
            {"type": ArtifactType.certificate.value, "value": f"CERT-{model_sha256[:8].upper()}"},
        ]
    )


def package_tools(tools: list[dict] | None) -> list[dict]:
    """Gli strumenti della pipeline nel formato ToolSpec, senza i dati del
    registro (id, versione, database d'esempio)."""
    return [{k: t[k] for k in TOOL_FIELDS if k in t} for t in tools or []]


def merge_model(base_repo: str, adapter: dict | None, output_dir: Path, progress) -> None:
    """Il modello finale in output_dir: base + adapter fuso (in float32 per
    non perdere precisione nella somma), salvato in bfloat16."""
    base_dir = download_model(base_repo)
    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    tokenizer_source = base_dir
    if adapter is not None:
        adapter_path = Path(adapter["path"])
        if not adapter_path.is_dir():
            raise RunRejected(
                JobErrorCode.run_failed,
                f"Adapter dell'ultima fase di addestramento non trovato in {adapter_path}: riesegui quella fase.",
            )
        if adapter.get("baseModel") != base_repo:
            raise RunRejected(
                JobErrorCode.run_failed,
                f"L'adapter è stato addestrato su {adapter.get('baseModel')}, non su {base_repo}.",
            )
        progress(0.3, "fusione dell'adapter nel modello")
        model = PeftModel.from_pretrained(model, str(adapter_path)).merge_and_unload()
        tokenizer_source = adapter_path  # ha anche il chat template salvato con l'adapter
    progress(0.7, "salvataggio del modello finale")
    model.to(torch.bfloat16).save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(tokenizer_source).save_pretrained(output_dir)


def _add_rag(package: Path, index: dict | None, progress) -> dict | None:
    """Indice e modelli di embedding/reranking dentro il pacchetto, così il
    server funziona anche senza rete. None se la pipeline non ha un indice."""
    if index is None:
        return None
    index_dir = Path(index["path"])
    if not index_dir.is_dir():
        raise RunRejected(
            JobErrorCode.run_failed, f"Indice RAG non trovato in {index_dir}: riesegui la fase RAG."
        )
    shutil.copytree(index_dir, package / "rag")
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    progress(0.2, "copia del modello di embedding")
    rag = {"embeddingModelDir": _copy_model(manifest["embeddingModel"], package / "rag_models" / "embedding")}
    if manifest.get("reranking") and manifest.get("rerankerModel"):
        progress(0.6, "copia del modello di reranking")
        rag["rerankerModelDir"] = _copy_model(manifest["rerankerModel"], package / "rag_models" / "reranker")
    return rag


def _copy_model(repo: str, destination: Path) -> str:
    # copytree segue i link della cache HF: nel pacchetto finiscono i file veri.
    shutil.copytree(download_model(repo), destination)
    return destination.relative_to(destination.parents[1]).as_posix()


def build_image(package: Path, tag: str) -> str:
    if shutil.which("docker") is None:
        raise RunRejected(
            JobErrorCode.dependency_missing,
            "Docker non è installato sulla macchina del worker: togli LLMA_DEPLOY_BUILD_IMAGE o installa Docker.",
        )
    result = subprocess.run(
        ["docker", "build", "-t", tag, str(package)],
        capture_output=True,
        text=True,
        timeout=DOCKER_BUILD_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        tail = "\n".join((result.stderr or result.stdout).strip().splitlines()[-15:])
        raise RunRejected(JobErrorCode.run_failed, f"Build dell'immagine Docker fallita:\n{tail}")
    return tag


def _sha256_files(files: list[Path]) -> str:
    digest = hashlib.sha256()
    for file in files:
        with open(file, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _readme(manifest: dict, deployment_format: DeploymentFormat) -> str:
    example = manifest.get("exampleRequest") or DEFAULT_EXAMPLE_REQUEST
    request = json.dumps({"messages": [{"role": "user", "content": example}]}, ensure_ascii=False).replace("'", "'\\''")
    lines = [
        f"# {manifest['name']}",
        "",
        f"Modello prodotto dalla pipeline `{manifest['pipelineId']}` di LLM Accademy.",
        "",
        f"- Modello base: `{manifest['baseModel']}`",
        f"- Adapter fuso: {'dal job `' + manifest['adapterFromJob'] + '`' if manifest['adapterFromJob'] else 'nessuno'}",
        f"- Pesi: `model/` (safetensors, {manifest['modelDtype']}), sha256 `{manifest['modelSha256']}`",
        f"- Recupero dal corpus (RAG): {'incluso' if manifest['rag'] else 'non incluso'}",
        "",
    ]
    if deployment_format == DeploymentFormat.weights_only:
        lines += [
            "## Uso",
            "",
            "```python",
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            'tokenizer = AutoTokenizer.from_pretrained("model")',
            'model = AutoModelForCausalLM.from_pretrained("model")',
            "```",
            "",
            "Compatibile anche con vLLM e Text Generation Inference.",
        ]
    else:
        lines += [
            "## Avvio diretto",
            "",
            "```",
            "pip install -r requirements.txt",
            "uvicorn server:app --host 0.0.0.0 --port 8000",
            "```",
            "",
            "## Avvio con Docker",
            "",
            "```",
            f"docker build -t {manifest['name']} .",
            f"docker run -p 8000:8000 {manifest['name']}",
            "```",
            "",
            "## Interrogazione (API compatibile OpenAI)",
            "",
            "```",
            "curl http://localhost:8000/v1/chat/completions -H \"Content-Type: application/json\" \\",
            f"  -d '{request}'",
            "```",
            "",
            "Con l'SDK ufficiale OpenAI (`pip install openai`), domanda singola o conversazione interattiva:",
            "",
            "```",
            "python client_example.py " + json.dumps(example, ensure_ascii=False),
            "python client_example.py --url http://localhost:8000/v1",
            "```",
        ]
        if manifest.get("tools"):
            lines += _tools_readme(manifest)
    return "\n".join(lines) + "\n"


def _tools_readme(manifest: dict) -> list[str]:
    credentials = manifest.get("toolCredentials") or []
    return [
        "",
        "## Strumenti",
        "",
        "L'agente usa questi strumenti, eseguiti dal server: " + ", ".join(f"`{t}`" for t in manifest["tools"]) + ".",
        "",
        *(["Variabili d'ambiente da impostare (credenziali e indirizzi; `GET /health` elenca quelle mancanti):", "",
           *[f"- `{env}`" for env in credentials], ""] if credentials else []),
        "- Database (`query_sql`): URL SQLAlchemy, es. `postgresql+psycopg://utente:password@host/db`; installare il "
        "driver (`psycopg`, `pymysql`) e usare un utente con soli permessi di lettura.",
        "- E-mail in invio: `smtps://utente:password@host:465` o `smtp://...:587`, mittente in `?from=`.",
        "- Altri agenti: l'indirizzo della loro API, es. `http://agente:8000/v1`.",
        "",
        "Un'azione che modifica dati o non si annulla parte solo dopo la conferma dell'utente, anche se il modello "
        "non la chiede; la stessa azione non si ripete entro 10 minuti. Ogni chiamata è registrata in "
        "`traces/chiamate-<giorno>.jsonl` (cartella cambiabile con `LLMA_TRACE_DIR`, `LLMA_TRACE=0` per spegnere). "
        "La risposta riporta le chiamate eseguite nel campo `tool_trace`; gli strumenti passati dal client nel campo "
        "`tools` tornano al client come `tool_calls`.",
    ]
