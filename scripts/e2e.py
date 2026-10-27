"""
    Prova end-to-end delle fasi su GPU vera, senza FastAPI né Celery: lo
    stesso codice del worker (lib.execution.advance_job) su una pipeline in
    memoria, con il backend cloud (OVHcloud AI Training) o con la GPU locale.
    Serve come prova di regressione dopo modifiche a runner, prompt o backend.

    Fasi (--phases, nell'ordine della pipeline): D distillazione, F fine-tuning,
    R RAG, T tool use, E valutazione, G guardrail, P deployment (pacchetto Docker). Ogni
    fase parte dal modello e dall'indice prodotti dalle precedenti, come nella
    pipeline. Con --tools la pipeline ha gli strumenti di catalogo indicati.

    Esempi (dalla cartella llma-be):
        python scripts/e2e.py --corpus docs/corpus-esteso/corpus --profile docs/corpus-esteso/profilo.json \\
            --phases D,F,R,E --prefix est
        python scripts/e2e.py --corpus docs/corpus-esteso/corpus --profile docs/corpus-esteso/profilo.json \\
            --phases R,T,E --tools cerca_documenti,query_sql,email,calcolo --prefix tools \\
            --tool-benchmark data/e2e/tools-old/tools-E/tool_benchmark.jsonl

    Requisiti: .env con la chiave del teacher (--teacher-key-env, di default
    MISTRAL_API_KEY) e TEACHER_API_KEY_ENCRYPTION_KEY; per il cloud le
    variabili OVH_* (vedi la documentazione tecnica, sezione 9). Costi
    indicativi su OVHcloud con Qwen 7B: catena D,F,R,E 3-5 €; R,T,E 5-6 €.
    Le cartelle dei run restano in data/e2e/<prefisso> (esclusa da git); con
    --resume le fasi già completate si riusano.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = {
    "D": ("distillation", "distillation", 0),
    "F": ("fine_tuning", "finetune_lora", 1),
    "R": ("rag", "rag", 2),
    "T": ("tool_use", "tool_use", 4),
    "E": ("evaluation", "evaluation", 5),
    "G": ("guardrails", "guardrails", 6),
    "P": ("deployment", "deployment", 8),
}
# Configurazioni di prova degli strumenti di catalogo (il corpus esteso ha ordini e clienti).
TOOL_CONFIGS = {
    "cerca_documenti": {},
    "query_sql": {"allowed_tables": ["ordini", "clienti"], "dialect": "postgresql"},
    "email": {"mode": "invio", "allowed_domains": ["nordicacomponenti.it"]},
    "richiesta_http": {"allowed_domains": ["api.example.com"], "allowed_methods": ["GET"]},
    "calcolo": {},
}
LOG_PREFIXES = ("Tipi di domanda", "Piano:", "Teacher:", "Iperparametri", "Per categoria", "Benchmark", "Giudice:",
                "Guadagno", "Attenzione", "Strumenti", "Esempi", "Ripasso", "Database di prova", "Casi con",
                "Sonde", "Categoria", "Guardrail")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prova end-to-end delle fasi della pipeline su GPU vera")
    parser.add_argument("--corpus", required=True, help="cartella con documenti, casi JSONL e benchmark")
    parser.add_argument("--profile", required=True, help="JSON del profilo del compito")
    parser.add_argument("--phases", default="D,F,R,E", help="fasi da eseguire, es. D,F,R,E oppure R,T,E")
    parser.add_argument("--prefix", required=True, help="nome della prova: cartelle e job si chiamano <prefisso>-<fase>")
    parser.add_argument("--location", choices=["cloud", "local", "simulated"], default="cloud",
                        help="simulated: backend simulato, gratis e senza GPU, per provare lo script")
    parser.add_argument("--student", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--student-params", type=float, default=7.6, help="miliardi di parametri dello student")
    parser.add_argument("--teacher", default="Mistral Large", help="nome del teacher come nella pipeline")
    parser.add_argument("--teacher-key-env", default="MISTRAL_API_KEY", help="variabile di .env con la chiave")
    parser.add_argument("--budget", type=float, default=4.0, help="budget del teacher della pipeline, in euro")
    parser.add_argument("--tools", default="", help="strumenti di catalogo, es. cerca_documenti,query_sql,email,calcolo")
    parser.add_argument("--tool-benchmark", help="tool_benchmark.jsonl di una prova precedente, da riusare")
    parser.add_argument("--config", default="{}", help='JSON con parametri per fase, es. {"tool_use": {"teacher_budget_eur": 4}}')
    parser.add_argument("--resume", action="store_true", help="riusa le fasi già completate della stessa prova")
    args = parser.parse_args()

    runs = ROOT / "data" / "e2e" / args.prefix
    corpus = ROOT / "data" / "e2e" / f"{args.prefix}-corpus"
    os.environ.update(LLMA_EXECUTION_MODE="simulated" if args.location == "simulated" else "real",
                      LLMA_LOCAL_RUNNER="off", LLMA_RUNS_DIR=str(runs),
                      CORPUS_STORAGE_LOCAL_ROOT=str(corpus), LLMA_CLOUD_SYNC_SECONDS="60")
    if not args.resume:
        shutil.rmtree(runs, ignore_errors=True)
    shutil.rmtree(corpus, ignore_errors=True)
    (corpus / "p").mkdir(parents=True)
    for file in Path(args.corpus).iterdir():
        if file.is_file():
            shutil.copy(file, corpus / "p" / file.name)
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)

    from dotenv import dotenv_values

    from lib.backends import get_backend
    from lib.crypto import encrypt_secret
    from lib.model_catalog import StudentModel, model_snapshot
    from lib.models import ComputeLocation, DeploymentFormat, Pipeline
    from lib.task_profile import TaskProfile
    from lib.tools.catalog import build_from_catalog

    key = dotenv_values(".env").get(args.teacher_key_env)
    if not key:
        sys.exit(f"Manca {args.teacher_key_env} in .env")
    profile = TaskProfile.model_validate(json.loads(Path(args.profile).read_text(encoding="utf-8"))).model_dump()
    student = StudentModel(args.student, args.student, args.student_params)
    pipeline = Pipeline(id="p", agentModel=student.id, agentModelInfo=model_snapshot(student, license="apache-2.0", gated=False),
                        teacherModel=args.teacher, teacherApiKeyEncrypted=encrypt_secret(key), budget=args.budget,
                        description=profile["purpose"], taskProfile=profile)
    tools = [{**build_from_catalog(name, TOOL_CONFIGS[name]).model_dump(), "id": f"t{i}", "version": 1, "samplePath": None}
             for i, name in enumerate(n for n in args.tools.split(",") if n)]
    if args.tool_benchmark:
        rows = [json.loads(l) for l in Path(args.tool_benchmark).read_text(encoding="utf-8").splitlines() if l.strip()]
        per_tool = json.loads(args.config).get("evaluation", {}).get("tool_benchmark_per_tool", 10)
        pipeline.toolBenchmark = {"tools": sorted(t["name"] for t in tools), "perTool": per_tool, "scenarios": rows}

    location = ComputeLocation.local if args.location == "simulated" else ComputeLocation(args.location)
    runner = Runner(runs, args.prefix, pipeline, get_backend(location), args.resume, location)
    overrides = json.loads(args.config)
    model = index = None
    for code in args.phases.split(","):
        phase_type, plugin, index_no = PHASES[code]
        result = runner.run(code, phase_type, plugin, index_no, overrides.get(phase_type, {}), model, index,
                            tools or None, DeploymentFormat.docker_container if code == "P" else None)
        produced = result.get("model")
        if produced:
            # baseOnly: la Valutazione ha scelto il modello base, le fasi dopo ripartono da lì.
            model = None if produced.get("baseOnly") else produced
        index = result.get("index") or index
    print(f"\nCOSTO TOTALE: {runner.total:.2f} €")


class Runner:
    def __init__(self, runs: Path, prefix: str, pipeline, backend, resume: bool, location):
        self.runs, self.prefix, self.pipeline, self.backend = runs, prefix, pipeline, backend
        self.resume, self.location, self.total = resume, location, 0.0

    def run(self, code, phase_type, plugin, index_no, overrides, input_model, input_index, tools, deployment_format):
        from lib.execution import advance_job
        from lib.models import ComputeLocation, Job, JobStatus, PipelinePhase, PipelinePhaseStatus, PipelinePhaseType, PluginType
        from lib.pipelines import DEFAULT_PHASE_CONFIG
        from lib.plugins import get_plugin

        job_dir = self.runs / f"{self.prefix}-{code}"
        if self.resume and (job_dir / "outputs.json").exists() and \
                json.loads((job_dir / "status.json").read_text()).get("state") == "completed":
            print(f"== {code}: già fatta, riuso", flush=True)
            return json.loads((job_dir / "outputs.json").read_text())
        kind = PipelinePhaseType(phase_type)
        phase = PipelinePhase(id=code, pipeline="p", index=index_no, phaseType=kind, status=PipelinePhaseStatus.in_progress,
                              phaseConfig={**DEFAULT_PHASE_CONFIG.get(kind, {}), **overrides},
                              deploymentFormat=deployment_format)
        job = Job(id=f"{self.prefix}-{code}", name=code, status=JobStatus.waiting, pluginType=PluginType(plugin),
                  pipeline="p", phaseIndex=index_no, location=self.location)
        start = time.time()
        try:
            while job.status in (JobStatus.waiting, JobStatus.ready, JobStatus.in_progress) and time.time() - start < 4 * 3600:
                advance_job(job, phase, self.pipeline, get_plugin(job.pluginType), self.backend, input_model, input_index, tools)
                time.sleep(15 if self.location == ComputeLocation.cloud else 1)
        finally:
            if job.status in (JobStatus.ready, JobStatus.in_progress):
                self.backend.cancel(job)
        self.total += phase.cloudCostIncurred or 0
        print(f"== {code} {phase_type}: {job.status.value} in {time.time() - start:.0f}s | costo fase "
              f"{phase.cloudCostIncurred} € | {job.errorCode} {job.errorMessage or ''}", flush=True)
        for metric in phase.metrics or []:
            print(f"   {metric['type']}: {metric['value']} ({metric['thresholdStatus']})", flush=True)
        log = job_dir / "runner.log"
        if log.exists():
            for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith(LOG_PREFIXES):
                    print("   " + line[:600], flush=True)
        if job.status != JobStatus.completed:
            sys.exit(1)
        return {"model": phase.outputModel, "index": phase.outputIndex}


if __name__ == "__main__":
    main()
