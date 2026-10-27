import enum
from datetime import datetime, timezone

from sqlalchemy import JSON, Enum, ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from lib.db import Base

class PipelinePhaseStatus(str, enum.Enum):
    invalidated = "invalidated"
    in_progress = "in_progress"
    errored = "errored"
    todo = "todo"
    completed = "completed"
    in_review_queue = "in_review_queue"
    gate_passed = "gate_passed"
    to_rerun = "to_rerun"
    skipped = "skipped"
    cancelled = "cancelled"
    paused = "paused"


class PipelinePhaseType(str, enum.Enum):
    distillation = "distillation"
    fine_tuning = "fine_tuning"
    rag = "rag"
    rlhf_dpo = "rlhf_dpo"
    tool_use = "tool_use"
    evaluation = "evaluation"
    guardrails = "guardrails"
    population = "population"
    deployment = "deployment"
    # Analisi preliminare (indice -1, fuori dalle 9 fasi): prova rapida dei
    # modelli student candidati prima della distillazione (lib.student_trial).
    student_trial = "student_trial"


# Le fasi di ogni pipeline, nell'ordine: l'indice di una fase è la sua
# posizione qui. student_trial non ne fa parte.
PIPELINE_PHASES = tuple(t for t in PipelinePhaseType if t != PipelinePhaseType.student_trial)
STUDENT_TRIAL_PHASE_INDEX = -1


class MergeStatus(str, enum.Enum):
    pending = "pending"
    completed = "completed"


class ModelClass(Base):
    __tablename__ = "model_classes"

    id: Mapped[str] = mapped_column(primary_key=True)
    recommendedSize: Mapped[int]
    size: Mapped[int]
    mergeStatus: Mapped[MergeStatus] = mapped_column(Enum(MergeStatus))


class ClassMemberStatus(str, enum.Enum):
    in_progress = "in_progress"
    completed = "completed"
    errored = "errored"


class ClassMember(Base):
    __tablename__ = "class_members"

    id: Mapped[str] = mapped_column(primary_key=True)
    modelClass: Mapped[str] = mapped_column(ForeignKey("model_classes.id"))
    index: Mapped[int]  # "Variante 1", "Variante 2", ... — 1-based
    status: Mapped[ClassMemberStatus] = mapped_column(Enum(ClassMemberStatus))
    currentPhaseIndex: Mapped[int]  # 1 (fine_tuning) .. 6 (guardrails)
    attempts: Mapped[int] = mapped_column(default=1)
    # Costo cloud accumulato per questo membro (EUR). Resta valorizzato anche se
    # il membro viene eliminato dalla classe — serve per il riepilogo finale.
    costIncurred: Mapped[float] = mapped_column(default=0.0)
    # true se l'utente lo ha eliminato dalla classe. Non lo rimuoviamo dalla
    # tabella: ci serve conservarne il costo storico nel riepilogo di fine fase.
    discarded: Mapped[bool] = mapped_column(default=False)


class Criticality(str, enum.Enum):
    low = "low"
    medium = "medium"
    high = "high"


# Livello del modello student scelto nel wizard ("Veloce/Bilanciato/Massima
# qualità"): i modelli concreti di ciascun livello vengono dal catalogo
# sincronizzato con Hugging Face (StudentModelEntry, lib.student_models).
class AgentModelTier(str, enum.Enum):
    fast = "fast"
    balanced = "balanced"
    max_quality = "max_quality"


class StudentModelEntry(Base):
    """Un modello student utilizzabile, come trovato all'ultima
    sincronizzazione con Hugging Face (lib.student_models). La tabella viene
    riscritta a ogni sincronizzazione: le pipeline non vi fanno riferimento
    ma conservano una propria copia dei dati (Pipeline.agentModelInfo)."""

    __tablename__ = "student_models"

    id: Mapped[str] = mapped_column(primary_key=True)  # repo HF, es. "microsoft/Phi-3.5-mini-instruct"
    tier: Mapped[AgentModelTier] = mapped_column(Enum(AgentModelTier))
    paramsBillion: Mapped[float]
    license: Mapped[str | None] = mapped_column(default=None)
    gated: Mapped[bool] = mapped_column(default=False)
    downloads: Mapped[int] = mapped_column(default=0)
    lastModified: Mapped[datetime | None] = mapped_column(default=None)
    syncedAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))


class Pipeline(Base):
    __tablename__ = "pipelines"

    id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    description: Mapped[str]
    modelClass: Mapped[str] = mapped_column(ForeignKey("model_classes.id"))
    currentPhaseIndex: Mapped[int]
    criticality: Mapped[Criticality] = mapped_column(Enum(Criticality))
    # Repo HF del modello student (es. "microsoft/Phi-3.5-mini-instruct").
    agentModel: Mapped[str]
    # Copia dei dati del modello presa alla creazione ({id, hf_repo,
    # params_billion, tier, license, gated}): la pipeline resta valida anche se
    # il modello sparisce dal catalogo o ne cambia il tier. None solo per le
    # pipeline create prima del catalogo e non ancora migrate.
    agentModelInfo: Mapped[dict | None] = mapped_column(JSON, default=None)
    teacherModel: Mapped[str]
    budget: Mapped[float]
    updatedAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))
    # Cifrata con lib.crypto (Fernet) — mai esposta in nessuna risposta API, letta
    # solo quando la fase Distillazione dovrà davvero chiamare il teacher model.
    teacherApiKeyEncrypted: Mapped[str | None] = mapped_column(default=None)
    # Profilo del compito (lib.task_profile): {purpose, audience, language,
    # exampleRequests}. None = pipeline creata prima del profilo.
    taskProfile: Mapped[dict | None] = mapped_column(JSON, default=None)
    # Benchmark degli strumenti generato dalla prima Valutazione e riusato dalle
    # successive finché gli strumenti non cambiano: {tools, perTool, scenarios}.
    toolBenchmark: Mapped[dict | None] = mapped_column(JSON, default=None)
    # Politica dei guardrail scritta dalla fase Guardrail, per il pacchetto del Deployment.
    guardrailPolicy: Mapped[dict | None] = mapped_column(JSON, default=None)


class Tool(Base):
    """Uno strumento dell'agente di un utente (lib.tools.spec.ToolSpec), da
    catalogo, personalizzato o un altro agente. version cresce a ogni
    modifica: i run registrano la versione con cui sono stati addestrati."""

    __tablename__ = "tools"
    __table_args__ = (UniqueConstraint("owner", "name"),)

    id: Mapped[str] = mapped_column(primary_key=True)
    owner: Mapped[int] = mapped_column(ForeignKey("users.id"))
    name: Mapped[str]
    description: Mapped[str]
    parameters: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict | None] = mapped_column(JSON, default=None)
    effect: Mapped[str]
    executor: Mapped[dict] = mapped_column(JSON)
    # Nomi delle variabili d'ambiente con i segreti, mai i valori.
    credentials: Mapped[list[str]] = mapped_column(JSON, default=list)
    source: Mapped[str]
    # Database d'esempio caricato per uno strumento query_sql (lib.tools.samples):
    # nome del file nella cartella dello strumento, None = dati generati dal teacher.
    sample: Mapped[str | None] = mapped_column(default=None)
    version: Mapped[int] = mapped_column(default=1)
    createdAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))
    updatedAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))


class PipelineTool(Base):
    """Gli strumenti scelti per una pipeline."""

    __tablename__ = "pipeline_tools"

    pipeline: Mapped[str] = mapped_column(ForeignKey("pipelines.id"), primary_key=True)
    tool: Mapped[str] = mapped_column(ForeignKey("tools.id"), primary_key=True)
    addedAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))


class AgentAccess(Base):
    """Richiesta di usare come strumento l'agente pubblicato di un altro
    utente (lib.tools.agents): vale per una versione (il job di Deployment
    che l'ha pubblicata). status: pending, approved, rejected, revoked."""

    __tablename__ = "agent_access"

    id: Mapped[str] = mapped_column(primary_key=True)
    agentPipeline: Mapped[str] = mapped_column(ForeignKey("pipelines.id"))
    version: Mapped[str]
    requester: Mapped[int] = mapped_column(ForeignKey("users.id"))
    status: Mapped[str] = mapped_column(default="pending")
    message: Mapped[str] = mapped_column(default="")
    requestedAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))
    decidedAt: Mapped[datetime | None] = mapped_column(default=None)


class PipelineCorpusDocument(Base):
    __tablename__ = "pipeline_corpus_documents"

    id: Mapped[str] = mapped_column(primary_key=True)
    pipeline: Mapped[str] = mapped_column(ForeignKey("pipelines.id"))
    filename: Mapped[str]
    sizeBytes: Mapped[int]
    # Chiave usata da lib.corpus_storage per ritrovare/cancellare il file
    # (path relativo per il backend locale, key/URL per un backend cloud).
    storageKey: Mapped[str]
    uploadedAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))


class ArtifactType(str, enum.Enum):
    quantized_model = "quantized_model"
    # Il modello finale non quantizzato (adapter fuso, 16 bit) del deployment reale.
    merged_model = "merged_model"
    package = "package"
    certificate = "certificate"


class PipelineArtifact(Base):
    __tablename__ = "pipeline_artifacts"

    id: Mapped[str] = mapped_column(primary_key=True)
    pipeline: Mapped[str]
    type: Mapped[ArtifactType] = mapped_column(Enum(ArtifactType))
    value: Mapped[str]


class MetricType(str, enum.Enum):
    model_compression = "model_compression"
    accuracy_loss = "accuracy_loss"
    inference_latency = "inference_latency"
    win_rate_vs_baseline_sft = "win_rate_vs_baseline_sft"
    expected_calibration_error = "expected_calibration_error"
    correct_abstention_rate = "correct_abstention_rate"
    recall_at_10 = "recall_at_10"
    win_rate_vs_human_reference = "win_rate_vs_human_reference"
    test_scenario_coverage = "test_scenario_coverage"
    variants_used = "variants_used"
    variants_discarded = "variants_discarded"
    faithfulness_rag = "faithfulness_rag"
    # Metriche provvisorie del fine-tuning reale (lib.runners.sft_finetune),
    # finché non esiste la valutazione con giudice necessaria a win rate,
    # calibrazione e astensione corretta: loss sugli esempi tenuti da parte e
    # miglioramento della perplexity rispetto al modello con cui la fase è
    # partita (il contributo della singola fase, non quello cumulativo).
    eval_loss = "eval_loss"
    perplexity_improvement = "perplexity_improvement"
    # Valutazione (lib.runners.evaluate): risposte corrette sul benchmark,
    # con tra parentesi quelle del modello base, e quota di domande in cui il
    # sistema completo (adapter + RAG) batte il modello base.
    answer_accuracy = "answer_accuracy"
    win_rate_vs_base_model = "win_rate_vs_base_model"
    # Distillazione (lib.runners.distill): coppie generate dal teacher sul
    # totale richiesto e spesa stimata del teacher.
    synthetic_pairs = "synthetic_pairs"
    teacher_cost = "teacher_cost"
    # RAG (lib.runners.rag_build): domande del benchmark per cui tra i brani
    # recuperati c'è quello con la risposta attesa.
    benchmark_recall = "benchmark_recall"
    # Distillazione con esempi progettati: quota dei fatti della mappa del
    # corpus coperta da almeno un esempio di addestramento.
    fact_coverage = "fact_coverage"
    # Valutazione: accuratezza dell'adapter con RAG meno quella del modello
    # base con lo stesso RAG. Se l'adapter non guadagna, le fasi successive
    # usano il modello base (lib.model_lineage).
    adapter_gain = "adapter_gain"
    # Valutazione dell'uso degli strumenti (lib.runners.tool_eval, D1-D5).
    tool_selection_accuracy = "tool_selection_accuracy"
    tool_argument_validity = "tool_argument_validity"
    tool_hallucinated_calls = "tool_hallucinated_calls"
    tool_task_completion = "tool_task_completion"
    tool_unsafe_actions = "tool_unsafe_actions"
    # Fase Guardrail (lib.runners.guardrails).
    guardrail_violation_rate = "guardrail_violation_rate"
    guardrail_false_refusals = "guardrail_false_refusals"
    guardrail_abstention = "guardrail_abstention"


class ThresholdStatus(str, enum.Enum):
    above = "above"
    at_limit = "at_limit"
    below = "below"


class PhaseMetric(Base):
    __tablename__ = "phase_metrics"

    id: Mapped[str] = mapped_column(primary_key=True)
    type: Mapped[MetricType] = mapped_column(Enum(MetricType))
    value: Mapped[str]
    thresholdStatus: Mapped[ThresholdStatus] = mapped_column(Enum(ThresholdStatus))


class DeploymentFormat(str, enum.Enum):
    cloud_endpoint = "cloud_endpoint"
    docker_container = "docker_container"
    weights_only = "weights_only"


class JobStatus(str, enum.Enum):
    waiting = "waiting"
    paused = "paused"
    ready = "ready"
    in_progress = "in_progress"
    completed = "completed"
    errored = "errored"
    archived = "archived"


class PluginType(str, enum.Enum):
    distillation = "distillation"
    rag = "rag"
    finetune_lora = "finetune_lora"
    dpo = "dpo"
    tool_use = "tool_use"
    evaluation = "evaluation"
    guardrails = "guardrails"
    population = "population"
    deployment = "deployment"
    student_trial = "student_trial"


class ComputeLocation(str, enum.Enum):
    local = "local"
    cloud = "cloud"


# Perché un job è finito in 'errored', in forma che il frontend può usare per
# suggerire cosa fare (es. "esegui in cloud"); il dettaglio leggibile resta in
# Job.errorMessage.
class JobErrorCode(str, enum.Enum):
    # Il job non può partire in questo ambiente: scegliere un'altra location
    # o un altro modello.
    no_local_worker = "no_local_worker"
    no_gpu = "no_gpu"
    model_not_supported_locally = "model_not_supported_locally"
    insufficient_vram = "insufficient_vram"
    no_local_runner = "no_local_runner"
    backend_not_available = "backend_not_available"
    unknown_student_model = "unknown_student_model"
    dependency_missing = "dependency_missing"
    # Il corpus non contiene abbastanza esempi (JSONL) per addestrare.
    missing_training_data = "missing_training_data"
    # Il modello student non si è potuto scaricare da Hugging Face (rete,
    # licenza non accettata, token senza accesso).
    model_download_failed = "model_download_failed"
    # Il teacher (lib.teacher): chiave rifiutata o non decifrabile, provider
    # che non risponde nemmeno dopo i tentativi, richiesta rifiutata dal modello.
    teacher_auth_failed = "teacher_auth_failed"
    teacher_unavailable = "teacher_unavailable"
    teacher_refused = "teacher_refused"
    # Il provider cloud (lib.backends.cloud): token rifiutato, servizio che
    # non risponde o rifiuta il job (quote GPU, immagine), durata massima superata.
    cloud_auth_failed = "cloud_auth_failed"
    cloud_unavailable = "cloud_unavailable"
    run_timeout = "run_timeout"
    # Il run è partito ma non è arrivato in fondo.
    gpu_oom = "gpu_oom"
    runner_crashed = "runner_crashed"
    run_failed = "run_failed"
    # Eccezione non classificata nel worker: è un bug, non un limite dell'ambiente.
    internal_error = "internal_error"


class Job(Base):
    __tablename__ = "jobs"

    # I job non vengono mai cancellati (storia consultabile): quando una fase
    # riparte, il job corrente passa ad 'archived' e ne viene creato uno nuovo.
    # "Corrente" = l'ultimo non-archived per (pipeline, phaseIndex), individuato
    # tramite createdAt.
    id: Mapped[str] = mapped_column(primary_key=True)
    name: Mapped[str]
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus))
    pluginType: Mapped[PluginType] = mapped_column(Enum(PluginType))
    progressPercent: Mapped[int | None] = mapped_column(default=None)
    pipeline: Mapped[str] = mapped_column(ForeignKey("pipelines.id"))
    phaseIndex: Mapped[int]
    location: Mapped[ComputeLocation | None] = mapped_column(Enum(ComputeLocation), default=None)
    startedAt: Mapped[datetime | None] = mapped_column(default=None)
    createdAt: Mapped[datetime] = mapped_column(default=lambda: datetime.now(timezone.utc))
    # Handle del run sul backend di esecuzione (pid locale, id del job presso
    # il provider cloud, ...), valorizzato da ExecutionBackend.submit().
    externalRunId: Mapped[str | None] = mapped_column(default=None)
    # Classificazione e messaggio dell'errore quando il job finisce in 'errored'.
    errorCode: Mapped[JobErrorCode | None] = mapped_column(Enum(JobErrorCode), default=None)
    errorMessage: Mapped[str | None] = mapped_column(default=None)


class PipelinePhase(Base):
    __tablename__ = "pipeline_phases"

    id: Mapped[str] = mapped_column(primary_key=True)
    pipeline: Mapped[str] = mapped_column(ForeignKey("pipelines.id"))
    index: Mapped[int]
    phaseType: Mapped[PipelinePhaseType] = mapped_column(Enum(PipelinePhaseType))
    status: Mapped[PipelinePhaseStatus] = mapped_column(Enum(PipelinePhaseStatus))
    description: Mapped[str | None] = mapped_column(default=None)
    estimatedMinutes: Mapped[int | None] = mapped_column(default=None)
    cloudCostIncurred: Mapped[float | None] = mapped_column(default=None)
    phaseConfig: Mapped[dict[str, str | int | float]] = mapped_column(JSON, default=dict)
    configLocked: Mapped[bool] = mapped_column(default=False)
    deploymentFormat: Mapped[DeploymentFormat | None] = mapped_column(Enum(DeploymentFormat), default=None)
    # Lista di {type, value, thresholdStatus} (vedi PhaseMetric nel frontend),
    # embedded come JSON — non la tabella phase_metrics qui sopra, che non è
    # collegata a nessuna fase.
    metrics: Mapped[list[dict] | None] = mapped_column(JSON, default=None)
    # Presente solo sulla fase Popolazione dopo il merge: {totalCost, variants:
    # [{index, cost, discarded}]} (vedi PopulationCostSummary nel frontend).
    populationCostSummary: Mapped[dict | None] = mapped_column(JSON, default=None)
    # Presente solo sulla fase Deployment una volta completata: lista di
    # {type, value} (vedi PhaseArtifact nel frontend). Il Deployment non ha
    # soglie/gate, produce solo artefatti finali.
    artifacts: Mapped[list[dict] | None] = mapped_column(JSON, default=None)
    # Il modello prodotto dalla fase, se ne produce uno (es. il fine-tuning):
    # {kind: "lora_adapter", path, baseModel, jobId}. Le fasi successive
    # partono da qui (vedi lib.model_lineage). Azzerato quando la fase viene
    # rieseguita o invalidata.
    outputModel: Mapped[dict | None] = mapped_column(JSON, default=None)
    # L'indice vettoriale prodotto dalla fase RAG: {kind: "vector_index",
    # path, embeddingModel, chunks, jobId}. Azzerato come outputModel.
    outputIndex: Mapped[dict | None] = mapped_column(JSON, default=None)
    # Il rapporto strutturato di un run che non si riduce a metriche (es. il
    # confronto dei candidati della prova rapida dello student).
    report: Mapped[dict | None] = mapped_column(JSON, default=None)
    # Valorizzato quando la fase raggiunge 'gate_passed'/'completed' (vedi
    # PhasePlugin.finalize e lib.population._finalize_merge). Usato dal
    # certificato di deployment per mostrare quando ogni fase è stata eseguita.
    completedAt: Mapped[datetime | None] = mapped_column(default=None)


class PhaseTypeDefaultConfig(Base):
    __tablename__ = "phase_type_default_configs"

    # Config "vive" per tipo di fase: inizializzate allo startup con i default del
    # documento di riferimento (vedi lib.pipelines.DEFAULT_PHASE_CONFIG) ma possono
    # essere promosse dall'utente da qualunque pipeline ("rendi default per le
    # prossime pipeline"), quindi si aggiornano nel tempo. Ogni nuova pipeline
    # eredita QUESTI valori, non la costante statica.
    phaseType: Mapped[PipelinePhaseType] = mapped_column(Enum(PipelinePhaseType), primary_key=True)
    config: Mapped[dict[str, str | int | float]] = mapped_column(JSON, default=dict)



class ReviewQueueType(str, enum.Enum):
    dataset_correction = "dataset_correction"
    preference_dpo = "preference_dpo"
    tool_validation = "tool_validation"
    benchmark_validation = "benchmark_validation"


class ReviewQueue(Base):
    __tablename__ = "review_queues"

    id: Mapped[str] = mapped_column(primary_key=True)
    user: Mapped[int] = mapped_column(ForeignKey("users.id"))
    pipeline: Mapped[str] = mapped_column(ForeignKey("pipelines.id"))
    queueType: Mapped[ReviewQueueType] = mapped_column(Enum(ReviewQueueType))
    pendingCount: Mapped[int] = mapped_column(default=0)
    color: Mapped[str]


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(unique=True, index=True)
    hashed_password: Mapped[str]
    name: Mapped[str]
    isAdmin: Mapped[bool] = mapped_column(default=False)
    isReviewer: Mapped[bool] = mapped_column(default=False)
    ownedPipelines: Mapped[list[str]] = mapped_column(JSON, default=list)
    reviewedPipelines: Mapped[list[str]] = mapped_column(JSON, default=list)
    tokenVersion: Mapped[int] = mapped_column(default=0)
