import enum
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from lib.model_catalog import StudentModel
from lib.models import DeploymentFormat, Job, JobErrorCode, PipelinePhaseType


@dataclass
class RunSpec:
    """Tutto ciò che serve a un backend per eseguire una fase, costruito dal
    plugin (Plugin.build_spec): il backend non legge mai direttamente le
    tabelle Pipeline/PipelinePhase, così resta indipendente dal dominio."""

    job_id: str
    pipeline_id: str
    phase_type: PipelinePhaseType
    config: dict
    # Lo student della pipeline (snapshot in Pipeline.agentModelInfo):
    # il backend lo usa per decidere se può eseguire il run, il runner per
    # sapere quale modello caricare.
    model: StudentModel
    deployment_format: DeploymentFormat | None = None
    # Precisione/quantizzazione con cui eseguire (es. "lora_16bit",
    # "qlora_4bit", vedi lib.feasibility): la sceglie il backend al submit in
    # base alla GPU disponibile, il plugin la lascia None.
    strategy: str | None = None
    # Il modello da cui parte la fase: l'outputModel dell'ultima fase
    # precedente che ne ha prodotto uno (vedi lib.model_lineage). None = si
    # parte dal modello student originale.
    input_model: dict | None = None
    # L'indice RAG prodotto dalle fasi precedenti (outputIndex), per le fasi
    # che recuperano contesto (es. valutazione). None = nessun indice.
    input_index: dict | None = None
    # Il teacher della pipeline per le fasi che lo chiamano (distillazione,
    # giudice): {option, apiKeyEncrypted}. La chiave resta cifrata: la
    # decifra il runner (lib.teacher.teacher_client_from_spec).
    teacher: dict | None = None
    # Il profilo del compito della pipeline (lib.task_profile), completo dei
    # valori predefiniti.
    task_profile: dict | None = None
    # Gli strumenti della pipeline (lib.tools.registry.pipeline_tool_specs):
    # ToolSpec con id, version e samplePath (database d'esempio di query_sql).
    tools: list[dict] | None = None
    # Il benchmark degli strumenti salvato nella pipeline (Pipeline.toolBenchmark,
    # vedi lib.runners.tool_eval.reusable_benchmark): la Valutazione lo riusa
    # invece di rigenerarlo, così le prove successive si confrontano.
    tool_benchmark: dict | None = None
    # La politica dei guardrail decisa dalla fase Guardrail (Pipeline.guardrailPolicy):
    # il Deployment la scrive nel pacchetto (guardrails.json).
    guardrails: dict | None = None


class RunState(str, enum.Enum):
    running = "running"
    completed = "completed"
    failed = "failed"


@dataclass
class RunStatus:
    state: RunState
    progress_percent: int
    error: str | None = None
    # Solo con state 'failed'; None = run_failed generico.
    error_code: JobErrorCode | None = None


@dataclass
class RunOutputs:
    """Risultati grezzi di un run concluso: metriche {type, value,
    thresholdStatus} e artefatti {type, value}, nello stesso formato di
    PipelinePhase.metrics/artifacts."""

    metrics: list[dict] = field(default_factory=list)
    artifacts: list[dict] = field(default_factory=list)
    # Il modello prodotto dal run (PipelinePhase.outputModel), se ne produce uno.
    model: dict | None = None
    # L'indice vettoriale prodotto dal run (PipelinePhase.outputIndex).
    index: dict | None = None
    # Spesa del run verso servizi a pagamento, in euro (es. il teacher della
    # distillazione): diventa PipelinePhase.cloudCostIncurred.
    cost: float | None = None
    # Rapporto strutturato (PipelinePhase.report), per i run il cui risultato
    # non si riduce a metriche.
    report: dict | None = None


class ExecutionBackend(ABC):
    """"Dove" gira il calcolo di un job (Asse 2, §11.1/DEC-20): GPU locale,
    API di un provider cloud o simulazione. Il "cosa" resta al Plugin della
    fase, quindi lo stesso plugin gira su qualunque backend.

    Tutti i metodi vengono chiamati dal worker Celery dentro un singolo tick
    (lib.tasks.run_job_step) e devono ritornare in fretta: il lavoro lungo va
    avviato in un processo/servizio esterno da submit() e osservato da poll(),
    mai eseguito qui dentro — con --pool=solo bloccherebbe tutti gli altri job.
    """

    # Ogni quanto il task del job si ripianifica mentre il run è attivo.
    poll_interval_seconds: float = 2.5

    @abstractmethod
    def submit(self, job: Job, spec: RunSpec) -> str | None:
        """Avvia il run e ne ritorna l'handle (pid, id del provider, ...),
        salvato in Job.externalRunId. None = risorse al momento occupate (es.
        GPU locale già in uso): il job resta 'ready' e si riprova al tick
        successivo. Chiamato anche alla ripresa da una pausa: un backend che
        supporta i checkpoint riparte da lì, altrimenti da zero.
        Se il run non può girare su questo backend (modello non supportato,
        GPU assente, ...) solleva lib.backends.errors.RunRejected."""

    @abstractmethod
    def poll(self, job: Job) -> RunStatus:
        """Stato attuale del run identificato da job.externalRunId."""

    @abstractmethod
    def cancel(self, job: Job) -> None:
        """Interrompe il run (pausa o archiviazione del job). Deve essere
        idempotente: può essere chiamato più volte sullo stesso run."""

    @abstractmethod
    def collect_outputs(self, job: Job, spec: RunSpec) -> RunOutputs:
        """Metriche/artefatti del run, chiamato una sola volta quando poll()
        riporta 'completed'."""
