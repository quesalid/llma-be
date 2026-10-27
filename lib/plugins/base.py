"""
    Base classes and data structures for pipeline phase plugins.
    Defines the Plugin abstract base class, compute estimates, and validation results.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from lib.backends.base import RunOutputs, RunSpec
from lib.backends.errors import RunRejected
from lib.model_catalog import student_model_for
from lib.models import Job, JobErrorCode, Pipeline, PipelinePhase, PipelinePhaseType
from lib.task_profile import profile_for

"""
    ComputeEstimate: Stima delle risorse necessarie per eseguire una fase.
    ValidationResult: Risultato della validazione di input o configurazione.
"""
@dataclass
class ComputeEstimate:
    local_minutes: int
    cloud_minutes: int
    cloud_cost: float
""""""
@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)


class Plugin(ABC):
    """Contratto applicativo di un plugin di fase (Specifica_Tecnico_Funzionale
    v2.4, "Contratto comune dei plugin"). Un'istanza rappresenta il "tipo" di
    lavorazione associato a un PluginType, non lo stato di un job specifico:
    ai metodi che ne hanno bisogno il job/la fase vengono sempre passati
    esplicitamente.

    Il plugin decide "cosa" fare in una fase, non "dove": l'esecuzione vera e
    propria (avvio, avanzamento, interruzione) è dell'ExecutionBackend scelto
    in base a Job.location (vedi lib.backends e lib.execution). Il plugin
    prepara la RunSpec per il backend e interpreta i risultati del run.

    Oggi solo estimate()/build_spec()/finalize() hanno un'implementazione reale
    (vedi PhasePlugin). Gli altri metodi fissano la forma del contratto ma
    restano stub — non hanno ancora l'infrastruttura su cui appoggiarsi
    (schema di input/config validato, storage di log/checkpoint, tassonomia
    di errori) — e nessun chiamante li invoca finché quella parte non sarà
    costruita.
    """

    plugin_id: str
    plugin_version: str
    display_name: str
    description: str

    # Placeholder finché PipelinePhase.phaseConfig non avrà uno schema
    # validato (oggi è un dict libero, vedi lib.pipelines.DEFAULT_PHASE_CONFIG).
    input_schema: dict = {}
    config_schema: dict = {}

    @abstractmethod
    def estimate(self, phase: PipelinePhase) -> ComputeEstimate:
        """Tempo, risorse e costo stimati per eseguire questa fase; può
        dipendere dal backend (locale/cloud, GPU disponibile, ecc.)."""

    def build_spec(
        self,
        job: Job,
        phase: PipelinePhase,
        pipeline: Pipeline,
        input_model: dict | None = None,
        input_index: dict | None = None,
        tools: list[dict] | None = None,
    ) -> RunSpec:
        """Traduce job, fase e pipeline nella RunSpec passata a
        ExecutionBackend.submit() (chiamato dal worker quando il job parte o
        riprende da una pausa). input_model = il modello prodotto dalle fasi
        precedenti (lib.model_lineage.input_model_for), None = si parte dal
        modello student originale."""
        model = student_model_for(pipeline)
        if model is None:
            raise RunRejected(
                JobErrorCode.unknown_student_model,
                f"Il modello student {pipeline.agentModel!r} della pipeline non è riconoscibile",
            )
        return RunSpec(
            job_id=job.id,
            pipeline_id=job.pipeline,
            phase_type=phase.phaseType,
            config=dict(phase.phaseConfig),
            model=model,
            deployment_format=phase.deploymentFormat,
            input_model=input_model,
            input_index=input_index,
            teacher=_teacher_spec(pipeline),
            task_profile=profile_for(pipeline.taskProfile, pipeline.description),
            tools=tools,
            tool_benchmark=pipeline.toolBenchmark if phase.phaseType == PipelinePhaseType.evaluation else None,
            guardrails=pipeline.guardrailPolicy if phase.phaseType == PipelinePhaseType.deployment else None,
        )

    @abstractmethod
    def finalize(self, job: Job, phase: PipelinePhase, outputs: RunOutputs) -> None:
        """Riporta sulla fase i risultati di un run concluso con successo
        (stato, metriche, artefatti). Lo stato del job lo gestisce il
        chiamante (lib.execution.advance_job)."""

    def validate_input(self, input_data: dict) -> ValidationResult:
        raise NotImplementedError("Richiede uno schema di input validato (input_schema)")

    def collect_metrics(self, job: Job, phase: PipelinePhase) -> list[dict]:
        raise NotImplementedError(
            "Richiede PipelinePhase.metrics con schema {type, value, thresholdStatus}, "
            "oggi è list[str]"
        )

    def evaluate_gate(self, metrics: list[dict]) -> bool:
        raise NotImplementedError("Richiede soglie di gate per metrica, non ancora definite")

    def outputs(self, job: Job) -> list[dict]:
        raise NotImplementedError(
            "Richiede uno storage di artefatti versionato collegato ai job "
            "(oggi PipelineArtifact esiste ma non è collegato a nessun job)"
        )

    def logs(self, job: Job) -> list[str]:
        raise NotImplementedError("Richiede uno storage di log tecnici per job")

    def error_code(self, job: Job) -> str | None:
        raise NotImplementedError("Richiede una tassonomia di errori definita")

    def checkpoint(self, job: Job) -> str | None:
        # "Quando supportato": None è uno stato valido (nessun plugin lo
        # supporta ancora), non un errore.
        return None


def _teacher_spec(pipeline: Pipeline) -> dict | None:
    """Il teacher della pipeline per la RunSpec, con la chiave ancora cifrata."""
    from lib.teacher import teacher_option_for

    option = teacher_option_for(pipeline.teacherModel)
    if option is None or not pipeline.teacherApiKeyEncrypted:
        return None
    return {
        "option": option.value,
        "apiKeyEncrypted": pipeline.teacherApiKeyEncrypted,
        # Tetto di spesa per le chiamate al teacher (es. distillazione).
        "budgetEur": pipeline.budget,
    }
