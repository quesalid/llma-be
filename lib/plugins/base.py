from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from lib.models import Job, PipelinePhase


@dataclass
class ComputeEstimate:
    local_minutes: int
    cloud_minutes: int
    cloud_cost: float
    local_available: bool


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

    Oggi solo estimate()/execute()/progress() hanno un'implementazione reale
    (vedi SimulatedPlugin). Gli altri metodi fissano la forma del contratto ma
    restano stub — non hanno ancora l'infrastruttura su cui appoggiarsi
    (schema di input/config validato, motore di esecuzione reale, storage di
    metriche/artefatti/log/checkpoint) — e nessun chiamante li invoca finché
    quella parte non sarà costruita.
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

    @abstractmethod
    def execute(self, job: Job, phase: PipelinePhase) -> None:
        """Avvia il lavoro associato al job (chiamato da lib.jobs.start_phase
        subito dopo la creazione della riga Job)."""

    @abstractmethod
    def progress(self, job: Job, phase: PipelinePhase) -> None:
        """Aggiorna stato/percentuale del job (chiamato dal task periodico in
        lib.jobs). Un plugin reale interrogherebbe qui l'infrastruttura di
        esecuzione sottostante invece di far avanzare artificialmente lo
        stato come fa quello simulato."""

    def validate_input(self, input_data: dict) -> ValidationResult:
        raise NotImplementedError("Richiede uno schema di input validato (input_schema)")

    def cancel(self, job: Job) -> None:
        raise NotImplementedError("Richiede un motore di esecuzione reale da poter interrompere")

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
