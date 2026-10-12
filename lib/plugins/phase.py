from datetime import datetime, timezone

from lib.backends.base import RunOutputs
from lib.models import Job, PipelinePhase, PipelinePhaseStatus
from lib.plugins.base import ComputeEstimate, Plugin


class PhasePlugin(Plugin):
    """Plugin generico di fase: metadati e stime dal documento plugindef,
    RunSpec standard (vedi Plugin.build_spec) e chiusura della fase con
    metriche (gate) o artefatti (Deployment). Le stime riproducono
    estimateForPhase() del mock frontend. Un plugin che ha bisogno di una
    RunSpec o di una valutazione dei risultati specifica ne sovrascrive i
    metodi."""

    plugin_version = "0.1.0"

    def __init__(
        self,
        plugin_id: str,
        display_name: str,
        description: str,
        local_minutes: int,
        cloud_minutes: int,
        cloud_cost: float,
        has_gate: bool = True,
    ):
        self.plugin_id = plugin_id
        self.display_name = display_name
        self.description = description
        self._local_minutes = local_minutes
        self._cloud_minutes = cloud_minutes
        self._cloud_cost = cloud_cost
        # Deployment non ha soglie da superare: produce solo artefatti finali.
        self._has_gate = has_gate

    def estimate(self, phase: PipelinePhase) -> ComputeEstimate:
        # Se la fase può girare in locale non lo decide il plugin ma
        # lib.preflight (modello student + GPU del worker): qui solo tempi e costi.
        return ComputeEstimate(
            local_minutes=self._local_minutes,
            cloud_minutes=self._cloud_minutes,
            cloud_cost=self._cloud_cost,
        )

    def finalize(self, job: Job, phase: PipelinePhase, outputs: RunOutputs) -> None:
        phase.completedAt = datetime.now(timezone.utc)
        phase.outputModel = outputs.model
        phase.outputIndex = outputs.index
        phase.report = outputs.report
        if outputs.cost is not None:
            phase.cloudCostIncurred = round(outputs.cost, 2)
        if self._has_gate:
            phase.status = PipelinePhaseStatus.gate_passed
            phase.metrics = outputs.metrics
        else:
            # Deployment non ha soglie da superare: produce artefatti finali
            # invece di metriche.
            phase.status = PipelinePhaseStatus.completed
            phase.artifacts = outputs.artifacts
