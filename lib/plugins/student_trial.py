from dataclasses import replace

from lib.backends.base import RunSpec
from lib.model_catalog import StudentModel
from lib.models import Job, Pipeline, PipelinePhase
from lib.plugins.phase import PhasePlugin


class StudentTrialPlugin(PhasePlugin):
    """Analisi preliminare (lib.student_trial): la RunSpec porta come modello
    il candidato più grande, perché backend e feasibility scelgano una GPU
    che li regga tutti; i candidati sono nella configurazione della fase."""

    def build_spec(
        self,
        job: Job,
        phase: PipelinePhase,
        pipeline: Pipeline,
        input_model: dict | None = None,
        input_index: dict | None = None,
    ) -> RunSpec:
        # Nessun adapter né indice in ingresso: i candidati si provano così
        # come sono, con un indice costruito nel run stesso.
        spec = super().build_spec(job, phase, pipeline, None, None)
        candidates = [StudentModel(**c) for c in phase.phaseConfig.get("candidates", [])]
        if not candidates:
            return spec
        return replace(spec, model=max(candidates, key=lambda m: m.params_billion))
