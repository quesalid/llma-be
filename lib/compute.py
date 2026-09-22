from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.models import Pipeline, PipelinePhase, User
from lib.pipelines import PhaseNotFoundError, PipelineNotFoundError, PipelineNotOwnedError
from lib.plugins import get_plugin_for_phase


async def get_phase_compute_estimate(
    db: AsyncSession,
    user: User,
    pipeline_id: str,
    phase_index: int,
) -> dict:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    phase_result = await db.execute(
        select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id, PipelinePhase.index == phase_index)
    )
    phase = phase_result.scalar_one_or_none()
    if phase is None:
        raise PhaseNotFoundError((pipeline_id, phase_index))

    # La stima è responsabilità del plugin associato alla fase (estimate()
    # nel contratto plugin), non una tabella statica per PipelinePhaseType.
    estimate = get_plugin_for_phase(phase.phaseType).estimate(phase)

    return {
        "localAvailable": estimate.local_available,
        "localEstimatedMinutes": estimate.local_minutes,
        "cloudEstimatedMinutes": estimate.cloud_minutes,
        "cloudCostEstimate": estimate.cloud_cost,
    }
