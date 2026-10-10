import asyncio

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.model_catalog import student_model_for
from lib.models import ComputeLocation, Pipeline, PipelinePhase, User
from lib.pipelines import PhaseNotFoundError, PipelineNotFoundError, PipelineNotOwnedError
from lib.plugins import get_plugin_for_phase
from lib.preflight import check_location, cloud_gpu_for, feasibility_to_api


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

    # Se la fase può girare dove, lo decide lib.preflight in base al modello
    # student e alle capacità pubblicate dal worker. Legge Redis in modo
    # sincrono: fuori dall'event loop.
    model = student_model_for(pipeline)
    local, cloud = await asyncio.gather(
        asyncio.to_thread(check_location, model, phase.phaseType, ComputeLocation.local),
        asyncio.to_thread(check_location, model, phase.phaseType, ComputeLocation.cloud),
    )

    return {
        "localAvailable": local.ok,
        "localUnavailableReason": feasibility_to_api(local),
        "localStrategy": local.strategy,
        "localEstimatedVramGb": local.estimated_vram_gb,
        "localEstimatedMinutes": estimate.local_minutes,
        "cloudAvailable": cloud.ok,
        "cloudGpu": cloud_gpu_for(model, phase.phaseType) if cloud.ok else None,
        "cloudUnavailableReason": feasibility_to_api(cloud),
        "cloudEstimatedMinutes": estimate.cloud_minutes,
        "cloudCostEstimate": estimate.cloud_cost,
    }
