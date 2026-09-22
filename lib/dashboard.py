from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.models import Pipeline, PipelinePhase, ReviewQueue, User


async def get_dashboard(db: AsyncSession, user: User) -> dict:
    owned_pipelines = []
    if user.ownedPipelines:
        pipelines_result = await db.execute(select(Pipeline).where(Pipeline.id.in_(user.ownedPipelines)))
        pipelines_by_id = {p.id: p for p in pipelines_result.scalars().all()}

        phases_result = await db.execute(
            select(PipelinePhase).where(PipelinePhase.pipeline.in_(user.ownedPipelines))
        )
        phase_by_pipeline_and_index = {(p.pipeline, p.index): p for p in phases_result.scalars().all()}

        for pipeline_id in user.ownedPipelines:
            pipeline = pipelines_by_id.get(pipeline_id)
            if pipeline is None:
                continue
            phase = phase_by_pipeline_and_index.get((pipeline_id, pipeline.currentPhaseIndex))
            if phase is None:
                continue
            owned_pipelines.append(
                {
                    "id": pipeline.id,
                    "name": pipeline.name,
                    "status": phase.status,
                    "phaseNumber": pipeline.currentPhaseIndex,
                    "phaseType": phase.phaseType,
                    "updatedAt": pipeline.updatedAt,
                    "description": pipeline.description,
                }
            )

    review_pipelines = []
    if user.reviewedPipelines:
        pipelines_result = await db.execute(select(Pipeline).where(Pipeline.id.in_(user.reviewedPipelines)))
        pipelines_by_id = {p.id: p for p in pipelines_result.scalars().all()}

        queues_result = await db.execute(
            select(ReviewQueue).where(
                ReviewQueue.user == user.id,
                ReviewQueue.pipeline.in_(user.reviewedPipelines),
            )
        )
        queue_by_pipeline = {q.pipeline: q for q in queues_result.scalars().all()}

        for pipeline_id in user.reviewedPipelines:
            pipeline = pipelines_by_id.get(pipeline_id)
            queue = queue_by_pipeline.get(pipeline_id)
            if pipeline is None or queue is None:
                continue
            review_pipelines.append(
                {
                    "id": pipeline.id,
                    "name": pipeline.name,
                    "pendingCount": queue.pendingCount,
                    "queueType": queue.queueType,
                    "color": queue.color,
                    "description": pipeline.description,
                }
            )

    # Nessun campo dedicato al "ruolo" del revisore sullo User: usiamo un'etichetta
    # generica, come fa il mock col fallback 'rev' quando reviewerRoleLabel manca.
    reviewer = {"name": user.name, "roleLabel": "revisore"} if review_pipelines else None

    return {
        "ownedPipelines": owned_pipelines,
        "reviewPipelines": review_pipelines,
        "reviewer": reviewer,
    }
