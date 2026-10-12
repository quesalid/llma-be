import random
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.models import (
    ClassMember,
    ClassMemberStatus,
    Criticality,
    MergeStatus,
    MetricType,
    ModelClass,
    PIPELINE_PHASES,
    Pipeline,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
    ThresholdStatus,
    User,
)
from lib.pipelines import PhaseNotFoundError, PipelineNotFoundError, PipelineNotOwnedError

# Range di fasi che ogni membro della classe attraversa nella propria pipeline
# (vedi CLASS_MEMBER_PHASE_RANGE in $lib/domain/modelClass.ts del frontend).
CLASS_MEMBER_PHASE_RANGE = (1, 6)

RECOMMENDED_CLASS_SIZE: dict[Criticality, int] = {
    Criticality.high: 3,
    Criticality.medium: 2,
    Criticality.low: 1,
}

# Costo cloud simulato per fase attraversata da una variante, allineato ai costi
# di PLUGIN_REGISTRY in lib.plugins (mirroring di PHASE_COMPUTE_ESTIMATES nel
# mock frontend, che ha la propria mappa separata dalla stima di compute-estimate).
_PHASE_COST_BY_TYPE: dict[PipelinePhaseType, float] = {
    PipelinePhaseType.fine_tuning: 4.2,
    PipelinePhaseType.rlhf_dpo: 3.5,
}
_DEFAULT_PHASE_COST = 3.0


class MemberNotFoundError(Exception):
    pass


class MemberInvalidTransitionError(Exception):
    pass


def _require_owned(pipeline: Pipeline, user: User) -> None:
    if pipeline.id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline.id)


def _serialize_member(member: ClassMember) -> dict:
    return {
        "id": member.id,
        "index": member.index,
        "status": member.status,
        "currentPhaseIndex": member.currentPhaseIndex,
        "attempts": member.attempts,
        "costIncurred": member.costIncurred,
        "discarded": member.discarded,
    }


async def _serialize_model_class(db: AsyncSession, model_class: ModelClass) -> dict:
    members_result = await db.execute(
        select(ClassMember).where(ClassMember.modelClass == model_class.id).order_by(ClassMember.index)
    )
    members = members_result.scalars().all()
    return {
        "recommendedSize": model_class.recommendedSize,
        "size": model_class.size,
        "mergeStatus": model_class.mergeStatus,
        "members": [_serialize_member(m) for m in members],
    }


async def _find_population_phase(db: AsyncSession, pipeline_id: str) -> PipelinePhase:
    result = await db.execute(
        select(PipelinePhase).where(
            PipelinePhase.pipeline == pipeline_id, PipelinePhase.phaseType == PipelinePhaseType.population
        )
    )
    phase = result.scalar_one_or_none()
    if phase is None:
        raise PhaseNotFoundError((pipeline_id, "population"))
    return phase


async def _start_deployment_phase(db: AsyncSession, pipeline: Pipeline) -> None:
    result = await db.execute(
        select(PipelinePhase).where(
            PipelinePhase.pipeline == pipeline.id, PipelinePhase.phaseType == PipelinePhaseType.deployment
        )
    )
    deploy_phase = result.scalar_one_or_none()
    if deploy_phase is None:
        return

    # Non avviamo subito il job: il Deployment richiede prima la scelta del
    # formato di export tramite POST .../deployment/export.
    deploy_phase.status = PipelinePhaseStatus.in_progress
    deploy_phase.estimatedMinutes = 15
    pipeline.currentPhaseIndex = deploy_phase.index


async def get_model_class(db: AsyncSession, pipeline_id: str) -> dict | None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)

    model_class = await db.get(ModelClass, pipeline.modelClass)
    if model_class is None or model_class.size <= 1:
        return None

    return await _serialize_model_class(db, model_class)


async def start_population(db: AsyncSession, user: User, pipeline_id: str, size: int) -> None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    _require_owned(pipeline, user)

    pop_phase = await _find_population_phase(db, pipeline_id)
    model_class = await db.get(ModelClass, pipeline.modelClass)

    size = max(1, size)

    # Ripartenza pulita: qualunque tentativo precedente di popolazione viene scartato.
    await db.execute(delete(ClassMember).where(ClassMember.modelClass == model_class.id))

    if size <= 1:
        # Una sola variante = il modello stesso: la fase non fa praticamente nulla.
        pop_phase.status = PipelinePhaseStatus.completed
        model_class.size = 1
        model_class.recommendedSize = 1
        model_class.mergeStatus = MergeStatus.completed
        await _start_deployment_phase(db, pipeline)
    else:
        pop_phase.status = PipelinePhaseStatus.in_progress
        model_class.recommendedSize = RECOMMENDED_CLASS_SIZE[pipeline.criticality]
        model_class.size = size
        model_class.mergeStatus = MergeStatus.pending
        for i in range(size):
            db.add(
                ClassMember(
                    id=str(uuid4()),
                    modelClass=model_class.id,
                    index=i + 1,
                    status=ClassMemberStatus.in_progress,
                    currentPhaseIndex=CLASS_MEMBER_PHASE_RANGE[0],
                    attempts=1,
                    costIncurred=0.0,
                    discarded=False,
                )
            )

    await db.commit()

    if size > 1:
        # Import differito: lib.tasks importa da questo modulo (advance_one_class_tick),
        # un import in cima al file creerebbe un ciclo.
        from lib.tasks import enqueue_population_tick

        enqueue_population_tick(model_class.id)


async def reset_model_class(db: AsyncSession, pipeline: Pipeline) -> None:
    """Riporta la classe di modelli della pipeline allo stato "non ancora
    avviata" (placeholder a variante singola): elimina i membri e chiude il
    merge. Usata da skip_population e da rerun_phase quando si rilancia la
    fase Popolazione, per far ripartire l'utente dalla schermata di setup
    invece di mostrargli una classe già conclusa (vedi rerun_phase nel mock
    frontend: MODEL_CLASSES.delete(id))."""
    model_class = await db.get(ModelClass, pipeline.modelClass)
    if model_class is None:
        return

    await db.execute(delete(ClassMember).where(ClassMember.modelClass == model_class.id))
    model_class.size = 1
    model_class.recommendedSize = 1
    model_class.mergeStatus = MergeStatus.completed


async def skip_population(db: AsyncSession, user: User, pipeline_id: str) -> None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    _require_owned(pipeline, user)

    pop_phase = await _find_population_phase(db, pipeline_id)
    await reset_model_class(db, pipeline)

    pop_phase.status = PipelinePhaseStatus.skipped
    await _start_deployment_phase(db, pipeline)

    await db.commit()


async def _get_member(db: AsyncSession, user: User, pipeline_id: str, member_id: str) -> tuple[Pipeline, ClassMember]:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    _require_owned(pipeline, user)

    member = await db.get(ClassMember, member_id)
    if member is None or member.modelClass != pipeline.modelClass:
        raise MemberNotFoundError(member_id)
    return pipeline, member


async def retry_member(db: AsyncSession, user: User, pipeline_id: str, member_id: str) -> dict:
    pipeline, member = await _get_member(db, user, pipeline_id, member_id)
    if member.discarded or member.status != ClassMemberStatus.errored:
        raise MemberInvalidTransitionError(member_id)

    member.status = ClassMemberStatus.in_progress
    member.attempts += 1

    await db.commit()
    model_class = await db.get(ModelClass, pipeline.modelClass)
    return await _serialize_model_class(db, model_class)


async def _finalize_merge(db: AsyncSession, pipeline: Pipeline, model_class: ModelClass) -> None:
    model_class.mergeStatus = MergeStatus.completed

    members_result = await db.execute(select(ClassMember).where(ClassMember.modelClass == model_class.id))
    members = members_result.scalars().all()
    discarded = [m for m in members if m.discarded]
    active = [m for m in members if not m.discarded]
    total_cost = sum(m.costIncurred for m in members)

    pop_phase = await _find_population_phase(db, pipeline.id)
    pop_phase.status = PipelinePhaseStatus.gate_passed
    pop_phase.completedAt = datetime.now(timezone.utc)
    pop_phase.metrics = [
        {
            "type": MetricType.variants_used.value,
            "value": str(len(active)),
            "thresholdStatus": ThresholdStatus.above.value,
        },
        {
            "type": MetricType.variants_discarded.value,
            "value": str(len(discarded)),
            "thresholdStatus": (ThresholdStatus.at_limit if discarded else ThresholdStatus.above).value,
        },
    ]
    pop_phase.populationCostSummary = {
        "totalCost": total_cost,
        "variants": [{"index": m.index, "cost": m.costIncurred, "discarded": m.discarded} for m in members],
    }


async def delete_member(db: AsyncSession, user: User, pipeline_id: str, member_id: str) -> dict:
    pipeline, member = await _get_member(db, user, pipeline_id, member_id)

    member.discarded = True

    model_class = await db.get(ModelClass, pipeline.modelClass)
    members_result = await db.execute(select(ClassMember).where(ClassMember.modelClass == model_class.id))
    members = members_result.scalars().all()

    # Se restavano solo membri già completati (oltre a quello appena eliminato),
    # il merge può scattare subito invece di aspettare il prossimo tick.
    active = [m for m in members if not m.discarded]
    if active and all(m.status == ClassMemberStatus.completed for m in active):
        await _finalize_merge(db, pipeline, model_class)

    await db.commit()
    return await _serialize_model_class(db, model_class)


def _cost_for_phase_index(phase_index: int) -> float:
    phase_type = PIPELINE_PHASES[phase_index]
    return _PHASE_COST_BY_TYPE.get(phase_type, _DEFAULT_PHASE_COST)


async def advance_one_class_tick(db: AsyncSession, model_class_id: str) -> bool:
    """Fa avanzare di un passo la classe di modelli indicata — mirroring di
    tickClasses() nel mock frontend, ma per una singola classe: chiamata da un
    task Celery che si ripianifica da solo (vedi lib.tasks.run_population_class_step)
    finché questa funzione non ritorna False, non più da uno sweep periodico
    globale su tutte le classi."""
    model_class = await db.get(ModelClass, model_class_id)
    if model_class is None or model_class.mergeStatus != MergeStatus.pending:
        return False

    pipeline_result = await db.execute(select(Pipeline).where(Pipeline.modelClass == model_class.id))
    pipeline = pipeline_result.scalar_one_or_none()
    if pipeline is None:
        return False

    members_result = await db.execute(select(ClassMember).where(ClassMember.modelClass == model_class.id))
    members = members_result.scalars().all()

    for member in members:
        if member.discarded or member.status != ClassMemberStatus.in_progress:
            continue

        # Si paga la fase appena conclusa prima di passare alla successiva.
        member.costIncurred += _cost_for_phase_index(member.currentPhaseIndex)
        member.currentPhaseIndex += 1

        if member.currentPhaseIndex > CLASS_MEMBER_PHASE_RANGE[1]:
            member.currentPhaseIndex = CLASS_MEMBER_PHASE_RANGE[1]
            member.status = ClassMemberStatus.completed
        elif random.random() < 0.12:
            # Fallimento occasionale simulato: il membro resta bloccato alla
            # fase corrente finché l'utente non lo riprova o lo elimina.
            member.status = ClassMemberStatus.errored

    active = [m for m in members if not m.discarded]
    merge_done = bool(active) and all(m.status == ClassMemberStatus.completed for m in active)
    if merge_done:
        await _finalize_merge(db, pipeline, model_class)

    await db.commit()
    return not merge_done
