import re
import unicodedata
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.corpus_storage import get_corpus_storage
from lib.crypto import encrypt_secret
from lib.execution import may_have_live_run
from lib.models import (
    AgentAccess,
    AgentModelTier,
    Criticality,
    Job,
    MergeStatus,
    ModelClass,
    PhaseTypeDefaultConfig,
    PIPELINE_PHASES,
    Pipeline,
    PipelineCorpusDocument,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
    PipelineTool,
    User,
)
from lib.student_models import resolve_student_model, snapshot_for
from lib.task_profile import TaskProfile, profile_for
from lib.teacher import TEACHER_MODEL_DISPLAY_NAME, TeacherModelOption  # noqa: F401  (riesportati per main)


class ModelClassNotFoundError(Exception):
    pass


class PipelineNotFoundError(Exception):
    pass


class PipelineNotOwnedError(Exception):
    pass


class PhaseNotFoundError(Exception):
    pass


class PhaseConfigLockedError(Exception):
    pass


class PhaseNotReadyError(Exception):
    pass


# Fasi che seguono il flusso generico "Impostazioni + Avvia esplicito". Popolazione
# e Deployment ne restano fuori: hanno una loro schermata di setup che parte
# subito (vedi SIMPLE_START_PHASE_TYPES nel mock frontend).
SIMPLE_START_PHASE_TYPES = {
    PipelinePhaseType.distillation,
    PipelinePhaseType.fine_tuning,
    PipelinePhaseType.rag,
    PipelinePhaseType.rlhf_dpo,
    PipelinePhaseType.tool_use,
    PipelinePhaseType.evaluation,
    PipelinePhaseType.guardrails,
}


# Default "di fabbrica" per fase, dal documento "Parametri di default per fase"
# (vedi PHASE_PARAM_SCHEMA/DEFAULT_PHASE_CONFIG in $lib/domain/pipeline.ts del
# frontend). Usati solo per seminare PhaseTypeDefaultConfig al primo avvio: da
# lì in poi la tabella è la fonte viva (l'utente può promuovere nuovi default
# da qualunque pipeline), questa costante non viene più riletta.
DEFAULT_PHASE_CONFIG: dict[PipelinePhaseType, dict[str, str | int | float]] = {
    PipelinePhaseType.distillation: {
        "generation_mode": "piano",
        "example_types": "auto",
        "hyperparameters": "auto",
        "num_synthetic_prompts": 3000,
        "teacher_temperature": 0.9,
        "learning_rate": 0.00002,
        "epochs": 3,
        "batch_size": "auto",
        "seed": "random",
    },
    PipelinePhaseType.rag: {
        "chunk_mode": "sezioni",
        "chunk_size": 512,
        "chunk_overlap": 50,
        "top_k": 5,
        "reranking_enabled": "active",
        "hybrid_search": "active",
        "section_expansion": "active",
        "min_similarity_threshold": 0.7,
    },
    PipelinePhaseType.fine_tuning: {
        "lora_rank": 16,
        "lora_alpha": 32,
        "learning_rate": 0.0001,
        "epochs": 3,
        "target_layers": "attention_only",
        "case_answers": "complete",
    },
    PipelinePhaseType.rlhf_dpo: {
        "beta": 0.1,
        "learning_rate": 0.000005,
        "min_pairs_before_training": 150,
        "judge": "mixed",
        "epochs": 1,
    },
    PipelinePhaseType.tool_use: {
        "test_prompts_per_tool": 30,
        "review_confidence_threshold": 0.7,
        "teacher_budget_eur": 2.5,
    },
    PipelinePhaseType.evaluation: {
        "benchmark_size": 150,
        "benchmark_split": "sviluppo",
        "tool_benchmark_per_tool": 10,
        "min_improvement_over_baseline_pct": 10,
    },
    PipelinePhaseType.guardrails: {
        "abstention_confidence_threshold": 0.65,
        "sensitive_categories": "harmful_content,personal_data,prompt_injection",
        "violation_behavior": "human_escalation",
    },
    PipelinePhaseType.population: {},
    PipelinePhaseType.deployment: {},
}


async def seed_phase_type_defaults(db: AsyncSession) -> None:
    existing_result = await db.execute(select(PhaseTypeDefaultConfig.phaseType))
    existing_types = set(existing_result.scalars().all())

    for phase_type, config in DEFAULT_PHASE_CONFIG.items():
        if phase_type in existing_types:
            continue
        db.add(PhaseTypeDefaultConfig(phaseType=phase_type, config=dict(config)))

    await db.commit()


def _slugify(name: str) -> str:
    normalized = unicodedata.normalize("NFD", name.strip().lower())
    without_diacritics = "".join(c for c in normalized if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9]+", "-", without_diacritics).strip("-")


def _serialize_phase(phase: PipelinePhase) -> dict:
    return {
        "index": phase.index,
        "phaseType": phase.phaseType,
        "status": phase.status,
        "description": phase.description,
        "estimatedMinutes": phase.estimatedMinutes,
        "cloudCostIncurred": phase.cloudCostIncurred,
        "phaseConfig": phase.phaseConfig,
        "configLocked": phase.configLocked,
        "deploymentFormat": phase.deploymentFormat,
        "metrics": phase.metrics,
        "populationCostSummary": phase.populationCostSummary,
        "artifacts": phase.artifacts,
        "completedAt": phase.completedAt,
    }


async def create_pipeline(
    db: AsyncSession,
    user: User,
    *,
    name: str,
    description: str,
    criticality: Criticality,
    modelTier: AgentModelTier,
    teacherModel: TeacherModelOption,
    teacherApiKey: str,
    budget: float,
    modelClass: str | None,
    agentModel: str | None = None,
    taskProfile: TaskProfile | None = None,
) -> Pipeline:
    # Il modello scelto nel wizard per il tier, oppure il default del tier
    # (StudentModelNotAvailableError se non è nel catalogo o il tier è vuoto).
    student_model = await resolve_student_model(db, modelTier, agentModel)

    slug = _slugify(name)
    pipeline_id = slug
    if not slug or await db.get(Pipeline, slug) is not None:
        pipeline_id = f"{slug or 'pipeline'}-{int(datetime.now(timezone.utc).timestamp() * 1000)}"

    if modelClass is None:
        # Nessuna classe indicata: ne creiamo una nuova a variante singola (il
        # modello stesso, senza popolazione), pronta per essere eventualmente
        # ampliata nella fase di Popolazione.
        model_class = ModelClass(
            id=f"class-{pipeline_id}",
            recommendedSize=1,
            size=1,
            mergeStatus=MergeStatus.completed,
        )
        db.add(model_class)
    else:
        model_class = await db.get(ModelClass, modelClass)
        if model_class is None:
            raise ModelClassNotFoundError(modelClass)

    pipeline = Pipeline(
        id=pipeline_id,
        name=name.strip(),
        description=description.strip(),
        modelClass=model_class.id,
        currentPhaseIndex=0,
        criticality=criticality,
        agentModel=student_model.id,
        agentModelInfo=snapshot_for(student_model),
        teacherModel=TEACHER_MODEL_DISPLAY_NAME[teacherModel],
        budget=budget,
        teacherApiKeyEncrypted=encrypt_secret(teacherApiKey),
        taskProfile=taskProfile.model_dump() if taskProfile else None,
    )
    db.add(pipeline)

    default_configs_result = await db.execute(select(PhaseTypeDefaultConfig))
    default_config_by_type = {row.phaseType: row.config for row in default_configs_result.scalars().all()}

    for index, phase_type in enumerate(PIPELINE_PHASES):
        db.add(
            PipelinePhase(
                id=str(uuid4()),
                pipeline=pipeline_id,
                index=index,
                phaseType=phase_type,
                status=PipelinePhaseStatus.todo,
                phaseConfig=dict(default_config_by_type.get(phase_type, {})),
            )
        )

    user.ownedPipelines = [*user.ownedPipelines, pipeline_id]

    await db.commit()
    await db.refresh(pipeline)
    return pipeline


async def get_pipeline_detail(db: AsyncSession, pipeline_id: str) -> dict | None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        return None

    # Solo le 9 fasi: l'analisi preliminare (indice -1) ha la sua API (lib.student_trial).
    phases_result = await db.execute(
        select(PipelinePhase)
        .where(PipelinePhase.pipeline == pipeline_id, PipelinePhase.index >= 0)
        .order_by(PipelinePhase.index)
    )
    phases = [_serialize_phase(phase) for phase in phases_result.scalars().all()]

    detail = {
        "id": pipeline.id,
        "name": pipeline.name,
        "description": pipeline.description,
        "currentPhaseIndex": pipeline.currentPhaseIndex,
        "phases": phases,
        "criticality": pipeline.criticality,
        "agentModel": pipeline.agentModel,
        "teacherModel": pipeline.teacherModel,
        "budget": pipeline.budget,
        "taskProfile": profile_for(pipeline.taskProfile, pipeline.description),
    }

    # Il frontend si aspetta modelClass solo dopo che la fase Popolazione è stata
    # avviata con più di una variante: la classe "placeholder" a variante singola
    # creata di default alla creazione della pipeline resta invisibile qui.
    model_class = await db.get(ModelClass, pipeline.modelClass)
    if model_class is not None and model_class.size > 1:
        detail["modelClass"] = {
            "id": model_class.id,
            "recommendedSize": model_class.recommendedSize,
            "size": model_class.size,
            "mergeStatus": model_class.mergeStatus,
        }

    return detail


async def update_task_profile(db: AsyncSession, user: User, pipeline_id: str, profile: TaskProfile) -> dict:
    """Sostituisce il profilo del compito; vale per i run che partono dopo."""
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)
    pipeline.taskProfile = profile.model_dump()
    pipeline.updatedAt = datetime.now(timezone.utc)
    await db.commit()
    return profile_for(pipeline.taskProfile, pipeline.description)


async def delete_pipeline(db: AsyncSession, user: User, pipeline_id: str) -> None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    model_class_id = pipeline.modelClass

    other_pipelines_result = await db.execute(
        select(Pipeline.id).where(Pipeline.modelClass == model_class_id, Pipeline.id != pipeline_id)
    )
    is_only_pipeline_in_class = other_pipelines_result.first() is None

    jobs_result = await db.execute(select(Job).where(Job.pipeline == pipeline_id))
    jobs = list(jobs_result.scalars().all())
    jobs_to_stop = [job for job in jobs if may_have_live_run(job)]
    # File dei run da cancellare: di tutti i job. Anche quelli cloud hanno una
    # cartella locale (risultati e log scaricati) e i file nel bucket, che
    # lib.tasks.purge_run cancella entrambi.
    jobs_to_purge = list(jobs)

    await db.execute(delete(PipelineCorpusDocument).where(PipelineCorpusDocument.pipeline == pipeline_id))
    await db.execute(delete(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id))
    await db.execute(delete(PipelineTool).where(PipelineTool.pipeline == pipeline_id))
    await db.execute(delete(AgentAccess).where(AgentAccess.agentPipeline == pipeline_id))
    # I job si conservano come storia della pipeline, ma senza la pipeline non
    # hanno più senso: e siccome l'id deriva dal nome, una pipeline ricreata
    # con lo stesso nome li erediterebbe (es. un job 'completed' su una fase
    # ancora 'todo').
    await db.execute(delete(Job).where(Job.pipeline == pipeline_id))
    await db.delete(pipeline)

    if is_only_pipeline_in_class:
        model_class = await db.get(ModelClass, model_class_id)
        if model_class is not None:
            await db.delete(model_class)

    user.ownedPipelines = [pid for pid in user.ownedPipelines if pid != pipeline_id]

    await db.commit()

    # Dopo il commit, come i file qui sotto: se la cancellazione fallisse, i
    # run devono continuare. Import differito: lib.tasks importa (tramite
    # lib.population) da questo modulo.
    from lib.tasks import enqueue_cancel_run, enqueue_purge_run

    for job in jobs_to_stop:
        enqueue_cancel_run(job)
    for job in jobs_to_purge:
        enqueue_purge_run(job)

    # I file su storage non fanno parte della transazione db: li ripuliamo solo
    # dopo che la cancellazione dei metadati è andata a buon fine.
    await get_corpus_storage().delete_pipeline_corpus(pipeline_id)


async def update_phase_config(
    db: AsyncSession,
    user: User,
    pipeline_id: str,
    phase_index: int,
    config: dict[str, str | int | float],
    make_default: bool,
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
    if phase.configLocked:
        raise PhaseConfigLockedError((pipeline_id, phase_index))

    phase.phaseConfig = config

    # "Rendi default per le prossime pipeline": aggiorna solo il default globale
    # per questo tipo di fase — non tocca altre pipeline già esistenti, solo
    # quelle create da qui in avanti (vedi create_pipeline).
    if make_default:
        default_config = await db.get(PhaseTypeDefaultConfig, phase.phaseType)
        if default_config is None:
            db.add(PhaseTypeDefaultConfig(phaseType=phase.phaseType, config=dict(config)))
        else:
            default_config.config = dict(config)

    await db.commit()
    await db.refresh(phase)
    return _serialize_phase(phase)


async def advance_phase(db: AsyncSession, user: User, pipeline_id: str, phase_index: int) -> None:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)

    phases_result = await db.execute(select(PipelinePhase).where(PipelinePhase.pipeline == pipeline_id))
    phases_by_index = {p.index: p for p in phases_result.scalars().all()}
    phase = phases_by_index.get(phase_index)
    if phase is None:
        raise PhaseNotFoundError((pipeline_id, phase_index))
    if phase.status != PipelinePhaseStatus.gate_passed:
        raise PhaseNotReadyError((pipeline_id, phase_index))

    phase.status = PipelinePhaseStatus.completed

    next_phase = phases_by_index.get(phase_index + 1)
    if next_phase is not None:
        # Popolazione e Deployment hanno una loro schermata di setup che parte
        # subito; le fasi "semplici" restano 'todo' finché l'utente non preme
        # esplicitamente "Avvia fase".
        is_special_phase = next_phase.phaseType not in SIMPLE_START_PHASE_TYPES
        next_phase.status = PipelinePhaseStatus.in_progress if is_special_phase else PipelinePhaseStatus.todo
        next_phase.estimatedMinutes = 25
        pipeline.currentPhaseIndex = phase_index + 1

    await db.commit()
