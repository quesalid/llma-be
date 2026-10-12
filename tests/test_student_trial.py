import asyncio

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import lib.pipelines as pipelines
from lib.db import Base
from lib.models import (
    STUDENT_TRIAL_PHASE_INDEX,
    AgentModelTier,
    Criticality,
    PipelinePhase,
    PipelinePhaseStatus,
    PipelinePhaseType,
    StudentModelEntry,
    User,
)
from lib.plugins import get_plugin_for_phase
from lib.student_trial import (
    StudentTrialError,
    choose_student,
    family_key,
    get_student_trial,
    prepare_student_trial,
    propose_candidates,
)

QWEN = [("Qwen/Qwen2.5-0.5B-Instruct", 0.5), ("Qwen/Qwen2.5-1.5B-Instruct", 1.5), ("Qwen/Qwen2.5-3B-Instruct", 3.1),
        ("Qwen/Qwen2.5-7B-Instruct", 7.6), ("Qwen/Qwen2.5-14B-Instruct", 14.8), ("Qwen/Qwen2.5-Coder-7B-Instruct", 7.6),
        ("Qwen/Qwen2.5-7B", 7.6), ("Qwen/Qwen3.8-2.4T-A95B", 2446.2)]


def entries():
    return [StudentModelEntry(id=i, tier=AgentModelTier.fast, paramsBillion=p) for i, p in QWEN]


@pytest.mark.parametrize(
    "model_id, family",
    [
        ("Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-Instruct"),
        ("Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen/Qwen2.5-Coder-Instruct"),
        ("Qwen/Qwen2.5-7B", "Qwen/Qwen2.5"),
        ("Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-A3B"),
    ],
)
def test_family_is_the_name_without_the_size(model_id, family):
    assert family_key(model_id) == family


def test_candidates_are_the_current_size_and_its_neighbours_in_the_family():
    chosen = propose_candidates(entries(), "Qwen/Qwen2.5-3B-Instruct")

    assert [e.id for e in chosen] == ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"]


def test_at_the_edge_of_the_family_both_neighbours_come_from_one_side():
    chosen = propose_candidates(entries(), "Qwen/Qwen2.5-0.5B-Instruct")

    assert [e.paramsBillion for e in chosen] == [0.5, 1.5, 3.1]


@pytest.fixture
def session_factory(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")

    async def create_schema():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(create_schema())
    return async_sessionmaker(engine, expire_on_commit=False)


async def new_pipeline(db) -> User:
    user = User(email="u@x.it", hashed_password="", name="u")
    db.add(user)
    db.add_all(entries())
    await db.commit()
    await pipelines.seed_phase_type_defaults(db)
    await pipelines.create_pipeline(
        db, user, name="Prova", description="", criticality=Criticality.low, modelTier=AgentModelTier.fast,
        teacherModel=pipelines.TeacherModelOption.gpt_4o, teacherApiKey="k", budget=10, modelClass=None,
        agentModel="Qwen/Qwen2.5-3B-Instruct",
    )
    return user


def test_prepare_creates_a_hidden_phase_and_choose_changes_the_student(session_factory):
    async def scenario():
        async with session_factory() as db:
            user = await new_pipeline(db)
            prepared = await prepare_student_trial(db, user, "prova", None)
            trial = (await db.execute(select(PipelinePhase).where(PipelinePhase.index == STUDENT_TRIAL_PHASE_INDEX))).scalar_one()
            detail = await pipelines.get_pipeline_detail(db, "prova")
            spec = get_plugin_for_phase(PipelinePhaseType.student_trial).build_spec(
                type("J", (), {"id": "j", "pipeline": "prova"})(), trial, await db.get(pipelines.Pipeline, "prova")
            )
            chosen = await choose_student(db, user, "prova", "Qwen/Qwen2.5-1.5B-Instruct")
            return prepared, trial, detail, spec, chosen

    prepared, trial, detail, spec, chosen = asyncio.run(scenario())

    assert [c["id"] for c in prepared["trial"]["candidates"]] == [
        "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct"
    ]
    assert trial.status == PipelinePhaseStatus.todo
    assert "chunk_size" in trial.phaseConfig["rag"]  # gli stessi parametri della fase RAG
    # La fase nascosta non compare tra le 9 della pipeline.
    assert len(detail["phases"]) == 9
    # La GPU va scelta per il candidato più grande.
    assert spec.model.id == "Qwen/Qwen2.5-7B-Instruct"
    assert chosen["currentStudent"] == "Qwen/Qwen2.5-1.5B-Instruct"


def test_student_cannot_change_after_distillation_started(session_factory):
    async def scenario():
        async with session_factory() as db:
            user = await new_pipeline(db)
            distillation = (await db.execute(select(PipelinePhase).where(PipelinePhase.index == 0))).scalar_one()
            distillation.status = PipelinePhaseStatus.in_progress
            await db.commit()
            state = await get_student_trial(db, user, "prova")
            with pytest.raises(StudentTrialError):
                await choose_student(db, user, "prova", "Qwen/Qwen2.5-1.5B-Instruct")
            with pytest.raises(StudentTrialError):
                await prepare_student_trial(db, user, "prova", None)
            return state

    assert asyncio.run(scenario())["studentChangeable"] is False


def test_too_large_candidates_are_refused(session_factory):
    async def scenario():
        async with session_factory() as db:
            user = await new_pipeline(db)
            await prepare_student_trial(db, user, "prova", ["Qwen/Qwen3.8-2.4T-A95B"])

    with pytest.raises(StudentTrialError):
        asyncio.run(scenario())


# --- raccomandazione (runner) ------------------------------------------------

trial = pytest.importorskip("lib.runners.student_trial", reason="dipendenze dei runner non installate")


def result(model_id, params, accuracy=1.0, faithfulness=1.0, abstention=1.0, false_abstention=0.0):
    r = trial.CandidateResult(model_id, params, "inference_16bit", accuracy, faithfulness, abstention,
                              false_abstention, 0.05, [], 1.0)
    r.failed = trial.failed_thresholds(r)
    return r


def test_the_smallest_candidate_that_passes_is_recommended():
    results = [
        result("small", 0.5, abstention=0.0),
        result("medium", 3.1),
        result("large", 7.6),
    ]

    recommended, reason = trial.recommend(results)

    assert recommended == "medium"
    assert "large" in reason
    assert results[0].failed == ["abstention"]


def test_without_a_passing_candidate_the_closest_one_is_recommended():
    results = [result("small", 0.5, accuracy=0.5, abstention=0.0), result("large", 7.6, abstention=0.5)]

    recommended, reason = trial.recommend(results)

    assert recommended == "large"
    assert "Nessun candidato" in reason


def test_unmeasured_thresholds_do_not_fail():
    # Senza giudice si misura solo l'accuratezza.
    assert result("m", 3.1, faithfulness=None, abstention=None, false_abstention=None).failed == []


def test_trial_result_counts_answers():
    answers = [
        {"unanswerable": False, "correct": True, "confidence": 0.9, "abstained": False, "faithful": True},
        {"unanswerable": False, "correct": False, "confidence": 0.6, "abstained": True, "faithful": True},
        {"unanswerable": True, "correct": True, "confidence": 0.5, "abstained": True, "faithful": True},
        {"unanswerable": True, "correct": False, "confidence": 0.9, "abstained": False, "faithful": False},
    ]

    r = trial.trial_result(trial.StudentModel("m", "m", 3.1), "inference_16bit", answers, 12.0)

    assert (r.accuracy, r.faithfulness, r.abstention, r.falseAbstention) == (0.5, 0.75, 0.5, 0.5)
    assert set(r.failed) == {"accuracy", "faithfulness", "abstention", "falseAbstention"}
