import asyncio

import pytest
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import lib.pipelines as pipelines
from lib.db import Base
from lib.models import AgentModelTier, Criticality, Job, PipelinePhase, PipelinePhaseType, StudentModelEntry, User
from lib.plugins import get_plugin_for_phase
from lib.runners.files import spec_from_dict, spec_to_dict
from lib.task_profile import TaskProfile, profile_for, profile_prompt


@pytest.fixture
def session_factory(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")

    async def create_schema():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(create_schema())
    return async_sessionmaker(engine, expire_on_commit=False)


async def _create(db, profile: TaskProfile | None):
    user = User(email="u@x.it", hashed_password="", name="u")
    db.add(user)
    db.add(StudentModelEntry(id="org/small-instruct", tier=AgentModelTier.fast, paramsBillion=3.8))
    await db.commit()
    pipeline = await pipelines.create_pipeline(
        db, user, name="Assistente", description="Risponde sulle procedure interne", criticality=Criticality.low,
        modelTier=pipelines.AgentModelTier.fast, teacherModel=pipelines.TeacherModelOption.gpt_4o,
        teacherApiKey="k", budget=10, modelClass=None, taskProfile=profile,
    )
    return user, pipeline


def test_pipeline_without_a_profile_uses_its_description_as_purpose(session_factory):
    async def scenario():
        async with session_factory() as db:
            _, pipeline = await _create(db, None)
            return await pipelines.get_pipeline_detail(db, pipeline.id)

    profile = asyncio.run(scenario())["taskProfile"]

    assert profile == {"purpose": "Risponde sulle procedure interne", "audience": "", "language": "it",
                       "exampleRequests": []}


def test_profile_is_saved_updated_and_reaches_the_runner(session_factory):
    async def scenario():
        async with session_factory() as db:
            user, pipeline = await _create(db, TaskProfile(purpose="Supporto tecnico", audience="installatori",
                                                           exampleRequests=["  Come resetto l'inverter?  ", ""]))
            created = (await pipelines.get_pipeline_detail(db, pipeline.id))["taskProfile"]
            updated = await pipelines.update_task_profile(
                db, user, pipeline.id, TaskProfile(purpose="Supporto tecnico", language="en"))
            phase = PipelinePhase(index=0, phaseType=PipelinePhaseType.distillation, phaseConfig={})
            spec = get_plugin_for_phase(PipelinePhaseType.distillation).build_spec(
                Job(id="j", pipeline=pipeline.id), phase, pipeline)
            return created, updated, spec

    created, updated, spec = asyncio.run(scenario())

    assert created["exampleRequests"] == ["Come resetto l'inverter?"]
    assert updated["language"] == "en" and updated["exampleRequests"] == []
    assert spec.task_profile == updated
    assert spec_from_dict(spec_to_dict(spec)).task_profile == updated


def test_invalid_profiles_are_rejected():
    with pytest.raises(ValidationError):
        TaskProfile(language="klingon")
    with pytest.raises(ValidationError):
        TaskProfile(exampleRequests=[f"r{i}" for i in range(21)])


def test_profile_prompt_lists_what_the_user_said():
    text = profile_prompt(profile_for({"purpose": "Supporto", "language": "en",
                                       "exampleRequests": ["Come resetto l'inverter?"]}, ""))

    assert "Compito dell'agente: Supporto" in text
    assert "Lingua delle risposte: inglese" in text
    assert "- Come resetto l'inverter?" in text
    assert "Chi lo usa" not in text
    assert profile_prompt(None) == ""


def test_spec_written_before_the_profile_still_reads():
    data = {"job_id": "j", "pipeline_id": "p", "phase_type": "rag", "config": {},
            "model": {"id": "m", "hf_repo": "m", "params_billion": 1.0}}

    assert spec_from_dict(data).task_profile is None
