import asyncio

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import lib.pipelines as pipelines
import lib.tasks as tasks
from lib.db import Base
from lib.models import (
    AgentModelTier,
    ComputeLocation,
    Criticality,
    Job,
    JobStatus,
    PluginType,
    StudentModelEntry,
    User,
)


@pytest.fixture
def session_factory(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")

    async def create_schema():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(create_schema())
    return async_sessionmaker(engine, expire_on_commit=False)


@pytest.fixture
def enqueued(monkeypatch):
    calls: dict[str, list[Job]] = {"cancel": [], "purge": []}
    monkeypatch.setattr(tasks, "enqueue_cancel_run", calls["cancel"].append)
    monkeypatch.setattr(tasks, "enqueue_purge_run", calls["purge"].append)

    class NoCorpusStorage:
        async def delete_pipeline_corpus(self, pipeline_id: str) -> None:
            pass

    monkeypatch.setattr(pipelines, "get_corpus_storage", NoCorpusStorage)
    return calls


def job(
    job_id: str,
    status: JobStatus,
    external_run_id: str | None = None,
    location: ComputeLocation = ComputeLocation.local,
) -> Job:
    return Job(
        id=job_id,
        name=job_id,
        status=status,
        pluginType=PluginType.rag,
        pipeline="to-delete",
        phaseIndex=2,
        location=location,
        externalRunId=external_run_id,
    )


def test_delete_stops_live_runs_purges_their_files_and_removes_all_jobs(session_factory, enqueued):
    async def scenario():
        async with session_factory() as db:
            user = User(email="u@x.it", hashed_password="", name="u")
            db.add(user)
            db.add(StudentModelEntry(id="org/small-instruct", tier=AgentModelTier.fast, paramsBillion=3.8))
            await db.commit()
            await pipelines.create_pipeline(
                db,
                user,
                name="To delete",
                description="",
                criticality=Criticality.low,
                modelTier=pipelines.AgentModelTier.fast,
                teacherModel=pipelines.TeacherModelOption.gpt_4o,
                teacherApiKey="k",
                budget=10,
                modelClass=None,
            )
            db.add_all(
                [
                    job("running", JobStatus.in_progress, "123:1.0"),
                    job("queued", JobStatus.ready),  # submit forse in corso: va fermato comunque
                    job("just-paused", JobStatus.paused, "456:1.0"),
                    job("old-archived", JobStatus.archived),  # nessun run mai partito
                    job("done", JobStatus.completed, "789:1.0"),
                    job("in-cloud", JobStatus.completed, "provider-run-1", ComputeLocation.cloud),
                ]
            )
            await db.commit()

            await pipelines.delete_pipeline(db, user, "to-delete")

            remaining = (await db.execute(select(Job))).scalars().all()
            return remaining

    remaining = asyncio.run(scenario())

    assert remaining == []
    assert sorted(j.id for j in enqueued["cancel"]) == ["just-paused", "queued", "running"]
    # File dei run (adapter, checkpoint, bucket cloud) di tutti i job, anche conclusi.
    assert sorted(j.id for j in enqueued["purge"]) == [
        "done", "in-cloud", "just-paused", "old-archived", "queued", "running"
    ]
