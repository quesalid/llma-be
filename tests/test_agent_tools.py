import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import lib.pipelines as pipelines
from lib.db import Base
from lib.models import AgentModelTier, Criticality, Job, JobStatus, PluginType, StudentModelEntry, User
from lib.task_profile import TaskProfile
from lib.tools import agents, registry
from lib.tools.agents import AgentError


@pytest.fixture
def run(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    session = async_sessionmaker(engine, expire_on_commit=False)

    def runner(scenario):
        async def wrapped():
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            async with session() as db:
                db.add(StudentModelEntry(id="org/small-instruct", tier=AgentModelTier.fast, paramsBillion=3.8))
                await db.commit()
                return await scenario(db)
        return asyncio.run(wrapped())

    return runner


async def user(db, email):
    u = User(email=email, hashed_password="", name=email.split("@")[0])
    db.add(u)
    await db.commit()
    return u


async def agent(db, owner, name, purpose="", published=True):
    pipeline = await pipelines.create_pipeline(
        db, owner, name=name, description="", criticality=Criticality.low, modelTier=AgentModelTier.fast,
        teacherModel=pipelines.TeacherModelOption.gpt_4o, teacherApiKey="k", budget=10, modelClass=None,
        taskProfile=TaskProfile(purpose=purpose or f"agente {name}"),
    )
    if published:
        await publish(db, pipeline.id)
    return pipeline


async def publish(db, pipeline_id, job_id=None):
    """Un Deployment concluso: il precedente (se c'è) passa ad archiviato, come quando la fase riparte."""
    for job in (await db.execute(Job.__table__.select().where(Job.pipeline == pipeline_id))).all():
        current = await db.get(Job, job.id)
        current.status = JobStatus.archived
    db.add(Job(id=job_id or f"deploy-{pipeline_id}", name="deploy", status=JobStatus.completed,
               pluginType=PluginType.deployment, pipeline=pipeline_id, phaseIndex=agents.DEPLOYMENT_INDEX,
               createdAt=datetime.now(timezone.utc) + timedelta(seconds=len(job_id or ""))))
    await db.commit()


def test_another_users_agent_needs_consent_which_can_be_revoked(run):
    async def scenario(db):
        alice, bruno = await user(db, "alice@x.it"), await user(db, "bruno@x.it")
        tecnico = await agent(db, alice, "Supporto tecnico", "Supporto sulle pompe di calore Idra")
        await agent(db, alice, "Bozza", published=False)
        # Un agente che scrive (apre ticket) rende "write" anche chi gli delega.
        ticket = await registry.create_tool(db, alice, registry.ToolSpec(
            name="apri_ticket", description="Apre un ticket", effect="write",
            executor={"kind": "http", "url": "https://h.example.com/t"}))
        await registry.set_pipeline_tools(db, alice, tecnico.id, [ticket["id"]])
        mio = await agent(db, bruno, "Assistente Bruno")
        steps = {"directory": await agents.directory(db, bruno)}
        with pytest.raises(AgentError) as error:
            await registry.create_agent_tool(db, bruno, tecnico.id)
        steps["before"] = error.value.code
        request = await agents.request_access(db, bruno, tecnico.id, "Per il servizio clienti")
        with pytest.raises(AgentError):
            await agents.decide_access(db, bruno, request["id"], "approve")  # solo il proprietario
        steps["incoming"] = [r["requester"] for r in (await agents.access_requests(db, alice))["incoming"]]
        await agents.decide_access(db, alice, request["id"], "approve")
        tool = await registry.create_agent_tool(db, bruno, tecnico.id)
        attached = await registry.set_pipeline_tools(db, bruno, mio.id, [tool["id"]])
        await agents.decide_access(db, alice, request["id"], "revoke")
        steps["after_revoke"] = [t["agentStatus"] for t in await registry.pipeline_tools(db, bruno, mio.id)]
        with pytest.raises(AgentError) as error:
            await registry.set_pipeline_tools(db, bruno, mio.id, [tool["id"]])
        steps["reattach"] = error.value.code
        return steps, tool, attached

    steps, tool, attached = run(scenario)

    listed = {a["name"]: a for a in steps["directory"]}
    assert set(listed) == {"Supporto tecnico", "Assistente Bruno"}  # la bozza non è pubblicata
    assert listed["Supporto tecnico"]["access"] is None and listed["Assistente Bruno"]["access"] == "own"
    assert listed["Supporto tecnico"]["owner"] == "alice" and "corpus" not in listed["Supporto tecnico"]
    assert steps["before"] == "access_required" and steps["incoming"] == ["bruno"]
    assert tool["name"] == "chiedi_supporto_tecnico" and tool["effect"] == "write"
    assert "pompe di calore" in tool["description"] and tool["credentials"] == ["AGENTE_SUPPORTO_TECNICO_URL"]
    assert tool["executor"] == {"kind": "agent", "pipelineId": "supporto-tecnico", "version": "deploy-supporto-tecnico"}
    assert attached[0]["agentStatus"] == "ok"
    assert steps["after_revoke"] == ["revoked"] and steps["reattach"] == "agent_unavailable"


def test_a_new_publication_needs_a_new_consent(run):
    async def scenario(db):
        alice, bruno = await user(db, "alice@x.it"), await user(db, "bruno@x.it")
        tecnico = await agent(db, alice, "Supporto tecnico")
        request = await agents.request_access(db, bruno, tecnico.id)
        await agents.decide_access(db, alice, request["id"], "approve")
        tool = await registry.create_agent_tool(db, bruno, tecnico.id)
        await publish(db, tecnico.id, "deploy-v2")
        status = [t.get("agentStatus") for t in await registry.list_tools(db, bruno)]
        access = {a["name"]: a["access"] for a in await agents.directory(db, bruno)}
        return tool, status, access

    tool, status, access = run(scenario)

    assert status == ["unavailable"] and access["Supporto tecnico"] is None


def test_delegations_have_no_cycles_and_at_most_two_steps(run):
    async def scenario(db):
        alice = await user(db, "alice@x.it")
        a, b, c, d = [await agent(db, alice, name) for name in ("Agente A", "Agente B", "Agente C", "Agente D")]
        ask = {p.id: (await registry.create_agent_tool(db, alice, p.id))["id"] for p in (a, b, c, d)}
        await registry.set_pipeline_tools(db, alice, a.id, [ask[b.id]])  # A → B
        await registry.set_pipeline_tools(db, alice, b.id, [ask[c.id]])  # A → B → C: 2 passaggi
        codes = []
        for pipeline, tools in ((c.id, [ask[a.id]]), (c.id, [ask[d.id]]), (a.id, [ask[a.id]])):
            try:
                await registry.set_pipeline_tools(db, alice, pipeline, tools)
            except AgentError as exc:
                codes.append(exc.code)
        return codes

    # C → A chiude il ciclo; C → D allunga A → B → C → D a 3 passaggi; A → A è un ciclo.
    assert run(scenario) == ["delegation_cycle", "delegation_too_deep", "delegation_cycle"]
