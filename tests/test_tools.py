import asyncio

import pytest
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import lib.pipelines as pipelines
from lib.db import Base
from lib.models import AgentModelTier, Criticality, PipelineTool, StudentModelEntry, User
from lib.tools import registry
from lib.tools.catalog import CATALOG, CatalogError, build_from_catalog, catalog_entries
from lib.tools.spec import ToolSpec


def manual(**overrides) -> ToolSpec:
    data = {
        "name": "apri_ticket",
        "description": "Apre un ticket nel sistema di assistenza.",
        "parameters": {"type": "object", "properties": {"titolo": {"type": "string"}}, "required": ["titolo"]},
        "effect": "write",
        "executor": {"kind": "http", "method": "POST", "url": "https://helpdesk.example.com/api/tickets"},
        "credentials": ["HELPDESK_TOKEN"],
    }
    return ToolSpec(**{**data, **overrides})


# --- formato -----------------------------------------------------------------

def test_a_valid_tool_becomes_an_openai_function():
    tool = manual()

    assert tool.as_function() == {"type": "function", "function": {
        "name": "apri_ticket", "description": "Apre un ticket nel sistema di assistenza.", "parameters": tool.parameters}}


@pytest.mark.parametrize("overrides, message", [
    ({"name": "Apri Ticket"}, "snake_case"),
    ({"parameters": {"type": "object", "properties": {"x": {"type": "stringa"}}}}, "JSON Schema"),
    ({"parameters": {"type": "array"}}, '"object"'),
    ({"effect": "delete"}, "effect"),
    ({"executor": {"kind": "ftp"}}, "executor.kind"),
    ({"executor": {"kind": "http", "url": "helpdesk.example.com"}}, "executor.url"),
    ({"credentials": ["sk-abc123segreto"]}, "variabili d'ambiente"),
])
def test_invalid_tools_are_rejected(overrides, message):
    with pytest.raises(ValidationError) as error:
        manual(**overrides)

    assert message in str(error.value)


# --- catalogo ----------------------------------------------------------------

def test_every_catalog_entry_builds_a_valid_tool_with_its_defaults():
    configs = {"query_sql": {"allowed_tables": ["ordini"]}, "richiesta_http": {"allowed_domains": ["api.example.com"]}}

    tools = {e["id"]: build_from_catalog(e["id"], configs.get(e["id"])) for e in catalog_entries()}

    assert set(tools) == set(CATALOG) == {"cerca_documenti", "query_sql", "email", "richiesta_http", "calcolo"}
    assert all("build" not in e for e in catalog_entries())
    assert "ordini" in tools["query_sql"].description and tools["query_sql"].credentials == ["SQL_DATABASE_URL"]


def test_catalog_configuration_decides_name_effect_and_limits():
    draft = build_from_catalog("email", {"allowed_domains": ["nordica.it"]})
    send = build_from_catalog("email", {"mode": "invio"})
    get_only = build_from_catalog("richiesta_http", {"allowed_domains": ["api.example.com"]})
    post = build_from_catalog("richiesta_http", {"allowed_domains": ["api.example.com"], "allowed_methods": ["GET", "POST"]})

    assert (draft.name, draft.effect) == ("prepara_email", "write") and "nordica.it" in draft.description
    assert (send.name, send.effect) == ("invia_email", "irreversible") and "conferma" in send.description
    assert get_only.effect == "read" and post.effect == "write"


@pytest.mark.parametrize("catalog_id, config, message", [
    ("fax", {}, "inesistente"),
    ("query_sql", {}, "allowed_tables"),
    ("query_sql", {"allowed_tables": ["t"], "connection_env": "postgres://utente:password@host/db"}, "connection_env"),
    ("email", {"mode": "pubblica"}, "mode"),
    ("calcolo", {"precisione": 3}, "configurazione"),
])
def test_invalid_catalog_configurations_are_explained(catalog_id, config, message):
    with pytest.raises(CatalogError) as error:
        build_from_catalog(catalog_id, config)

    assert message in str(error.value)


# --- registro ----------------------------------------------------------------

@pytest.fixture
def db_factory(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")

    async def create_schema():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(create_schema())
    return async_sessionmaker(engine, expire_on_commit=False)


async def _user_with_pipeline(db, email="u@x.it"):
    user = User(email=email, hashed_password="", name="u")
    db.add(user)
    if await db.get(StudentModelEntry, "org/small-instruct") is None:
        db.add(StudentModelEntry(id="org/small-instruct", tier=AgentModelTier.fast, paramsBillion=3.8))
    await db.commit()
    pipeline = await pipelines.create_pipeline(
        db, user, name=f"Agente {email}", description="", criticality=Criticality.low,
        modelTier=pipelines.AgentModelTier.fast, teacherModel=pipelines.TeacherModelOption.gpt_4o,
        teacherApiKey="k", budget=10, modelClass=None,
    )
    return user, pipeline


def test_tools_are_created_versioned_and_attached_to_a_pipeline(db_factory):
    async def scenario():
        async with db_factory() as db:
            user, pipeline = await _user_with_pipeline(db)
            ticket = await registry.create_tool(db, user, manual())
            calc = await registry.create_from_catalog(db, user, "calcolo", {})
            with pytest.raises(registry.ToolNameTakenError):
                await registry.create_tool(db, user, manual())
            updated = await registry.update_tool(db, user, ticket["id"], manual(description="Apre un ticket urgente."))
            attached = await registry.set_pipeline_tools(db, user, pipeline.id, [ticket["id"], calc["id"], calc["id"]])
            specs = await registry.pipeline_tool_specs(db, pipeline.id)
            return updated, attached, specs, await registry.list_tools(db, user)

    updated, attached, specs, listed = asyncio.run(scenario())

    assert updated["version"] == 2 and updated["description"] == "Apre un ticket urgente."
    assert [t["name"] for t in attached] == ["apri_ticket", "calcolo"]
    assert [(s["name"], s["version"]) for s in specs] == [("apri_ticket", 2), ("calcolo", 1)]
    assert len(listed) == 2


def test_tools_of_other_users_are_invisible_and_used_tools_are_not_deleted(db_factory):
    async def scenario():
        async with db_factory() as db:
            owner, pipeline = await _user_with_pipeline(db)
            other, _ = await _user_with_pipeline(db, "altro@x.it")
            ticket = await registry.create_tool(db, owner, manual())
            await registry.set_pipeline_tools(db, owner, pipeline.id, [ticket["id"]])
            errors = []
            for call in (lambda: registry.update_tool(db, other, ticket["id"], manual()),
                         lambda: registry.set_pipeline_tools(db, other, pipeline.id, [ticket["id"]]),
                         lambda: registry.delete_tool(db, owner, ticket["id"])):
                try:
                    await call()
                except Exception as exc:  # noqa: BLE001 - si confrontano i tipi
                    errors.append(type(exc).__name__)
            await pipelines.delete_pipeline(db, owner, pipeline.id)
            links = (await db.execute(select(PipelineTool))).scalars().all()
            await registry.delete_tool(db, owner, ticket["id"])
            return errors, links, await registry.list_tools(db, other), await registry.list_tools(db, owner)

    errors, links, others_tools, remaining = asyncio.run(scenario())

    assert errors == ["ToolNotFoundError", "PipelineNotOwnedError", "ToolInUseError"]
    assert links == []  # la pipeline cancellata non lascia collegamenti
    assert others_tools == [] and remaining == []
