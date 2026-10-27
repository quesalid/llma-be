"""
    Registro degli strumenti: quelli di ogni utente (tabella tools) e quelli
    scelti per ogni pipeline (pipeline_tools).

    - Un utente vede e usa solo i suoi strumenti; uno strumento che chiede a
      un altro agente (lib.tools.agents) è suo anche se l'agente è di un
      altro utente, purché questo abbia dato l'assenso. Gli elenchi
      riportano lo stato di questi strumenti (agentStatus).
    - Ogni modifica incrementa version.
    - Uno strumento usato da una pipeline non si cancella: prima va tolto
      dalla pipeline (ToolInUseError dice da quali).
"""
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.models import Pipeline, PipelineTool, Tool, User
from lib.pipelines import PipelineNotFoundError, PipelineNotOwnedError
from lib.tools import agents
from lib.tools import samples
from lib.tools.catalog import build_from_catalog
from lib.tools.spec import ToolSpec

SPEC_FIELDS = ("name", "description", "parameters", "result", "effect", "executor", "credentials", "source")


class ToolNotFoundError(Exception):
    pass


class ToolNameTakenError(Exception):
    def __init__(self, name: str):
        super().__init__(name)
        self.name = name


class ToolInUseError(Exception):
    def __init__(self, pipelines: list[str]):
        super().__init__(", ".join(pipelines))
        self.pipelines = pipelines


def tool_dict(tool: Tool) -> dict:
    return {
        "id": tool.id,
        **{field: getattr(tool, field) for field in SPEC_FIELDS},
        "version": tool.version,
        "sample": tool.sample,
        "createdAt": tool.createdAt,
        "updatedAt": tool.updatedAt,
    }


def spec_of(tool: Tool) -> ToolSpec:
    return ToolSpec(**{field: getattr(tool, field) for field in SPEC_FIELDS})


async def list_tools(db: AsyncSession, user: User) -> list[dict]:
    result = await db.execute(select(Tool).where(Tool.owner == user.id).order_by(Tool.name))
    return [await _with_status(db, t) for t in result.scalars().all()]


async def create_agent_tool(db: AsyncSession, user: User, pipeline_id: str) -> dict:
    """Lo strumento chiedi_<agente> per un agente pubblicato (AgentError se
    serve l'assenso o l'agente non è pubblicato)."""
    return await create_tool(db, user, await agents.create_agent_tool(db, user, pipeline_id))


async def create_tool(db: AsyncSession, user: User, spec: ToolSpec) -> dict:
    await _check_name_free(db, user, spec.name)
    tool = Tool(id=str(uuid4()), owner=user.id, **spec.model_dump())
    db.add(tool)
    await db.commit()
    return tool_dict(tool)


async def create_tools(db: AsyncSession, user: User, specs: list[ToolSpec]) -> list[dict]:
    """Più strumenti insieme (es. le operazioni scelte di una specifica
    OpenAPI): tutti o nessuno, se un nome è già usato o ripetuto."""
    names = [s.name for s in specs]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise ToolNameTakenError(", ".join(duplicated))
    result = await db.execute(select(Tool.name).where(Tool.owner == user.id, Tool.name.in_(names)))
    taken = sorted(result.scalars().all())
    if taken:
        raise ToolNameTakenError(", ".join(taken))
    tools = [Tool(id=str(uuid4()), owner=user.id, **spec.model_dump()) for spec in specs]
    db.add_all(tools)
    await db.commit()
    return [tool_dict(t) for t in tools]


async def create_from_catalog(db: AsyncSession, user: User, catalog_id: str, config: dict | None) -> dict:
    """CatalogError se la voce non esiste o la configurazione non è valida."""
    return await create_tool(db, user, build_from_catalog(catalog_id, config))


async def update_tool(db: AsyncSession, user: User, tool_id: str, spec: ToolSpec) -> dict:
    tool = await _owned_tool(db, user, tool_id)
    if spec.name != tool.name:
        await _check_name_free(db, user, spec.name)
    for field, value in spec.model_dump().items():
        setattr(tool, field, value)
    tool.version += 1
    tool.updatedAt = datetime.now(timezone.utc)
    await db.commit()
    return tool_dict(tool)


async def delete_tool(db: AsyncSession, user: User, tool_id: str) -> None:
    tool = await _owned_tool(db, user, tool_id)
    result = await db.execute(select(PipelineTool.pipeline).where(PipelineTool.tool == tool.id))
    pipelines = sorted(result.scalars().all())
    if pipelines:
        raise ToolInUseError(pipelines)
    await db.delete(tool)
    await db.commit()
    samples.delete_samples(tool.id)


async def save_sample(db: AsyncSession, user: User, tool_id: str, filename: str, content: bytes) -> dict:
    """Il database d'esempio di uno strumento query_sql (SampleError se non
    va). Nella risposta, emptyTables: tabelle senza dati, che genererà il teacher."""
    tool = await _owned_tool(db, user, tool_id)
    saved, empty = samples.save_sample(tool.id, tool.executor, filename, content)
    tool.sample = saved
    tool.version += 1
    tool.updatedAt = datetime.now(timezone.utc)
    await db.commit()
    return {**await _with_status(db, tool), "emptyTables": empty}


async def delete_sample(db: AsyncSession, user: User, tool_id: str) -> dict:
    tool = await _owned_tool(db, user, tool_id)
    samples.delete_samples(tool.id)
    tool.sample = None
    tool.version += 1
    tool.updatedAt = datetime.now(timezone.utc)
    await db.commit()
    return await _with_status(db, tool)


async def try_tool(db: AsyncSession, user: User, tool_id: str, arguments: dict) -> dict:
    """Prova manuale (lib.tools.trial): letture vere, scritture solo mostrate.
    Le chiamate esterne girano in un thread, fuori dall'event loop."""
    import asyncio

    from lib.tools import trial

    tool = await _owned_tool(db, user, tool_id)
    return await asyncio.to_thread(trial.try_tool, spec_of(tool).model_dump(), arguments,
                                   samples.sample_path(tool.id, tool.sample))


async def pipeline_tools(db: AsyncSession, user: User, pipeline_id: str) -> list[dict]:
    await _owned_pipeline(db, user, pipeline_id)
    result = await db.execute(
        select(Tool).join(PipelineTool, PipelineTool.tool == Tool.id).where(PipelineTool.pipeline == pipeline_id)
        .order_by(Tool.name)
    )
    return [await _with_status(db, t) for t in result.scalars().all()]


async def set_pipeline_tools(db: AsyncSession, user: User, pipeline_id: str, tool_ids: list[str]) -> list[dict]:
    """Sostituisce gli strumenti della pipeline. Nomi duplicati non ammessi:
    il modello li distingue solo per nome."""
    await _owned_pipeline(db, user, pipeline_id)
    tools = [await _owned_tool(db, user, tool_id) for tool_id in dict.fromkeys(tool_ids)]
    names = [t.name for t in tools]
    duplicated = sorted({n for n in names if names.count(n) > 1})
    if duplicated:
        raise ToolNameTakenError(", ".join(duplicated))
    for tool in tools:
        status = await agents.agent_tool_status(db, tool)
        if status not in (None, "ok"):
            raise agents.AgentError("agent_unavailable", f"Lo strumento {tool.name} non è utilizzabile: "
                                    + ("l'assenso è stato revocato." if status == "revoked" else
                                       "l'agente non è più pubblicato in quella versione."))
    await agents.check_delegation(db, pipeline_id, tools)
    await db.execute(delete(PipelineTool).where(PipelineTool.pipeline == pipeline_id))
    for tool in tools:
        db.add(PipelineTool(pipeline=pipeline_id, tool=tool.id))
    await db.commit()
    return [await _with_status(db, t) for t in sorted(tools, key=lambda t: t.name)]


async def pipeline_tool_specs(db: AsyncSession, pipeline_id: str) -> list[dict]:
    """Gli strumenti della pipeline per i runner (RunSpec): spec, versione e
    percorso locale del database d'esempio (query_sql), se c'è."""
    result = await db.execute(
        select(Tool).join(PipelineTool, PipelineTool.tool == Tool.id).where(PipelineTool.pipeline == pipeline_id)
        .order_by(Tool.name)
    )
    specs = []
    for tool in result.scalars().all():
        path = samples.sample_path(tool.id, tool.sample)
        specs.append({**spec_of(tool).model_dump(), "id": tool.id, "version": tool.version,
                      "samplePath": str(path) if path and path.exists() else None})
    return specs


async def _with_status(db: AsyncSession, tool: Tool) -> dict:
    data = tool_dict(tool)
    status = await agents.agent_tool_status(db, tool)
    if status is not None:
        data["agentStatus"] = status
    return data


async def _check_name_free(db: AsyncSession, user: User, name: str) -> None:
    result = await db.execute(select(Tool.id).where(Tool.owner == user.id, Tool.name == name))
    if result.first() is not None:
        raise ToolNameTakenError(name)


async def _owned_tool(db: AsyncSession, user: User, tool_id: str) -> Tool:
    tool = await db.get(Tool, tool_id)
    if tool is None or tool.owner != user.id:
        raise ToolNotFoundError(tool_id)
    return tool


async def _owned_pipeline(db: AsyncSession, user: User, pipeline_id: str) -> Pipeline:
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise PipelineNotFoundError(pipeline_id)
    if pipeline_id not in user.ownedPipelines:
        raise PipelineNotOwnedError(pipeline_id)
    return pipeline
