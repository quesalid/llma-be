"""
    Altri agenti come strumenti (piano "Agente con strumenti", A4).

    - Agente pubblicato: una pipeline con il Deployment concluso; la
      versione è il job di Deployment corrente. Se il Deployment si rifà, la
      versione cambia e gli strumenti legati alla precedente risultano non
      più disponibili.
    - Elenco (directory): tutti gli agenti pubblicati, con nome, proprietario
      e profilo del compito; mai corpus, dati o configurazione.
    - Agenti propri: si usano subito. Agenti di altri utenti: serve una
      richiesta (AgentAccess) che il proprietario approva; può rifiutarla o
      revocarla in ogni momento. L'assenso vale per la versione richiesta.
    - Strumento chiedi_<agente> (create_agent_tool): parametro "richiesta",
      descrizione dallo scopo dell'agente, effetto pari al più forte tra gli
      strumenti dell'agente (chi delega una scrittura scrive), esecutore
      "agent" (pipelineId, version) e il nome della variabile con l'indirizzo
      del pacchetto pubblicato.
    - Stato di uno strumento agente (agent_tool_status): "ok", "revoked"
      (assenso revocato o rifiutato), "unavailable" (versione non più
      pubblicata o pipeline cancellata). Le pipeline che lo usano lo vedono
      nei loro strumenti.
    - Deleghe tra pipeline (check_delegation): nessun ciclo e al massimo
      MAX_DELEGATION_DEPTH passaggi (A chiede a B che chiede a C).
"""
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.models import (
    PIPELINE_PHASES,
    AgentAccess,
    Job,
    JobStatus,
    Pipeline,
    PipelinePhaseType,
    PipelineTool,
    Tool,
    User,
)
from lib.task_profile import profile_for
from lib.tools.spec import EFFECTS, ToolSpec, snake_name

DEPLOYMENT_INDEX = PIPELINE_PHASES.index(PipelinePhaseType.deployment)
MAX_DELEGATION_DEPTH = 2
ACCESS_ACTIONS = {"approve": "approved", "reject": "rejected", "revoke": "revoked"}


class AgentError(Exception):
    """Operazione non consentita (messaggio per l'utente); code per l'API."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


async def published_version(db: AsyncSession, pipeline_id: str) -> Job | None:
    """Il job di Deployment corrente, se concluso: la versione pubblicata."""
    result = await db.execute(
        select(Job).where(Job.pipeline == pipeline_id, Job.phaseIndex == DEPLOYMENT_INDEX,
                          Job.status == JobStatus.completed).order_by(Job.createdAt.desc())
    )
    return result.scalars().first()


async def directory(db: AsyncSession, user: User) -> list[dict]:
    owners = await _owners(db)
    out = []
    for pipeline in (await db.execute(select(Pipeline).order_by(Pipeline.name))).scalars().all():
        version = await published_version(db, pipeline.id)
        if version is None:
            continue
        owner = owners.get(pipeline.id)
        profile = profile_for(pipeline.taskProfile, pipeline.description)
        access = "own" if owner and owner.id == user.id else await _access_status(db, user, pipeline.id, version.id)
        out.append({
            "pipelineId": pipeline.id, "name": pipeline.name, "owner": owner.name if owner else None,
            "purpose": profile["purpose"], "audience": profile["audience"], "language": profile["language"],
            "version": version.id, "publishedAt": version.createdAt, "access": access,
        })
    return out


async def request_access(db: AsyncSession, user: User, pipeline_id: str, message: str = "") -> dict:
    pipeline, version, owner = await _published(db, pipeline_id)
    if owner is not None and owner.id == user.id:
        raise AgentError("own_agent", "È un tuo agente: puoi usarlo senza richiesta.")
    status = await _access_status(db, user, pipeline_id, version.id)
    if status in ("pending", "approved"):
        raise AgentError("already_requested", "Hai già una richiesta per questa versione dell'agente.")
    access = AgentAccess(id=str(uuid4()), agentPipeline=pipeline_id, version=version.id, requester=user.id,
                         message=message.strip()[:1000])
    db.add(access)
    await db.commit()
    return await _access_dict(db, access)


async def access_requests(db: AsyncSession, user: User) -> dict:
    """{"incoming": richieste sui miei agenti, "outgoing": le mie richieste}."""
    rows = (await db.execute(select(AgentAccess).order_by(AgentAccess.requestedAt.desc()))).scalars().all()
    owned = set(user.ownedPipelines)
    return {
        "incoming": [await _access_dict(db, a) for a in rows if a.agentPipeline in owned],
        "outgoing": [await _access_dict(db, a) for a in rows if a.requester == user.id],
    }


async def decide_access(db: AsyncSession, user: User, access_id: str, action: str) -> dict:
    """approve/reject (su una richiesta in attesa) e revoke (su una approvata)
    spettano al proprietario dell'agente; cancel al richiedente, finché è in attesa."""
    access = await db.get(AgentAccess, access_id)
    if access is None:
        raise AgentError("not_found", "Richiesta inesistente.")
    if action == "cancel":
        if access.requester != user.id or access.status != "pending":
            raise AgentError("not_allowed", "Si può ritirare solo una propria richiesta ancora in attesa.")
        await db.delete(access)
        await db.commit()
        return {"id": access_id, "status": "cancelled"}
    if action not in ACCESS_ACTIONS:
        raise AgentError("not_allowed", f"Azione sconosciuta: {action}.")
    if access.agentPipeline not in user.ownedPipelines:
        raise AgentError("not_allowed", "Solo il proprietario dell'agente decide sulle richieste.")
    expected = "approved" if action == "revoke" else "pending"
    if access.status != expected:
        raise AgentError("not_allowed", f"Impossibile: la richiesta è nello stato {access.status}.")
    access.status = ACCESS_ACTIONS[action]
    access.decidedAt = datetime.now(timezone.utc)
    await db.commit()
    return await _access_dict(db, access)


async def create_agent_tool(db: AsyncSession, user: User, pipeline_id: str) -> ToolSpec:
    """Lo strumento chiedi_<agente> per la versione pubblicata corrente:
    agente proprio o con assenso approvato. Lo crea il chiamante (registry)."""
    pipeline, version, owner = await _published(db, pipeline_id)
    own = owner is not None and owner.id == user.id
    if not own and await _access_status(db, user, pipeline_id, version.id) != "approved":
        raise AgentError("access_required", "Serve l'assenso del proprietario per usare questo agente.")
    profile = profile_for(pipeline.taskProfile, pipeline.description)
    effects = [t.effect for t in await _pipeline_tools(db, pipeline_id)]
    effect = max(effects, key=EFFECTS.index) if effects else "read"
    slug = snake_name(pipeline.name)
    purpose = profile["purpose"] or pipeline.name
    return ToolSpec(
        name=f"chiedi_{slug}"[:64],
        description=(f"Chiede all'agente «{pipeline.name}», specializzato in: {purpose}. "
                     "Usalo per le richieste di questo ambito; passagli la richiesta completa, con i dati che servono, "
                     "perché non conosce la conversazione.")[:2000],
        parameters={"type": "object", "properties": {
            "richiesta": {"type": "string", "description": "la richiesta per l'agente, autosufficiente"}},
            "required": ["richiesta"]},
        result={"type": "string"},
        effect=effect,
        executor={"kind": "agent", "pipelineId": pipeline_id, "version": version.id},
        credentials=[f"AGENTE_{slug.upper()}_URL"[:128]],
        source="agent",
    )


async def agent_tool_status(db: AsyncSession, tool: Tool) -> str | None:
    """None per gli strumenti che non sono agenti."""
    if tool.executor.get("kind") != "agent":
        return None
    pipeline_id, version = tool.executor.get("pipelineId"), tool.executor.get("version")
    current = await published_version(db, pipeline_id)
    if current is None or current.id != version:
        return "unavailable"
    owners = await _owners(db)
    owner = owners.get(pipeline_id)
    if owner is not None and owner.id == tool.owner:
        return "ok"
    user = await db.get(User, tool.owner)
    return "ok" if user and await _access_status(db, user, pipeline_id, version) == "approved" else "revoked"


async def check_delegation(db: AsyncSession, pipeline_id: str, tools: list[Tool]) -> None:
    """Con questi strumenti per pipeline_id, le deleghe tra pipeline restano
    senza cicli e non più lunghe di MAX_DELEGATION_DEPTH passaggi."""
    edges: dict[str, set[str]] = {}
    rows = await db.execute(select(PipelineTool.pipeline, Tool.executor).join(Tool, PipelineTool.tool == Tool.id))
    for source, executor in rows.all():
        if source != pipeline_id and (executor or {}).get("kind") == "agent":
            edges.setdefault(source, set()).add(executor.get("pipelineId"))
    edges[pipeline_id] = {t.executor.get("pipelineId") for t in tools if t.executor.get("kind") == "agent"}

    def longest(node: str, path: tuple[str, ...]) -> int:
        if node in path:
            raise AgentError("delegation_cycle", "Le deleghe tra agenti formerebbero un ciclo: "
                                                 + " → ".join([*path, node]) + ".")
        return max((1 + longest(nxt, (*path, node)) for nxt in edges.get(node, ())), default=0)

    for start in list(edges):
        if longest(start, ()) > MAX_DELEGATION_DEPTH:
            raise AgentError("delegation_too_deep", f"Al massimo {MAX_DELEGATION_DEPTH} passaggi di delega tra agenti "
                                                    f"(a partire da {start}).")


async def _published(db: AsyncSession, pipeline_id: str) -> tuple[Pipeline, Job, User | None]:
    pipeline = await db.get(Pipeline, pipeline_id)
    version = await published_version(db, pipeline_id) if pipeline else None
    if pipeline is None or version is None:
        raise AgentError("not_published", "L'agente non esiste o non è pubblicato (Deployment non concluso).")
    return pipeline, version, (await _owners(db)).get(pipeline_id)


async def _owners(db: AsyncSession) -> dict[str, User]:
    owners: dict[str, User] = {}
    for user in (await db.execute(select(User))).scalars().all():
        for pipeline_id in user.ownedPipelines or []:
            owners[pipeline_id] = user
    return owners


async def _access_status(db: AsyncSession, user: User, pipeline_id: str, version: str) -> str | None:
    result = await db.execute(
        select(AgentAccess.status).where(AgentAccess.agentPipeline == pipeline_id, AgentAccess.version == version,
                                         AgentAccess.requester == user.id).order_by(AgentAccess.requestedAt.desc())
    )
    return result.scalars().first()


async def _pipeline_tools(db: AsyncSession, pipeline_id: str) -> list[Tool]:
    result = await db.execute(select(Tool).join(PipelineTool, PipelineTool.tool == Tool.id)
                              .where(PipelineTool.pipeline == pipeline_id))
    return list(result.scalars().all())


async def _access_dict(db: AsyncSession, access: AgentAccess) -> dict:
    pipeline = await db.get(Pipeline, access.agentPipeline)
    requester = await db.get(User, access.requester)
    return {
        "id": access.id, "agentPipeline": access.agentPipeline, "agentName": pipeline.name if pipeline else None,
        "version": access.version, "requester": requester.name if requester else None,
        "requesterEmail": requester.email if requester else None, "status": access.status,
        "message": access.message, "requestedAt": access.requestedAt, "decidedAt": access.decidedAt,
    }
