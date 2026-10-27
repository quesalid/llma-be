"""
    LLM BACKEND - MAIN.PY
    Fastapi application for the LLM backend
    This module contains the main FastAPI application for the LLM backend.
    It sets up the FastAPI app, authentication, and API routes.
    It also handles database initialization and reconciliation of pending work.
    It provides the entry point for running the backend service.
    It provides static file serving for the frontend.

    per lanciare la applicazione su Windows

    1.  docker compose up -d redis o lanciare docker.io e startare llma-be
    2.  .\.venv\Scripts\Activate.ps1
        celery -A lib.tasks worker --pool=solo -Q default,local,cloud --loglevel=info
"""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Scope

from lib.api import login
from lib.certificate import DeploymentNotReadyError, build_deployment_certificate
from lib.compute import get_phase_compute_estimate
from lib.corpus import upload_corpus
from lib.corpus_storage import CorpusStorage, get_corpus_storage
from lib.dashboard import get_dashboard
from lib.db import async_session, get_db, init_db
from lib.jobs import (
    JobInvalidTransitionError,
    JobNotFoundError,
    PhaseInvalidTransitionError,
    export_deployment,
    get_current_job,
    pause_job,
    resume_job,
    rerun_phase,
    start_phase,
)
from lib.models import ComputeLocation, Criticality, DeploymentFormat, Pipeline, User
from lib.preflight import PhaseNotRunnableError, feasibility_to_api
from lib.population import (
    MemberInvalidTransitionError,
    MemberNotFoundError,
    delete_member,
    get_model_class,
    retry_member,
    skip_population,
    start_population,
)
from lib.pipelines import (
    AgentModelTier,
    ModelClassNotFoundError,
    PhaseConfigLockedError,
    PhaseNotFoundError,
    PhaseNotReadyError,
    PipelineNotFoundError,
    PipelineNotOwnedError,
    TeacherModelOption,
    advance_phase,
    create_pipeline,
    delete_pipeline,
    get_pipeline_detail,
    seed_phase_type_defaults,
    update_phase_config,
    update_task_profile,
)
from lib.task_profile import TaskProfile
from lib.tools import agents as tool_agents
from lib.tools import registry as tool_registry
from lib.tools.catalog import CatalogError, catalog_entries
from lib.tools.mcp import McpError, tools_from_mcp
from lib.tools.samples import SampleError
from lib.tools.openapi import OpenApiError, tools_from_openapi
from lib.tools.spec import ENV_NAME, ToolSpec
from lib.security import (
    JWT_MAX_SESSION_HOURS,
    TokenPayload,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from lib.student_models import (
    StudentModelNotAvailableError,
    get_catalog,
    migrate_legacy_agent_models,
    sync_in_background,
    sync_student_models,
)
from lib.student_trial import StudentTrialError, choose_student, get_student_trial, prepare_student_trial
from lib.system_info import get_backend_info
from lib.teacher import check_teacher_key
from lib.tasks import reconcile_pending_work


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    async with async_session() as db:
        await seed_phase_type_defaults(db)
        await migrate_legacy_agent_models(db)
    # Catalogo dei modelli student da Hugging Face: sempre riallineato
    # all'avvio (in background, senza ritardarlo), così un HF_TOKEN o una
    # lista di organizzazioni cambiati valgono subito.
    sync_in_background()
    # Rimette in coda job/classi rimasti "in volo" da prima di un riavvio: da
    # qui in poi l'avanzamento vive nei worker Celery, non in un task asyncio
    # di questo processo (vedi lib.tasks).
    await reconcile_pending_work()
    yield


app = FastAPI(lifespan=lifespan)

bearer_scheme = HTTPBearer(auto_error=False)

"""
    Authentication helper functions for the FastAPI application.
    These functions handle user authentication, token verification,
    and provide dependencies for retrieving the current user and
    the current user along with their token payload.
"""
async def _authenticate(
    credentials: HTTPAuthorizationCredentials | None,
    db: AsyncSession,
) -> tuple[User, TokenPayload]:
    payload = decode_access_token(credentials.credentials) if credentials else None
    user = await db.get(User, payload.user_id) if payload else None
    if user is None or payload is None or user.tokenVersion != payload.token_version:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user, payload

"""
    Dependency for retrieving the current user from the request.
"""
async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    user, _ = await _authenticate(credentials, db)
    return user

"""
    Dependency for retrieving the current user along with their token payload from the request.
"""
async def get_current_user_with_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> tuple[User, TokenPayload]:
    return await _authenticate(credentials, db)


"""
    Root endpoint for the FastAPI application.
    Returns a simple "Hello World" message.
"""
@app.get("/api")
async def root():
    return {"message": "Hello World"}


class LoginRequest(BaseModel):
    email: str
    password: str

"""
    Endpoint for user login.
    Accepts email and password, returns an access token and user information.
"""
@app.post("/api/login")
async def api_login(payload: LoginRequest, db: AsyncSession = Depends(get_db)):
    user = await login(db, payload.email, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {
        "token": create_access_token(user.id, user.tokenVersion),
        "user": {
            "id": user.id,
            "email": user.email,
            "name": user.name,
            "isAdmin": user.isAdmin,
            "isReviewer": user.isReviewer,
            "ownedPipelines": user.ownedPipelines,
            "reviewedPipelines": user.reviewedPipelines,
        },
    }


"""
    Endpoint for retrieving backend information.
    Requires the current user to be authenticated.
"""
@app.get("/api/backend")
async def api_backend(user: User = Depends(get_current_user)):
    return get_backend_info()


"""
    Endpoint for retrieving the dashboard information.
    Requires the current user to be authenticated.
"""
@app.get("/api/dashboard")
async def api_dashboard(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await get_dashboard(db, user)

"""
    Endpoint for renewing the access token.
    Requires the current user to be authenticated and provides the current token payload.
"""
@app.post("/api/renew")
async def api_renew(auth: tuple[User, TokenPayload] = Depends(get_current_user_with_token)):
    user, payload = auth
    if datetime.now(timezone.utc) - payload.orig_iat > timedelta(hours=JWT_MAX_SESSION_HOURS):
        raise HTTPException(status_code=401, detail="Session expired, please log in again")
    return {"token": create_access_token(user.id, user.tokenVersion, orig_iat=payload.orig_iat)}


"""
    Endpoint for logging out the current user.
    Requires the current user to be authenticated.
"""
@app.post("/api/logout")
async def api_logout(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    user.tokenVersion += 1
    await db.commit()
    return {"detail": "Logged out"}


"""
    Request model for changing the user's password.
    Contains the current password and the new password.
"""
class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str

"""
    Endpoint for changing the user's password.
    Requires the current user to be authenticated.
"""
@app.post("/api/change-password")
async def api_change_password(
    payload: ChangePasswordRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if not verify_password(payload.current_password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid current password")
    user.hashed_password = hash_password(payload.new_password)
    user.tokenVersion += 1
    await db.commit()
    return {"detail": "Password changed"}

"""
    Request model for creating a new pipeline.
    Contains the pipeline's name, description, criticality, model tier,
    teacher model, teacher API key, budget, and optional model class.
"""
class CreatePipelineRequest(BaseModel):
    name: str
    description: str = ""
    criticality: Criticality
    modelTier: AgentModelTier
    teacherModel: TeacherModelOption
    teacherApiKey: str
    budget: float
    modelClass: str | None = None
    # Repo HF del modello student scelto nel wizard (GET /api/student-models);
    # assente = il default del tier.
    agentModel: str | None = None
    # Profilo del compito (lib.task_profile); assente = lo scopo è la descrizione.
    taskProfile: TaskProfile | None = None

"""
    Endpoint for creating a new pipeline.
    Requires the current user to be an admin.
"""
@app.post("/api/pipelines")
async def api_create_pipeline(
    payload: CreatePipelineRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if not user.isAdmin:
        raise HTTPException(status_code=403, detail="Only admins can create pipelines")

    if not payload.name.strip():
        raise HTTPException(status_code=400, detail="Name is required")

    if not payload.teacherApiKey.strip():
        raise HTTPException(status_code=400, detail="Teacher API key is required")

    try:
        pipeline = await create_pipeline(
            db,
            user,
            name=payload.name,
            description=payload.description,
            criticality=payload.criticality,
            modelTier=payload.modelTier,
            teacherModel=payload.teacherModel,
            teacherApiKey=payload.teacherApiKey,
            budget=payload.budget,
            modelClass=payload.modelClass,
            agentModel=payload.agentModel,
            taskProfile=payload.taskProfile,
        )
    except ModelClassNotFoundError:
        raise HTTPException(status_code=404, detail="Model class not found")
    except StudentModelNotAvailableError as exc:
        raise HTTPException(status_code=422, detail={"code": exc.code, "message": exc.message})

    return {
        "id": pipeline.id,
        "name": pipeline.name,
        "description": pipeline.description,
        "modelClass": pipeline.modelClass,
        "currentPhaseIndex": pipeline.currentPhaseIndex,
        "criticality": pipeline.criticality,
        "agentModel": pipeline.agentModel,
        "teacherModel": pipeline.teacherModel,
        "budget": pipeline.budget,
        "updatedAt": pipeline.updatedAt,
    }

"""
    Request model for checking a teacher API key before creating a pipeline.
"""
class TeacherCheckRequest(BaseModel):
    teacherModel: TeacherModelOption
    teacherApiKey: str


"""
    Endpoint for checking that a teacher API key works, with a minimal call
    to the provider (a few tokens). The key is not stored.
    Requires the current user to be authenticated.
"""
@app.post("/api/teacher/check")
async def api_check_teacher(payload: TeacherCheckRequest, user: User = Depends(get_current_user)):
    if not payload.teacherApiKey.strip():
        raise HTTPException(status_code=400, detail="Teacher API key is required")
    return await asyncio.to_thread(check_teacher_key, payload.teacherModel, payload.teacherApiKey.strip())


"""
    Endpoint for retrieving the student models usable in a new pipeline,
    grouped by tier (fast, balanced, max_quality) with each tier's default.
    Requires the current user to be authenticated.
"""
@app.get("/api/student-models")
async def api_student_models(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    return await get_catalog(db)


"""
    Endpoint for refreshing the student model catalog from Hugging Face now,
    instead of waiting for the periodic refresh.
    Requires the current user to be an admin.
"""
@app.post("/api/student-models/sync")
async def api_sync_student_models(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    if not user.isAdmin:
        raise HTTPException(status_code=403, detail="Only admins can refresh the student model catalog")
    await sync_student_models(db)
    catalog = await get_catalog(db)
    if catalog["syncError"]:
        raise HTTPException(status_code=502, detail=f"Hugging Face sync failed: {catalog['syncError']}")
    return catalog


"""
    Endpoint for retrieving the details of a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.get("/api/pipelines/{pipeline_id}")
async def api_get_pipeline(
    pipeline_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    detail = await get_pipeline_detail(db, pipeline_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    if pipeline_id not in user.ownedPipelines:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    return detail

"""
    Endpoint for deleting a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.delete("/api/pipelines/{pipeline_id}", status_code=204)
async def api_delete_pipeline(
    pipeline_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await delete_pipeline(db, user, pipeline_id)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")

"""
    Endpoint for uploading a corpus to a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/corpus")
async def api_upload_corpus(
    pipeline_id: str,
    files: list[UploadFile] = File(...),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: CorpusStorage = Depends(get_corpus_storage),
):
    try:
        documents = await upload_corpus(
            db,
            storage,
            user,
            pipeline_id,
            [(f.filename, await f.read()) for f in files],
        )
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")

    return {
        "detail": "Corpus caricato",
        "documents": [
            {"id": d.id, "filename": d.filename, "sizeBytes": d.sizeBytes, "uploadedAt": d.uploadedAt}
            for d in documents
        ],
    }


"""
    Request model for updating the configuration of a pipeline phase.
    Contains the new configuration and a flag indicating whether to make it the default.
"""
class UpdatePhaseConfigRequest(BaseModel):
    config: dict[str, str | int | float]
    makeDefault: bool = False


"""
    Endpoint for updating the configuration of a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/phases/{phase_index}/config")
async def api_update_phase_config(
    pipeline_id: str,
    phase_index: int,
    payload: UpdatePhaseConfigRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        phase = await update_phase_config(
            db,
            user,
            pipeline_id,
            phase_index,
            payload.config,
            payload.makeDefault,
        )
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")
    except PhaseConfigLockedError:
        raise HTTPException(status_code=409, detail="Configuration is locked")

    return phase

"""
    Endpoint for retrieving the compute estimate of a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.get("/api/pipelines/{pipeline_id}/phases/{phase_index}/compute-estimate")
async def api_get_compute_estimate(
    pipeline_id: str,
    phase_index: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await get_phase_compute_estimate(db, user, pipeline_id, phase_index)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")

"""
    Endpoint for retrieving the model class of the population associated with a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.get("/api/pipelines/{pipeline_id}/population/class")
async def api_get_population_class(
    pipeline_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        model_class = await get_model_class(db, pipeline_id)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    if pipeline_id not in user.ownedPipelines:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")

    return {"modelClass": model_class}


"""
    Request model for starting the population of a pipeline.
    Contains the size of the population to be started.
"""
class StartPopulationRequest(BaseModel):
    size: int

"""
    Endpoint for starting the population of a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/population/start")
async def api_start_population(
    pipeline_id: str,
    payload: StartPopulationRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await start_population(db, user, pipeline_id, payload.size)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")

    return await get_pipeline_detail(db, pipeline_id)


"""
    Endpoint for skipping the population of a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/population/skip")
async def api_skip_population(
    pipeline_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await skip_population(db, user, pipeline_id)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")

    return await get_pipeline_detail(db, pipeline_id)


"""
    Endpoint for retrying a specific class member in the population of a pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/population/class/members/{member_id}/retry")
async def api_retry_class_member(
    pipeline_id: str,
    member_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        model_class = await retry_member(db, user, pipeline_id, member_id)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except MemberNotFoundError:
        raise HTTPException(status_code=404, detail="Member not found")
    except MemberInvalidTransitionError:
        raise HTTPException(status_code=409, detail="Invalid transition")

    return {"modelClass": model_class}


"""
    Endpoint for deleting a specific class member from the population of a pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.delete("/api/pipelines/{pipeline_id}/population/class/members/{member_id}")
async def api_delete_class_member(
    pipeline_id: str,
    member_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        model_class = await delete_member(db, user, pipeline_id, member_id)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except MemberNotFoundError:
        raise HTTPException(status_code=404, detail="Member not found")

    return {"modelClass": model_class}


"""
    Request model for exporting the deployment of a pipeline.
    Contains the format in which the deployment should be exported.
"""
class DeploymentExportRequest(BaseModel):
    format: DeploymentFormat

"""
    Endpoint for exporting the deployment of a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/deployment/export")
async def api_export_deployment(
    pipeline_id: str,
    payload: DeploymentExportRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await export_deployment(db, user, pipeline_id, payload.format)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")
    except PhaseNotRunnableError as exc:
        raise HTTPException(status_code=422, detail=feasibility_to_api(exc.feasibility))

    return await get_pipeline_detail(db, pipeline_id)

"""
    Endpoint for retrieving the deployment certificate of a specific pipeline.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.get("/api/pipelines/{pipeline_id}/deployment/certificate")
async def api_get_deployment_certificate(
    pipeline_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        pdf_bytes = await build_deployment_certificate(db, user, pipeline_id)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except DeploymentNotReadyError:
        raise HTTPException(status_code=404, detail="Certificate not available")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="certificato-{pipeline_id}.pdf"'},
    )

"""
    Request model for starting a pipeline phase.
    Contains the location where the phase should be executed.
"""
class StartPhaseRequest(BaseModel):
    location: ComputeLocation | None = None


class PrepareStudentTrialRequest(BaseModel):
    # None = i candidati proposti (tre taglie della famiglia dello student).
    candidates: list[str] | None = None


class ChooseStudentRequest(BaseModel):
    modelId: str


"""
    Analisi preliminare: prova rapida dei modelli student candidati prima
    della distillazione (lib.student_trial). Si prepara qui; poi si stima e
    si avvia come le altre fasi, con phase_index = -1 negli endpoint delle
    fasi (compute-estimate, start, job, pause, resume).
"""
@app.put("/api/pipelines/{pipeline_id}/task-profile")
async def api_update_task_profile(
    pipeline_id: str,
    payload: TaskProfile,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await update_task_profile(db, user, pipeline_id, payload)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")


# --- Strumenti dell'agente (lib.tools) -----------------------------------------

class CatalogToolRequest(BaseModel):
    config: dict = {}


class PipelineToolsRequest(BaseModel):
    toolIds: list[str]


class AgentAccessRequest(BaseModel):
    message: str = ""


class ToolsRequest(BaseModel):
    tools: list[ToolSpec]


class OpenApiPreviewRequest(BaseModel):
    # La specifica come testo (JSON o YAML) o già come oggetto JSON.
    document: str | dict
    baseUrl: str | None = None
    credentialsEnv: str | None = None


class McpPreviewRequest(BaseModel):
    url: str
    # Solo per leggere l'elenco: non viene salvato.
    token: str | None = None
    credentialsEnv: str | None = None


def _check_env_name(name: str | None) -> None:
    if name and not ENV_NAME.match(name):
        raise HTTPException(status_code=422, detail={
            "code": "invalid_credentials_env",
            "message": "credentialsEnv è il nome di una variabile d'ambiente (es. CRM_API_KEY), non il segreto."})


def _tool_error(exc: Exception) -> HTTPException:
    if isinstance(exc, tool_registry.ToolNotFoundError):
        return HTTPException(status_code=404, detail="Tool not found")
    if isinstance(exc, tool_registry.ToolNameTakenError):
        return HTTPException(status_code=409, detail={
            "code": "tool_name_taken", "message": f"Esiste già uno strumento con nome {exc.name}."})
    if isinstance(exc, tool_registry.ToolInUseError):
        return HTTPException(status_code=409, detail={
            "code": "tool_in_use", "message": f"Lo strumento è usato dalle pipeline: {', '.join(exc.pipelines)}.",
            "pipelines": exc.pipelines})
    if isinstance(exc, CatalogError):
        return HTTPException(status_code=422, detail={"code": "invalid_tool_config", "message": str(exc)})
    if isinstance(exc, OpenApiError):
        return HTTPException(status_code=422, detail={"code": "invalid_openapi", "message": str(exc)})
    if isinstance(exc, McpError):
        return HTTPException(status_code=422, detail={"code": "mcp_unavailable", "message": str(exc)})
    if isinstance(exc, SampleError):
        return HTTPException(status_code=422, detail={"code": "invalid_sample", "message": str(exc)})
    if isinstance(exc, tool_agents.AgentError):
        status = {"not_published": 404, "not_found": 404, "access_required": 403, "not_allowed": 403}.get(exc.code, 409)
        return HTTPException(status_code=status, detail={"code": exc.code, "message": exc.message})
    if isinstance(exc, PipelineNotFoundError):
        return HTTPException(status_code=404, detail="Pipeline not found")
    if isinstance(exc, PipelineNotOwnedError):
        return HTTPException(status_code=403, detail="Not authorized for this pipeline")
    raise exc


TOOL_ERRORS = (tool_registry.ToolNotFoundError, tool_registry.ToolNameTakenError, tool_registry.ToolInUseError,
               CatalogError, OpenApiError, McpError, SampleError, tool_agents.AgentError, PipelineNotFoundError,
               PipelineNotOwnedError)


@app.get("/api/tools/catalog")
async def api_tool_catalog(user: User = Depends(get_current_user)):
    return catalog_entries()


@app.get("/api/tools")
async def api_list_tools(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    return await tool_registry.list_tools(db, user)


@app.post("/api/tools", status_code=201)
async def api_create_tool(payload: ToolSpec, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    try:
        return await tool_registry.create_tool(db, user, payload)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.get("/api/agents")
async def api_agent_directory(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    """Gli agenti pubblicati che si possono usare come strumenti, con lo
    stato dell'accesso per l'utente ("own", "pending", "approved", ...)."""
    return await tool_agents.directory(db, user)


@app.post("/api/agents/{pipeline_id}/access", status_code=201)
async def api_request_agent_access(
    pipeline_id: str, payload: AgentAccessRequest, user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await tool_agents.request_access(db, user, pipeline_id, payload.message)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.get("/api/agents/access-requests")
async def api_agent_access_requests(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    return await tool_agents.access_requests(db, user)


@app.post("/api/agents/access-requests/{access_id}/{action}")
async def api_decide_agent_access(
    access_id: str, action: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
):
    """action: approve, reject, revoke (proprietario dell'agente), cancel (richiedente)."""
    try:
        return await tool_agents.decide_access(db, user, access_id, action)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.post("/api/tools/agent/{pipeline_id}", status_code=201)
async def api_create_agent_tool(pipeline_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    try:
        return await tool_registry.create_agent_tool(db, user, pipeline_id)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.post("/api/tools/bulk", status_code=201)
async def api_create_tools(payload: ToolsRequest, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    try:
        return await tool_registry.create_tools(db, user, payload.tools)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.post("/api/tools/openapi/preview")
async def api_openapi_preview(payload: OpenApiPreviewRequest, user: User = Depends(get_current_user)):
    """Gli strumenti candidati delle operazioni di una specifica OpenAPI:
    l'utente sceglie quali tenere e li crea con /api/tools/bulk."""
    _check_env_name(payload.credentialsEnv)
    try:
        return tools_from_openapi(payload.document, payload.baseUrl, payload.credentialsEnv)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.post("/api/tools/mcp/preview")
def api_mcp_preview(payload: McpPreviewRequest, user: User = Depends(get_current_user)):
    """Gli strumenti di un server MCP (chiamata HTTP sincrona: FastAPI la
    esegue in un thread)."""
    _check_env_name(payload.credentialsEnv)
    try:
        return tools_from_mcp(payload.url, payload.token, payload.credentialsEnv)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.post("/api/tools/catalog/{catalog_id}", status_code=201)
async def api_create_catalog_tool(
    catalog_id: str, payload: CatalogToolRequest, user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await tool_registry.create_from_catalog(db, user, catalog_id, payload.config)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.put("/api/tools/{tool_id}")
async def api_update_tool(
    tool_id: str, payload: ToolSpec, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
):
    try:
        return await tool_registry.update_tool(db, user, tool_id, payload)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.delete("/api/tools/{tool_id}", status_code=204)
async def api_delete_tool(tool_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    try:
        await tool_registry.delete_tool(db, user, tool_id)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.post("/api/tools/{tool_id}/sample")
async def api_upload_tool_sample(
    tool_id: str, file: UploadFile = File(...), user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Database d'esempio di uno strumento query_sql: file SQLite o script SQL."""
    try:
        return await tool_registry.save_sample(db, user, tool_id, file.filename or "", await file.read())
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


class ToolTryRequest(BaseModel):
    arguments: dict = {}


@app.post("/api/tools/{tool_id}/try")
async def api_try_tool(
    tool_id: str, payload: ToolTryRequest, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
):
    """Prova manuale di uno strumento: le letture vanno davvero al servizio
    (query_sql solo sul database d'esempio), le scritture non partono e si
    mostra la richiesta che verrebbe inviata."""
    try:
        return await tool_registry.try_tool(db, user, tool_id, payload.arguments)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.delete("/api/tools/{tool_id}/sample")
async def api_delete_tool_sample(tool_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    try:
        return await tool_registry.delete_sample(db, user, tool_id)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.get("/api/pipelines/{pipeline_id}/tools")
async def api_pipeline_tools(pipeline_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    try:
        return await tool_registry.pipeline_tools(db, user, pipeline_id)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.put("/api/pipelines/{pipeline_id}/tools")
async def api_set_pipeline_tools(
    pipeline_id: str, payload: PipelineToolsRequest, user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await tool_registry.set_pipeline_tools(db, user, pipeline_id, payload.toolIds)
    except TOOL_ERRORS as exc:
        raise _tool_error(exc)


@app.get("/api/pipelines/{pipeline_id}/student-trial")
async def api_get_student_trial(
    pipeline_id: str, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
):
    try:
        return await get_student_trial(db, user, pipeline_id)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")


@app.post("/api/pipelines/{pipeline_id}/student-trial/prepare")
async def api_prepare_student_trial(
    pipeline_id: str,
    payload: PrepareStudentTrialRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await prepare_student_trial(db, user, pipeline_id, payload.candidates)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except StudentTrialError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@app.post("/api/pipelines/{pipeline_id}/student-trial/choose")
async def api_choose_student(
    pipeline_id: str,
    payload: ChooseStudentRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        return await choose_student(db, user, pipeline_id, payload.modelId)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except StudentTrialError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

"""
    Endpoint for starting a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/phases/{phase_index}/start")
async def api_start_phase(
    pipeline_id: str,
    phase_index: int,
    payload: StartPhaseRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await start_phase(db, user, pipeline_id, phase_index, payload.location)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")
    except PhaseInvalidTransitionError:
        raise HTTPException(status_code=409, detail="Invalid transition")
    except PhaseNotRunnableError as exc:
        # detail = {code, message}: il frontend usa code per suggerire
        # l'alternativa (es. cloud), message per spiegare il motivo.
        raise HTTPException(status_code=422, detail=feasibility_to_api(exc.feasibility))

    return await get_pipeline_detail(db, pipeline_id)

"""
    Endpoint for rerunning a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/phases/{phase_index}/rerun")
async def api_rerun_phase(
    pipeline_id: str,
    phase_index: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await rerun_phase(db, user, pipeline_id, phase_index)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")

    return await get_pipeline_detail(db, pipeline_id)

"""
    Endpoint for advancing a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/phases/{phase_index}/advance")
async def api_advance_phase(
    pipeline_id: str,
    phase_index: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        await advance_phase(db, user, pipeline_id, phase_index)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except PhaseNotFoundError:
        raise HTTPException(status_code=404, detail="Phase not found")
    except PhaseNotReadyError:
        raise HTTPException(status_code=409, detail="Phase not ready")

    return await get_pipeline_detail(db, pipeline_id)

"""
    Endpoint for retrieving the current job of a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.get("/api/pipelines/{pipeline_id}/phases/{phase_index}/job")
async def api_get_job(
    pipeline_id: str,
    phase_index: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    pipeline = await db.get(Pipeline, pipeline_id)
    if pipeline is None:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    if pipeline_id not in user.ownedPipelines:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")

    job = await get_current_job(db, pipeline_id, phase_index)
    return {"job": job}


"""
    Endpoint for pausing the current job of a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/phases/{phase_index}/job/pause")
async def api_pause_job(
    pipeline_id: str,
    phase_index: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        job = await pause_job(db, user, pipeline_id, phase_index)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found")
    except JobInvalidTransitionError:
        raise HTTPException(status_code=409, detail="Invalid transition")

    return {"job": job}


"""
    Endpoint for resuming the current job of a specific pipeline phase.
    Requires the current user to be authenticated and to own the pipeline.
"""
@app.post("/api/pipelines/{pipeline_id}/phases/{phase_index}/job/resume")
async def api_resume_job(
    pipeline_id: str,
    phase_index: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        job = await resume_job(db, user, pipeline_id, phase_index)
    except PipelineNotFoundError:
        raise HTTPException(status_code=404, detail="Pipeline not found")
    except PipelineNotOwnedError:
        raise HTTPException(status_code=403, detail="Not authorized for this pipeline")
    except JobNotFoundError:
        raise HTTPException(status_code=404, detail="Job not found")
    except JobInvalidTransitionError:
        raise HTTPException(status_code=409, detail="Invalid transition")

    return {"job": job}

"""
    SPAStaticFiles is a custom StaticFiles class for serving a Single Page Application (SPA).
    If a requested file is not found and the path does not start with "/api", it falls back to "index.html".
"""
class SPAStaticFiles(StaticFiles):
    # Il build di SvelteKit è una SPA: solo index.html esiste davvero su disco,
    # ogni altra route (es. /login) è gestita client-side dal router. In dev
    # Vite la conosce e la serve al volo; qui invece StaticFiles(html=True)
    # serverebbe index.html solo per "/" e darebbe 404 su tutto il resto —
    # quindi, se il file richiesto non esiste, ripieghiamo su index.html e
    # lasciamo che sia il router client-side a interpretare il path.
    async def get_response(self, path: str, scope: Scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404 and not scope["path"].startswith("/api"):
                return await super().get_response("index.html", scope)
            raise

"""
    Mounts the SPAStaticFiles instance to serve the Single Page Application (SPA) at the root URL.
    Any requests not matching an existing file or starting with "/api" will be served "index.html".
"""
app.mount("/", SPAStaticFiles(directory="static", html=True), name="static")
