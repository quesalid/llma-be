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
    JOB_TICK_INTERVAL_SECONDS,
    JobInvalidTransitionError,
    JobNotFoundError,
    PhaseInvalidTransitionError,
    advance_jobs_tick,
    export_deployment,
    get_current_job,
    pause_job,
    resume_job,
    rerun_phase,
    start_phase,
)
from lib.models import ComputeLocation, Criticality, DeploymentFormat, Pipeline, User
from lib.population import (
    MemberInvalidTransitionError,
    MemberNotFoundError,
    advance_population_tick,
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
)
from lib.security import (
    JWT_MAX_SESSION_HOURS,
    TokenPayload,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from lib.system_info import get_backend_info


async def _job_tick_loop():
    while True:
        await asyncio.sleep(JOB_TICK_INTERVAL_SECONDS)
        async with async_session() as db:
            await advance_jobs_tick(db)
            await advance_population_tick(db)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    async with async_session() as db:
        await seed_phase_type_defaults(db)
    tick_task = asyncio.create_task(_job_tick_loop())
    yield
    tick_task.cancel()


app = FastAPI(lifespan=lifespan)

bearer_scheme = HTTPBearer(auto_error=False)


async def _authenticate(
    credentials: HTTPAuthorizationCredentials | None,
    db: AsyncSession,
) -> tuple[User, TokenPayload]:
    payload = decode_access_token(credentials.credentials) if credentials else None
    user = await db.get(User, payload.user_id) if payload else None
    if user is None or payload is None or user.tokenVersion != payload.token_version:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user, payload


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    user, _ = await _authenticate(credentials, db)
    return user


async def get_current_user_with_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> tuple[User, TokenPayload]:
    return await _authenticate(credentials, db)


@app.get("/api")
async def root():
    return {"message": "Hello World"}


class LoginRequest(BaseModel):
    email: str
    password: str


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


@app.get("/api/backend")
async def api_backend(user: User = Depends(get_current_user)):
    return get_backend_info()


@app.get("/api/dashboard")
async def api_dashboard(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await get_dashboard(db, user)


@app.post("/api/renew")
async def api_renew(auth: tuple[User, TokenPayload] = Depends(get_current_user_with_token)):
    user, payload = auth
    if datetime.now(timezone.utc) - payload.orig_iat > timedelta(hours=JWT_MAX_SESSION_HOURS):
        raise HTTPException(status_code=401, detail="Session expired, please log in again")
    return {"token": create_access_token(user.id, user.tokenVersion, orig_iat=payload.orig_iat)}


@app.post("/api/logout")
async def api_logout(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    user.tokenVersion += 1
    await db.commit()
    return {"detail": "Logged out"}


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str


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


class CreatePipelineRequest(BaseModel):
    name: str
    description: str = ""
    criticality: Criticality
    modelTier: AgentModelTier
    teacherModel: TeacherModelOption
    teacherApiKey: str
    budget: float
    modelClass: str | None = None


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
        )
    except ModelClassNotFoundError:
        raise HTTPException(status_code=404, detail="Model class not found")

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


class UpdatePhaseConfigRequest(BaseModel):
    config: dict[str, str | int | float]
    makeDefault: bool = False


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


class StartPopulationRequest(BaseModel):
    size: int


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


class DeploymentExportRequest(BaseModel):
    format: DeploymentFormat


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

    return await get_pipeline_detail(db, pipeline_id)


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


class StartPhaseRequest(BaseModel):
    location: ComputeLocation | None = None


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

    return await get_pipeline_detail(db, pipeline_id)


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


app.mount("/", SPAStaticFiles(directory="static", html=True), name="static")
