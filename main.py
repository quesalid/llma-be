from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from lib.api import login
from lib.dashboard import get_dashboard
from lib.db import get_db, init_db
from lib.models import Criticality, User
from lib.pipelines import (
    AgentModelTier,
    ModelClassNotFoundError,
    TeacherModelOption,
    create_pipeline,
    get_pipeline_detail,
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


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

    try:
        pipeline = await create_pipeline(
            db,
            user,
            name=payload.name,
            description=payload.description,
            criticality=payload.criticality,
            modelTier=payload.modelTier,
            teacherModel=payload.teacherModel,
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


app.mount("/", StaticFiles(directory="static", html=True), name="static")
