from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from lib.api import login
from lib.db import get_db, init_db
from lib.models import User
from lib.security import create_access_token, decode_access_token
from lib.system_info import get_backend_info


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(lifespan=lifespan)

bearer_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    user_id = decode_access_token(credentials.credentials) if credentials else None
    user = await db.get(User, user_id) if user_id is not None else None
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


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
        "token": create_access_token(user.id),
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


app.mount("/", StaticFiles(directory="static", html=True), name="static")
