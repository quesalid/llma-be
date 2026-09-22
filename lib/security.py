import os
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from dotenv import load_dotenv

load_dotenv()

JWT_SECRET = os.environ.get("JWT_SECRET")
if JWT_SECRET is None:
    print("JWT_SECRET not set, using a random one-off secret (tokens won't survive a restart)")
    JWT_SECRET = secrets.token_hex(32)

JWT_ALGORITHM = "HS256"
JWT_EXPIRES_MINUTES = 60 * 24
JWT_MAX_SESSION_HOURS = 24 * 7


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def verify_password(password: str, hashed_password: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed_password.encode())


@dataclass
class TokenPayload:
    user_id: int
    token_version: int
    orig_iat: datetime


def create_access_token(user_id: int, token_version: int, orig_iat: datetime | None = None) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "tv": token_version,
        "exp": now + timedelta(minutes=JWT_EXPIRES_MINUTES),
        "orig_iat": (orig_iat or now).isoformat(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> TokenPayload | None:
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return TokenPayload(
            user_id=int(payload["sub"]),
            token_version=int(payload["tv"]),
            orig_iat=datetime.fromisoformat(payload["orig_iat"]),
        )
    except (jwt.PyJWTError, KeyError, ValueError):
        return None
