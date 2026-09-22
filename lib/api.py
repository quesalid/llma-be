from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.models import User
from lib.security import verify_password


async def login(db: AsyncSession, email: str, password: str) -> User | None:
    result = await db.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()
    if user is None or not verify_password(password, user.hashed_password):
        return None
    return user
