import asyncio

from lib.db import async_session, init_db
from lib.models import User
from lib.security import hash_password

USERS = [
    {"email": "admin@azienda.it", "password": "admin123", "name": "admin", "isAdmin": True, "isReviewer": False},
    {"email": "rev@azienda.it", "password": "rev123", "name": "rev", "isAdmin": False, "isReviewer": True},
    {"email": "both@azienda.it", "password": "both123", "name": "both", "isAdmin": True, "isReviewer": True},
]


async def seed_users() -> None:
    async with async_session() as db:
        for user in USERS:
            db.add(
                User(
                    email=user["email"],
                    hashed_password=hash_password(user["password"]),
                    name=user["name"],
                    isAdmin=user["isAdmin"],
                    isReviewer=user["isReviewer"],
                )
            )
        await db.commit()


async def main() -> None:
    await init_db()
    await seed_users()


if __name__ == "__main__":
    asyncio.run(main())
