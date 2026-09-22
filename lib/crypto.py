import os

from cryptography.fernet import Fernet
from dotenv import load_dotenv

load_dotenv()

TEACHER_API_KEY_ENCRYPTION_KEY = os.environ.get("TEACHER_API_KEY_ENCRYPTION_KEY")
if TEACHER_API_KEY_ENCRYPTION_KEY is None:
    print(
        "TEACHER_API_KEY_ENCRYPTION_KEY not set, using a random one-off key "
        "(teacher API keys already stored won't be decryptable after a restart)"
    )
    TEACHER_API_KEY_ENCRYPTION_KEY = Fernet.generate_key().decode()

_fernet = Fernet(TEACHER_API_KEY_ENCRYPTION_KEY.encode())


def encrypt_secret(value: str) -> str:
    return _fernet.encrypt(value.encode()).decode()


def decrypt_secret(token: str) -> str:
    return _fernet.decrypt(token.encode()).decode()
