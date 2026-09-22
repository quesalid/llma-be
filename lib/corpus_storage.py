import os
import shutil
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()


class CorpusStorage(Protocol):
    async def save(self, pipeline_id: str, filename: str, content: bytes) -> str:
        """Persiste un file e ritorna una storage key riutilizzabile da delete_pipeline_corpus."""
        ...

    async def delete_pipeline_corpus(self, pipeline_id: str) -> None:
        """Rimuove tutti i file di una pipeline (chiamata quando la pipeline stessa viene cancellata)."""
        ...


class LocalCorpusStorage:
    def __init__(self, root: Path | None = None):
        self._root = root or Path(os.environ.get("CORPUS_STORAGE_LOCAL_ROOT", "./data/corpus"))

    async def save(self, pipeline_id: str, filename: str, content: bytes) -> str:
        pipeline_dir = self._root / pipeline_id
        pipeline_dir.mkdir(parents=True, exist_ok=True)
        stored_name = f"{uuid4()}-{filename}"
        (pipeline_dir / stored_name).write_bytes(content)
        return str(Path(pipeline_id) / stored_name)

    async def delete_pipeline_corpus(self, pipeline_id: str) -> None:
        shutil.rmtree(self._root / pipeline_id, ignore_errors=True)


def get_corpus_storage() -> CorpusStorage:
    backend = os.environ.get("CORPUS_STORAGE_BACKEND", "local")
    if backend == "local":
        return LocalCorpusStorage()
    raise ValueError(f"Unsupported CORPUS_STORAGE_BACKEND: {backend!r}")
