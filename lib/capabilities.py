"""
    Capacità di calcolo della macchina del worker locale (GPU, VRAM, ...).

    Le rileva il worker, perché è lui a eseguire: FastAPI potrebbe girare su
    un'altra macchina. Il worker che consuma la coda "local" le pubblica su
    Redis a intervalli regolari con una scadenza (vedi start_heartbeat), e
    FastAPI le legge da lì (read_published_capabilities) per dire all'utente,
    prima dell'avvio, se una fase può girare in locale. Chiave scaduta =
    nessun worker locale attivo.

    LLMA_FAKE_GPUS="RTX 4090:24" (anche più GPU separate da virgola) sostituisce
    il rilevamento reale: serve a provare la logica di fattibilità su una
    macchina senza GPU.
"""
import importlib.util
import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import pynvml
import redis
from dotenv import load_dotenv

load_dotenv()

REDIS_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
CAPABILITIES_KEY = "llma:capabilities:local"
HEARTBEAT_INTERVAL_SECONDS = 20
# Qualche heartbeat di margine: la chiave sparisce solo se il worker è
# davvero fermo, non per un singolo ritardo.
CAPABILITIES_TTL_SECONDS = 60

logger = logging.getLogger(__name__)


@dataclass
class GpuInfo:
    name: str
    vramTotalGb: float
    vramFreeGb: float


@dataclass
class LocalCapabilities:
    gpus: list[GpuInfo] = field(default_factory=list)
    # Solo informativo: se manca, è il runner a fallire con dependency_missing
    # (il runner "dummy" non ne ha bisogno).
    torchInstalled: bool = False
    fake: bool = False
    updatedAt: str = ""

    @property
    def best_gpu(self) -> GpuInfo | None:
        # Un run usa una sola GPU (niente model parallelism, per ora): conta
        # quella con più VRAM.
        return max(self.gpus, key=lambda g: g.vramTotalGb, default=None)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LocalCapabilities":
        return cls(
            gpus=[GpuInfo(**gpu) for gpu in data.get("gpus", [])],
            torchInstalled=data.get("torchInstalled", False),
            fake=data.get("fake", False),
            updatedAt=data.get("updatedAt", ""),
        )


def detect_local_capabilities() -> LocalCapabilities:
    fake = os.environ.get("LLMA_FAKE_GPUS")
    gpus = _parse_fake_gpus(fake) if fake is not None else _detect_nvidia_gpus()
    return LocalCapabilities(
        gpus=gpus,
        torchInstalled=importlib.util.find_spec("torch") is not None,
        fake=fake is not None,
        updatedAt=datetime.now(timezone.utc).isoformat(),
    )


def _parse_fake_gpus(value: str) -> list[GpuInfo]:
    gpus = []
    for item in filter(None, (part.strip() for part in value.split(","))):
        name, _, vram = item.rpartition(":")
        vram_gb = float(vram)
        gpus.append(GpuInfo(name=name or "Fake GPU", vramTotalGb=vram_gb, vramFreeGb=vram_gb))
    return gpus


def _detect_nvidia_gpus() -> list[GpuInfo]:
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return []  # nessun driver NVIDIA: nessuna GPU utilizzabile
    try:
        gpus = []
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpus.append(
                GpuInfo(
                    name=pynvml.nvmlDeviceGetName(handle),
                    vramTotalGb=round(memory.total / 1024**3, 1),
                    vramFreeGb=round(memory.free / 1024**3, 1),
                )
            )
        return gpus
    finally:
        pynvml.nvmlShutdown()


def _redis() -> redis.Redis:
    # Timeout brevi: chi legge (FastAPI) non deve restare appeso se Redis è
    # giù, deve solo concludere che le capacità non sono note.
    return redis.Redis.from_url(REDIS_URL, socket_connect_timeout=1, socket_timeout=1)


def publish_capabilities() -> None:
    capabilities = detect_local_capabilities()
    _redis().set(CAPABILITIES_KEY, json.dumps(capabilities.to_dict()), ex=CAPABILITIES_TTL_SECONDS)


def unpublish_capabilities() -> None:
    _redis().delete(CAPABILITIES_KEY)


def read_published_capabilities() -> LocalCapabilities | None:
    """Capacità dell'ultimo worker locale attivo, None se non ce n'è uno (o
    Redis non risponde)."""
    try:
        raw = _redis().get(CAPABILITIES_KEY)
    except redis.RedisError:
        logger.warning("Redis non raggiungibile leggendo le capacità del worker locale", exc_info=True)
        return None
    return LocalCapabilities.from_dict(json.loads(raw)) if raw else None


def start_heartbeat(stop: threading.Event) -> threading.Thread:
    """Pubblica subito le capacità e poi le ripubblica ogni
    HEARTBEAT_INTERVAL_SECONDS finché `stop` non viene impostato. Gira in un
    thread daemon del worker, quindi anche con --pool=solo non blocca i task
    (e viceversa: un task lungo non ferma l'heartbeat)."""

    def loop() -> None:
        while not stop.is_set():
            try:
                publish_capabilities()
            except Exception:
                logger.warning("Pubblicazione delle capacità locali fallita", exc_info=True)
            stop.wait(HEARTBEAT_INTERVAL_SECONDS)

    thread = threading.Thread(target=loop, name="llma-capabilities-heartbeat", daemon=True)
    thread.start()
    return thread
