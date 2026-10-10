"""
    Backend di esecuzione dei job: "dove" gira il calcolo di una fase.
    La modalità si sceglie per processo con LLMA_EXECUTION_MODE:
    - "simulated" (default): nessun calcolo reale, per test e sviluppo senza GPU;
    - "real": GPU locale o OVHcloud AI Training (lib.backends.cloud), secondo
      Job.location.
"""
import os
from functools import cache

from dotenv import load_dotenv

from lib.backends.base import ExecutionBackend, RunOutputs, RunSpec, RunState, RunStatus
from lib.backends.simulated import SimulatedBackend
from lib.backends.unavailable import UnavailableBackend
from lib.models import ComputeLocation

load_dotenv()

EXECUTION_MODE = os.environ.get("LLMA_EXECUTION_MODE", "simulated")

_simulated = SimulatedBackend()


@cache
def _local_gpu() -> ExecutionBackend:
    # Import differito: local_gpu dipende da lib.runners, che a sua volta
    # importa da lib.backends; importarlo qui in cima renderebbe l'esito
    # dipendente da quale dei due pacchetti viene importato per primo.
    from lib.backends.local_gpu import LocalGpuBackend

    return LocalGpuBackend()


@cache
def _cloud() -> ExecutionBackend:
    from lib.backends.cloud import CloudBackend, CloudConfig, cloud_not_configured_message

    config = CloudConfig.from_env()
    if config is None:
        return UnavailableBackend(cloud_not_configured_message())
    return CloudBackend(config)


def get_backend(location: ComputeLocation | None) -> ExecutionBackend:
    if EXECUTION_MODE == "simulated":
        return _simulated
    if EXECUTION_MODE != "real":
        raise ValueError(f"LLMA_EXECUTION_MODE non valido: {EXECUTION_MODE!r}")

    # location None (es. export del Deployment, che non chiede all'utente dove
    # eseguire) = macchina locale.
    if location == ComputeLocation.cloud:
        return _cloud()
    return _local_gpu()


__all__ = [
    "ExecutionBackend",
    "RunOutputs",
    "RunSpec",
    "RunState",
    "RunStatus",
    "get_backend",
]
