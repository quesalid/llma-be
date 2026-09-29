"""
    Catalogo dei modelli student utilizzabili, sincronizzato con Hugging Face.

    Quali modelli: quelli di generazione testo delle organizzazioni fidate in
    LLMA_HF_MODEL_ORGS, in versione instruct/chat (tag "conversational"), con
    numero di parametri noto e pesi originali (niente GGUF/AWQ/...: il
    training parte da quelli). I modelli gated (es. Llama, Gemma) compaiono
    solo se HF_TOKEN ha già accesso: altrimenti la pipeline fallirebbe al
    download del modello.

    Quando: FastAPI sincronizza in background all'avvio e quando il catalogo
    ha più di 24 ore (a una richiesta del wizard), senza mai far aspettare
    HF all'utente; un admin può forzare la sincronizzazione. Gira nel
    processo FastAPI e non nel worker Celery, che con --pool=solo
    resterebbe bloccato (niente tick dei job) per tutta la durata.
"""
import asyncio
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from huggingface_hub import HfApi
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from lib.backends import EXECUTION_MODE
from lib.capabilities import read_published_capabilities
from lib.db import async_session
from lib.feasibility import Feasibility, check_local_feasibility
from lib.model_catalog import (
    BALANCED_MAX_PARAMS_BILLION,
    FAST_MAX_PARAMS_BILLION,
    LEGACY_STUDENT_MODELS,
    StudentModel,
    model_snapshot,
    tier_for_params,
)
from lib.models import AgentModelTier, Pipeline, PipelinePhaseType, StudentModelEntry
from lib.preflight import feasibility_to_api

load_dotenv()

logger = logging.getLogger(__name__)

DEFAULT_HF_MODEL_ORGS = "meta-llama,microsoft,Qwen,mistralai,google"
SYNC_MAX_AGE = timedelta(hours=24)
# Dopo un tentativo fallito (HF giù, rete assente) non si riprova a ogni
# richiesta del wizard.
SYNC_RETRY_AFTER = timedelta(minutes=10)

# Anche se marcati "conversational": pesi quantizzati o convertiti per altri
# runtime, modelli base, classificatori di sicurezza (Llama-Guard).
_EXCLUDED_NAME = re.compile(
    r"gguf|awq|gptq|fp8|int4|int8|bnb|4bit|8bit|mlx|onnx|exl2|[-_]base(?![a-z])|guard", re.IGNORECASE
)

# Default di un tier, se non indicato con LLMA_DEFAULT_STUDENT_MODEL_<TIER>: il
# più scaricato con almeno questi parametri. Senza soglia, nel tier "fast"
# vincerebbero modelli giocattolo da meno di 1B, i più scaricati in assoluto.
_DEFAULT_MIN_PARAMS_BILLION = {
    AgentModelTier.fast: 3,
    AgentModelTier.balanced: 10,
    AgentModelTier.max_quality: 100,
}

# Fase di riferimento per dire nel wizard se un modello gira sulla GPU
# locale: il fine-tuning è tra le più esigenti (training).
_REFERENCE_PHASE = PipelinePhaseType.fine_tuning


class StudentModelNotAvailableError(Exception):
    code = "student_model_not_available"

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


@dataclass
class HfCandidate:
    id: str
    params_billion: float
    license: str | None
    gated: bool
    downloads: int
    last_modified: datetime | None


@dataclass
class _SyncStatus:
    running: bool = False
    last_attempt_at: datetime | None = None
    last_error: str | None = None
    # HF_TOKEN presente ma rifiutato (es. scaduto): la sincronizzazione
    # riesce lo stesso, senza i modelli gated.
    token_warning: str | None = None


_status = _SyncStatus()
# Riferimenti ai task in background: senza, il garbage collector potrebbe
# raccoglierli prima che finiscano.
_background_tasks: set[asyncio.Task] = set()


def hf_model_orgs() -> list[str]:
    value = os.environ.get("LLMA_HF_MODEL_ORGS", DEFAULT_HF_MODEL_ORGS)
    return [org.strip() for org in value.split(",") if org.strip()]


# Una ricerca per tier (filtro sui parametri di HF, estremi inclusi: il tier
# definitivo lo decide tier_for_params): con una sola ricerca per
# organizzazione i più scaricati sarebbero tutti piccoli e i tier alti
# resterebbero vuoti.
_HF_PARAMS_RANGE_BY_TIER = {
    AgentModelTier.fast: f"max:{FAST_MAX_PARAMS_BILLION}B",
    AgentModelTier.balanced: f"min:{FAST_MAX_PARAMS_BILLION}B,max:{BALANCED_MAX_PARAMS_BILLION}B",
    AgentModelTier.max_quality: f"min:{BALANCED_MAX_PARAMS_BILLION}B",
}


def fetch_hf_candidates(orgs: list[str], token: str | None, per_org_and_tier: int = 25) -> list[HfCandidate]:
    """Interroga HF (bloccante: chiamare fuori dall'event loop). Solleva se
    anche una sola ricerca fallisce: meglio tenere il catalogo precedente che
    sostituirlo con uno a cui mancano interi fornitori."""
    # False e non None: con None huggingface_hub rilegge da sé HF_TOKEN
    # dall'ambiente, anche quando usable_hf_token l'ha appena scartato.
    api = HfApi(token=token or False)
    candidates: dict[str, HfCandidate] = {}
    for org in orgs:
        for params_range in _HF_PARAMS_RANGE_BY_TIER.values():
            infos = api.list_models(
                author=org,
                pipeline_tag="text-generation",
                num_parameters=params_range,
                sort="downloads",
                limit=per_org_and_tier,
                expand=["safetensors", "gated", "downloads", "tags", "lastModified", "cardData"],
            )
            for info in infos:
                candidate = candidate_from_hf(info)
                if candidate is None or candidate.id in candidates:
                    continue
                if candidate.gated and not _has_access(api, candidate.id, token):
                    continue
                candidates[candidate.id] = candidate
    return list(candidates.values())


def candidate_from_hf(info) -> HfCandidate | None:
    """Il ModelInfo di HF come candidato, None se non è un modello student
    utilizzabile."""
    tags = info.tags or []
    params = getattr(info.safetensors, "total", None) if info.safetensors else None
    if "conversational" not in tags or not params or _EXCLUDED_NAME.search(info.id):
        return None
    license_tag = next((tag.removeprefix("license:") for tag in tags if tag.startswith("license:")), None)
    card_license = (info.card_data or {}).get("license") if info.card_data else None
    return HfCandidate(
        id=info.id,
        params_billion=round(params / 1e9, 1),
        license=license_tag or card_license,
        gated=bool(info.gated),  # False, oppure "auto"/"manual"
        downloads=info.downloads or 0,
        last_modified=info.last_modified,
    )


def usable_hf_token(token: str | None) -> tuple[str | None, str | None]:
    """(token da usare, avviso). Un token scaduto o revocato non va usato:
    HF rifiuta con 401 anche le ricerche sui modelli pubblici, e il catalogo
    smetterebbe del tutto di aggiornarsi. Senza token si perdono solo i
    modelli gated, e l'avviso spiega perché."""
    if token is None:
        return None, None
    try:
        HfApi(token=token).whoami()
        return token, None
    except HfHubHTTPError as exc:
        if getattr(exc.response, "status_code", None) not in (401, 403):
            raise
        # Il motivo leggibile (es. 'User Access Token "Development" is
        # expired') è in server_message o, se vuoto, nell'ultima riga del messaggio.
        reason = getattr(exc, "server_message", None) or str(exc).strip().splitlines()[-1]
        return None, f"HF_TOKEN rifiutato da Hugging Face ({reason.strip()}): i modelli gated sono esclusi."


def _has_access(api: HfApi, repo_id: str, token: str | None) -> bool:
    if token is None:
        return False
    try:
        api.auth_check(repo_id)
        return True
    except (GatedRepoError, RepositoryNotFoundError):
        return False


async def sync_student_models(db: AsyncSession) -> None:
    """Riscrive il catalogo con i modelli trovati ora su HF. In caso di errore
    lascia il catalogo com'era e registra il motivo (vedi sync_status)."""
    if _status.running:
        return
    _status.running = True
    _status.last_attempt_at = datetime.now(timezone.utc)
    try:
        token, _status.token_warning = await asyncio.to_thread(usable_hf_token, os.environ.get("HF_TOKEN") or None)
        if _status.token_warning:
            logger.warning(_status.token_warning)
        candidates = await asyncio.to_thread(fetch_hf_candidates, hf_model_orgs(), token)
        synced_at = datetime.now(timezone.utc)
        await db.execute(delete(StudentModelEntry))
        for candidate in candidates:
            db.add(
                StudentModelEntry(
                    id=candidate.id,
                    tier=tier_for_params(candidate.params_billion),
                    paramsBillion=candidate.params_billion,
                    license=candidate.license,
                    gated=candidate.gated,
                    downloads=candidate.downloads,
                    lastModified=candidate.last_modified,
                    syncedAt=synced_at,
                )
            )
        await db.commit()
        _status.last_error = None
        logger.info("Catalogo modelli student sincronizzato: %d modelli", len(candidates))
    except Exception as exc:
        await db.rollback()
        _status.last_error = f"{type(exc).__name__}: {exc}"
        logger.warning("Sincronizzazione del catalogo modelli student fallita", exc_info=True)
    finally:
        _status.running = False


def sync_in_background_if_stale(last_synced_at: datetime | None) -> None:
    now = datetime.now(timezone.utc)
    if _status.running:
        return
    if last_synced_at is not None and now - _as_utc(last_synced_at) < SYNC_MAX_AGE:
        return
    if _status.last_attempt_at is not None and now - _status.last_attempt_at < SYNC_RETRY_AFTER:
        return
    sync_in_background()


def sync_in_background() -> None:
    """Sincronizzazione senza far aspettare chi la avvia. All'avvio di
    FastAPI si fa sempre, anche con un catalogo recente: HF_TOKEN o
    LLMA_HF_MODEL_ORGS potrebbero essere cambiati (es. token rinnovato, o
    licenza appena accettata su HF) e aspettare le 24 ore non avrebbe senso."""
    if _status.running:
        return

    async def run() -> None:
        async with async_session() as db:
            await sync_student_models(db)

    task = asyncio.create_task(run())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def get_catalog(db: AsyncSession) -> dict:
    """Catalogo per il wizard: per ogni tier il default e le opzioni (le più
    scaricate prima), ciascuna con l'indicazione se gira sulla GPU locale."""
    entries = list(
        (await db.execute(select(StudentModelEntry).order_by(StudentModelEntry.downloads.desc()))).scalars().all()
    )
    last_synced_at = max((entry.syncedAt for entry in entries), default=None)
    sync_in_background_if_stale(last_synced_at)

    simulated = EXECUTION_MODE == "simulated"
    capabilities = None if simulated else await asyncio.to_thread(read_published_capabilities)

    tiers = {}
    for tier in AgentModelTier:
        tier_entries = [entry for entry in entries if entry.tier == tier]
        default = default_for_tier(tier, tier_entries)
        tiers[tier.value] = {
            "default": default.id if default else None,
            "options": [_catalog_option(entry, simulated, capabilities) for entry in tier_entries],
        }

    return {
        "tiers": tiers,
        "lastSyncedAt": last_synced_at,
        "syncing": _status.running,
        "syncError": _status.last_error,
        "tokenWarning": _status.token_warning,
    }


def _catalog_option(entry: StudentModelEntry, simulated: bool, capabilities) -> dict:
    # In simulazione ogni fase gira ovunque (come in lib.preflight).
    feasibility = (
        Feasibility(ok=True)
        if simulated
        else check_local_feasibility(_student_model(entry), _REFERENCE_PHASE, capabilities)
    )
    return {
        "id": entry.id,
        "paramsBillion": entry.paramsBillion,
        "license": entry.license,
        "gated": entry.gated,
        "downloads": entry.downloads,
        "localAvailable": feasibility.ok,
        "localStrategy": feasibility.strategy,
        "localUnavailableReason": feasibility_to_api(feasibility),
    }


def default_for_tier(tier: AgentModelTier, tier_entries: list[StudentModelEntry]) -> StudentModelEntry | None:
    """tier_entries ordinate per download decrescenti."""
    configured = os.environ.get(f"LLMA_DEFAULT_STUDENT_MODEL_{tier.value.upper()}")
    if configured:
        match = next((entry for entry in tier_entries if entry.id == configured), None)
        if match is not None:
            return match
    min_params = _DEFAULT_MIN_PARAMS_BILLION[tier]
    return next((entry for entry in tier_entries if entry.paramsBillion >= min_params), None) or next(
        iter(tier_entries), None
    )


async def resolve_student_model(
    db: AsyncSession, tier: AgentModelTier, agent_model: str | None
) -> StudentModelEntry:
    """Il modello con cui creare una pipeline: quello scelto nel wizard, che
    deve essere nel catalogo e nel tier indicato, oppure il default del tier."""
    if agent_model is not None:
        entry = await db.get(StudentModelEntry, agent_model)
        if entry is None:
            raise StudentModelNotAvailableError(
                f"Il modello {agent_model} non è (più) nel catalogo dei modelli student disponibili."
            )
        if entry.tier != tier:
            raise StudentModelNotAvailableError(
                f"Il modello {agent_model} ({entry.paramsBillion:g}B parametri) non appartiene al livello scelto."
            )
        return entry

    result = await db.execute(
        select(StudentModelEntry).where(StudentModelEntry.tier == tier).order_by(StudentModelEntry.downloads.desc())
    )
    default = default_for_tier(tier, list(result.scalars().all()))
    if default is None:
        raise StudentModelNotAvailableError(
            "Nessun modello student disponibile per il livello scelto: il catalogo è vuoto o non ancora "
            "sincronizzato con Hugging Face."
        )
    return default


def snapshot_for(entry: StudentModelEntry) -> dict:
    return model_snapshot(_student_model(entry), license=entry.license, gated=entry.gated)


async def migrate_legacy_agent_models(db: AsyncSession) -> None:
    """Pipeline create prima del catalogo HF: agentModel era un id interno
    ("phi-mini-instruct", ...). Diventa il repo HF, con il relativo snapshot."""
    result = await db.execute(select(Pipeline).where(Pipeline.agentModelInfo.is_(None)))
    for pipeline in result.scalars().all():
        model = LEGACY_STUDENT_MODELS.get(pipeline.agentModel)
        if model is None:
            continue
        pipeline.agentModel = model.id
        # Licenza e gated non erano registrati: restano ignoti (None).
        pipeline.agentModelInfo = model_snapshot(model, license=None, gated=None)
    await db.commit()


def _student_model(entry: StudentModelEntry) -> StudentModel:
    return StudentModel(id=entry.id, hf_repo=entry.id, params_billion=entry.paramsBillion)


def _as_utc(value: datetime) -> datetime:
    # SQLite restituisce datetime senza fuso: sono comunque UTC.
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
