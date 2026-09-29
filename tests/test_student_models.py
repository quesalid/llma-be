import asyncio
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import lib.student_models as student_models
from lib.db import Base
from lib.model_catalog import tier_for_params
from lib.models import AgentModelTier, Criticality, Pipeline, StudentModelEntry


def hf_info(repo_id, params=8e9, tags=("conversational", "license:apache-2.0"), gated=False, downloads=100):
    return SimpleNamespace(
        id=repo_id,
        tags=list(tags),
        safetensors=SimpleNamespace(total=params) if params else None,
        gated=gated,
        downloads=downloads,
        last_modified=None,
        card_data=None,
    )


@pytest.fixture(autouse=True)
def fresh_sync_status(monkeypatch):
    # Lo stato della sincronizzazione è globale al modulo: ogni test parte pulito.
    monkeypatch.setattr(student_models, "_status", student_models._SyncStatus())
    # Niente HF_TOKEN dal .env: la sua verifica chiamerebbe davvero Hugging Face.
    monkeypatch.delenv("HF_TOKEN", raising=False)


@pytest.fixture
def db_session(tmp_path):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'catalog.db'}")

    async def create_schema():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    asyncio.run(create_schema())
    return async_sessionmaker(engine, expire_on_commit=False)


def entry(repo_id, params, downloads=0):
    return StudentModelEntry(id=repo_id, tier=tier_for_params(params), paramsBillion=params, downloads=downloads)


@pytest.mark.parametrize(
    ("params", "tier"),
    [
        (0.5, AgentModelTier.fast),
        (9.9, AgentModelTier.fast),
        (10, AgentModelTier.balanced),
        (100, AgentModelTier.balanced),
        (100.1, AgentModelTier.max_quality),
    ],
)
def test_tier_thresholds(params, tier):
    assert tier_for_params(params) == tier


def test_candidate_keeps_instruct_models_with_known_size():
    candidate = student_models.candidate_from_hf(hf_info("Qwen/Qwen3-8B", params=8.19e9))

    assert candidate.params_billion == 8.2
    assert candidate.license == "apache-2.0"
    assert not candidate.gated


@pytest.mark.parametrize(
    "info",
    [
        hf_info("org/base-model", tags=("license:mit",)),  # non conversational
        hf_info("org/unknown-size", params=None),
        hf_info("Qwen/Qwen3-8B-Base"),
        hf_info("Qwen/Qwen3-8B-AWQ"),
        hf_info("org/model-GGUF"),
        hf_info("Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"),
        hf_info("meta-llama/Llama-Guard-3-8B"),
    ],
)
def test_candidate_rejects_unusable_models(info):
    assert student_models.candidate_from_hf(info) is None


def test_gated_models_need_token_access(monkeypatch):
    listed = [hf_info("open/model"), hf_info("meta-llama/gated-ok", gated="manual"), hf_info("google/gated-no", gated="auto")]

    class FakeHfApi:
        def __init__(self, token=None):
            self.token = token

        def list_models(self, **kwargs):
            # Stessi modelli per ogni tier: i duplicati vanno scartati.
            return listed

        def auth_check(self, repo_id):
            if repo_id != "meta-llama/gated-ok":
                raise GatedRepoError("no access", response=SimpleNamespace(headers={}, status_code=403, request=None))

    monkeypatch.setattr(student_models, "HfApi", FakeHfApi)

    with_token = student_models.fetch_hf_candidates(["org"], token="hf_x")
    without_token = student_models.fetch_hf_candidates(["org"], token=None)

    assert [c.id for c in with_token] == ["open/model", "meta-llama/gated-ok"]
    assert [c.id for c in without_token] == ["open/model"]


def test_rejected_token_is_dropped_with_a_warning(monkeypatch):
    class ExpiredTokenApi:
        def __init__(self, token=None):
            pass

        def whoami(self):
            response = SimpleNamespace(headers={}, status_code=401, request=None)
            raise HfHubHTTPError("401 Unauthorized", response=response, server_message="Token is expired")

    monkeypatch.setattr(student_models, "HfApi", ExpiredTokenApi)

    token, warning = student_models.usable_hf_token("hf_expired")

    assert token is None
    assert "Token is expired" in warning


def test_default_is_most_downloaded_above_toy_size(monkeypatch):
    monkeypatch.delenv("LLMA_DEFAULT_STUDENT_MODEL_FAST", raising=False)
    tier_entries = [entry("tiny", 0.5, 1000), entry("good", 7.6, 500), entry("other", 3.8, 100)]

    assert student_models.default_for_tier(AgentModelTier.fast, tier_entries).id == "good"


def test_default_can_be_pinned(monkeypatch):
    monkeypatch.setenv("LLMA_DEFAULT_STUDENT_MODEL_FAST", "other")
    tier_entries = [entry("good", 7.6, 500), entry("other", 3.8, 100)]

    assert student_models.default_for_tier(AgentModelTier.fast, tier_entries).id == "other"


def test_resolve_student_model(db_session, monkeypatch):
    monkeypatch.delenv("LLMA_DEFAULT_STUDENT_MODEL_FAST", raising=False)

    async def scenario():
        async with db_session() as db:
            db.add_all([entry("small/a", 3.8, 10), entry("small/b", 7.0, 50), entry("mid/c", 32, 5)])
            await db.commit()

            chosen = await student_models.resolve_student_model(db, AgentModelTier.fast, "small/a")
            default = await student_models.resolve_student_model(db, AgentModelTier.fast, None)
            with pytest.raises(student_models.StudentModelNotAvailableError):
                await student_models.resolve_student_model(db, AgentModelTier.fast, "mid/c")  # tier sbagliato
            with pytest.raises(student_models.StudentModelNotAvailableError):
                await student_models.resolve_student_model(db, AgentModelTier.fast, "gone/model")
            with pytest.raises(student_models.StudentModelNotAvailableError):
                await student_models.resolve_student_model(db, AgentModelTier.max_quality, None)  # tier vuoto
            return chosen.id, default.id

    assert asyncio.run(scenario()) == ("small/a", "small/b")


def test_failed_sync_keeps_previous_catalog(db_session, monkeypatch):
    def hf_down(*args, **kwargs):
        raise ConnectionError("HF non raggiungibile")

    monkeypatch.setattr(student_models, "fetch_hf_candidates", hf_down)

    async def scenario():
        async with db_session() as db:
            db.add(entry("small/a", 3.8))
            await db.commit()
            await student_models.sync_student_models(db)
            return [option["id"] for option in (await student_models.get_catalog(db))["tiers"]["fast"]["options"]]

    assert asyncio.run(scenario()) == ["small/a"]
    assert "HF non raggiungibile" in student_models._status.last_error


def test_legacy_pipelines_are_migrated_to_hf_repos(db_session):
    async def scenario():
        async with db_session() as db:
            db.add(
                Pipeline(
                    id="old",
                    name="old",
                    description="",
                    modelClass="c",
                    currentPhaseIndex=0,
                    criticality=Criticality.low,
                    agentModel="llama-70b-instruct",
                    teacherModel="GPT-4o",
                    budget=1,
                )
            )
            await db.commit()
            await student_models.migrate_legacy_agent_models(db)
            return await db.get(Pipeline, "old")

    pipeline = asyncio.run(scenario())

    assert pipeline.agentModel == "meta-llama/Llama-3.3-70B-Instruct"
    assert pipeline.agentModelInfo["tier"] == "balanced"
    assert pipeline.agentModelInfo["params_billion"] == 70.6
