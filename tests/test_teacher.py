import httpx
import pytest

import lib.teacher as teacher
from lib.backends.errors import RunRejected
from lib.crypto import encrypt_secret
from lib.models import JobErrorCode, Pipeline
from lib.plugins.base import _teacher_spec
from lib.teacher import TeacherClient, TeacherModelOption, teacher_client_from_spec, teacher_option_for

MISTRAL = TeacherModelOption.mistral_large


def reply(status: int, body: dict | None = None, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, json=body or {}, headers=headers or {}, request=httpx.Request("POST", "https://x"))


def ok_reply(text: str = "Ciao") -> httpx.Response:
    return reply(200, {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}})


@pytest.fixture
def sent(monkeypatch):
    """Le richieste inviate; le risposte si accodano in sent.replies."""

    class Recorder(list):
        replies: list = []

    calls = Recorder()

    def fake_post(url, json, headers, timeout):
        calls.append({"url": url, "json": json, "headers": headers})
        item = calls.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(teacher.httpx, "post", fake_post)
    monkeypatch.setattr(teacher.time, "sleep", lambda s: None)
    return calls


def test_openai_compatible_request_and_usage(sent):
    sent.replies = [ok_reply("Risposta del teacher")]
    client = TeacherClient(MISTRAL, "sk-test")

    text = client.chat([{"role": "user", "content": "Domanda"}], system="Sei un esperto.", max_tokens=100)

    assert text == "Risposta del teacher"
    request = sent[0]
    assert request["url"] == "https://api.mistral.ai/v1/chat/completions"
    assert request["headers"]["Authorization"] == "Bearer sk-test"
    assert request["json"]["model"] == "mistral-large-latest"
    assert request["json"]["messages"][0] == {"role": "system", "content": "Sei un esperto."}
    assert (client.usage.requests, client.usage.input_tokens, client.usage.output_tokens) == (1, 7, 2)


def test_model_name_can_be_overridden(sent, monkeypatch):
    monkeypatch.setenv("LLMA_TEACHER_MODEL_MISTRAL_LARGE", "mistral-medium-latest")
    sent.replies = [ok_reply()]

    TeacherClient(MISTRAL, "k").chat([{"role": "user", "content": "x"}])

    assert sent[0]["json"]["model"] == "mistral-medium-latest"


def test_retries_rate_limits_and_server_errors(sent):
    sent.replies = [
        reply(429, headers={"retry-after": "1"}),
        reply(503),
        httpx.ConnectError("rete giù"),
        ok_reply("finalmente"),
    ]

    assert TeacherClient(MISTRAL, "k").chat([{"role": "user", "content": "x"}]) == "finalmente"
    assert len(sent) == 4


def test_rate_limits_are_waited_out_longer_than_other_errors(sent, monkeypatch):
    waits = []
    monkeypatch.setattr(teacher.time, "sleep", waits.append)
    sent.replies = [reply(429)] * 6 + [ok_reply("finalmente")]

    # max_retries vale per gli altri errori, non per i limiti di frequenza.
    assert TeacherClient(MISTRAL, "k", max_retries=1).chat([{"role": "user", "content": "x"}]) == "finalmente"
    assert len(sent) == 7
    assert sum(waits) > 60  # abbastanza per un limite al minuto


def test_rate_limit_gives_up_eventually(sent, monkeypatch):
    monkeypatch.setattr(teacher.time, "sleep", lambda seconds: None)
    sent.replies = [reply(429, {"message": "Rate limit exceeded"})] * (teacher.RATE_LIMIT_RETRIES + 1)

    with pytest.raises(RunRejected) as raised:
        TeacherClient(MISTRAL, "k").chat([{"role": "user", "content": "x"}])

    assert raised.value.code == JobErrorCode.teacher_unavailable


def test_rejected_key_is_not_retried(sent):
    sent.replies = [reply(401, {"message": "Unauthorized"})]

    with pytest.raises(RunRejected) as raised:
        TeacherClient(MISTRAL, "chiave-sbagliata").chat([{"role": "user", "content": "x"}])

    assert raised.value.code == JobErrorCode.teacher_auth_failed
    assert "Unauthorized" in raised.value.message
    assert len(sent) == 1


def test_provider_down_after_all_retries(sent):
    sent.replies = [reply(503, {"error": {"message": "overloaded"}})] * (teacher.SERVER_ERROR_RETRIES + 1)

    with pytest.raises(RunRejected) as raised:
        TeacherClient(MISTRAL, "k", max_retries=2).chat([{"role": "user", "content": "x"}])

    assert raised.value.code == JobErrorCode.teacher_unavailable
    assert "overloaded" in raised.value.message


def test_a_provider_outage_of_a_few_minutes_is_waited_out(sent, monkeypatch):
    waits = []
    monkeypatch.setattr(teacher.time, "sleep", waits.append)
    sent.replies = [reply(503)] * teacher.SERVER_ERROR_RETRIES + [ok_reply("di nuovo su")]

    assert TeacherClient(MISTRAL, "k").chat([{"role": "user", "content": "x"}]) == "di nuovo su"
    assert sum(waits) > 4 * 60


def test_bad_request_is_reported_with_provider_message(sent):
    sent.replies = [reply(400, {"error": {"message": "Invalid model: mistral-xxl"}})]

    with pytest.raises(RunRejected) as raised:
        TeacherClient(MISTRAL, "k").chat([{"role": "user", "content": "x"}])

    assert raised.value.code == JobErrorCode.run_failed
    assert "Invalid model" in raised.value.message


def test_pipeline_teacher_reaches_the_runner_with_the_key_still_encrypted():
    pipeline = Pipeline(id="p", teacherModel="Mistral Large", teacherApiKeyEncrypted=encrypt_secret("sk-mistral"))

    spec_teacher = _teacher_spec(pipeline)

    assert spec_teacher["option"] == "mistral-large"
    assert "sk-mistral" not in spec_teacher["apiKeyEncrypted"]
    client = teacher_client_from_spec(spec_teacher)
    assert (client.option, client.api_key) == (MISTRAL, "sk-mistral")


def test_undecryptable_key_is_explained():
    with pytest.raises(RunRejected) as raised:
        teacher_client_from_spec({"option": "mistral-large", "apiKeyEncrypted": "non-cifrata"})

    assert raised.value.code == JobErrorCode.teacher_auth_failed
    assert "TEACHER_API_KEY_ENCRYPTION_KEY" in raised.value.message


def test_display_name_lookup():
    assert teacher_option_for("Kimi K2") == TeacherModelOption.kimi_k2
    assert teacher_option_for("Teacher sconosciuto") is None
