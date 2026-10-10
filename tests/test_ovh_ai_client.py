import httpx
import pytest

import lib.cloud.ovh_ai as ovh_ai
from lib.backends.errors import RunRejected
from lib.cloud.ovh_ai import OvhAiClient
from lib.models import JobErrorCode


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(ovh_ai.time, "sleep", lambda seconds: None)


def client(handler) -> tuple[OvhAiClient, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    return OvhAiClient("tok", "GRA", transport=httpx.MockTransport(record)), requests


def test_requests_go_to_the_regional_api_with_the_token():
    ovh, requests = client(lambda r: httpx.Response(200, json={"id": "j1"}))

    assert ovh.submit_job({"image": "x"}) == {"id": "j1"}
    assert str(requests[0].url) == "https://gra.ai.cloud.ovh.net/v1/job"
    assert requests[0].headers["Authorization"] == "Bearer tok"


def test_rejected_token():
    ovh, _ = client(lambda r: httpx.Response(401, json={"message": "unauthorized"}))

    with pytest.raises(RunRejected) as raised:
        ovh.get_job("j1")

    assert raised.value.code == JobErrorCode.cloud_auth_failed


def test_temporary_errors_are_retried():
    replies = iter([httpx.Response(503), httpx.Response(200, json={"status": {"state": "RUNNING"}})])
    ovh, requests = client(lambda r: next(replies))

    assert ovh.get_job("j1")["status"]["state"] == "RUNNING"
    assert len(requests) == 2


def test_refused_job_explains_why():
    ovh, _ = client(lambda r: httpx.Response(400, json={"message": "quota GPU superata"}))

    with pytest.raises(RunRejected) as raised:
        ovh.submit_job({"image": "x"})

    assert raised.value.code == JobErrorCode.cloud_unavailable
    assert "quota GPU superata" in raised.value.message


def test_missing_job_and_killing_a_finished_one_are_not_errors():
    ovh, _ = client(lambda r: httpx.Response(404 if r.method == "GET" else 409, json={}))

    assert ovh.get_job("j1") is None
    ovh.kill_job("j1")


def test_datastore_is_registered_only_once():
    existing: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"alias": "llma-s3"}) if existing else httpx.Response(404, json={})
        existing.add("llma-s3")
        return httpx.Response(200, json={})

    ovh, requests = client(handler)
    ovh.ensure_s3_datastore("llma-s3", "https://s3.gra.io.cloud.ovh.net", "gra", "AK", "SK")
    ovh.ensure_s3_datastore("llma-s3", "https://s3.gra.io.cloud.ovh.net", "gra", "AK", "SK")

    assert [r.method for r in requests] == ["GET", "POST", "GET"]
    body = httpx.Request("POST", "/", content=requests[1].content).read()
    assert b'"type": "s3"' in body or b'"type":"s3"' in body
