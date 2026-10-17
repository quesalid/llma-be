import pytest
from botocore.exceptions import ClientError, ConnectionClosedError

import lib.cloud.object_store as object_store
from lib.backends.errors import RunRejected
from lib.cloud.object_store import ObjectStore
from lib.models import JobErrorCode


class FlakyS3:
    """Chiude la connessione le prime `failures` volte, poi carica."""

    def __init__(self, failures: int):
        self.failures = failures
        self.uploads = 0

    def upload_file(self, path, bucket, key):
        self.uploads += 1
        if self.uploads <= self.failures:
            raise ConnectionClosedError(endpoint_url="https://s3.example/" + key)


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(object_store, "TRANSFER_RETRY_SECONDS", 0)


def store(client) -> ObjectStore:
    return ObjectStore("https://s3.example", "gra", "a", "s", "bucket", client=client)


def test_a_transfer_interrupted_by_the_network_is_repeated(tmp_path):
    client = FlakyS3(failures=2)

    store(client).upload_file(tmp_path / "adapter.safetensors", "runs/J/inputs/model/adapter.safetensors")

    assert client.uploads == 3


def test_after_the_last_attempt_the_cloud_is_reported_unavailable(tmp_path):
    client = FlakyS3(failures=object_store.TRANSFER_ATTEMPTS)

    with pytest.raises(RunRejected) as error:
        store(client).upload_file(tmp_path / "a", "k")

    assert error.value.code == JobErrorCode.cloud_unavailable
    assert client.uploads == object_store.TRANSFER_ATTEMPTS


def test_a_refused_transfer_is_not_repeated(tmp_path):
    class Refusing:
        uploads = 0

        def upload_file(self, *args):
            self.uploads += 1
            raise ClientError({"Error": {"Code": "AccessDenied"}}, "PutObject")

    client = Refusing()
    with pytest.raises(RunRejected):
        store(client).upload_file(tmp_path / "a", "k")

    assert client.uploads == 1
