"""
    I file dei run nel cloud: un bucket S3 (Object Storage di OVHcloud), una
    cartella (prefisso) per run. Il backend vi carica spec, codice e dati in
    ingresso; il job, che monta il prefisso come cartella, vi scrive stato,
    risultati e checkpoint.

    Le interruzioni di rete si riprovano: ogni richiesta fino a
    REQUEST_ATTEMPTS volte (botocore), e i trasferimenti di file, che
    l'adapter rende lunghi e multipart, si ripetono interi fino a
    TRANSFER_ATTEMPTS volte (una connessione chiusa durante una parte ha
    già fatto fallire l'invio di un run).
"""
import json
import time
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

REQUEST_ATTEMPTS = 10
TRANSFER_ATTEMPTS = 4
TRANSFER_RETRY_SECONDS = 5

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode


class ObjectStore:
    def __init__(self, endpoint: str, region: str, access_key: str, secret_key: str, bucket: str, client=None):
        self.bucket = bucket
        self._s3 = client or boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(retries={"max_attempts": REQUEST_ATTEMPTS, "mode": "standard"}),
        )

    def upload_bytes(self, key: str, data: bytes) -> None:
        self._call(self._s3.put_object, Bucket=self.bucket, Key=key, Body=data)

    def upload_file(self, path: Path, key: str) -> None:
        self._transfer(self._s3.upload_file, str(path), self.bucket, key)

    def upload_dir(self, directory: Path, prefix: str) -> None:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                self.upload_file(path, prefix + path.relative_to(directory).as_posix())

    def copy(self, source_key: str, key: str) -> None:
        """Copia dentro il bucket, senza passare dalla macchina locale."""
        self._transfer(self._s3.copy, {"Bucket": self.bucket, "Key": source_key}, self.bucket, key)

    def sizes(self, prefix: str) -> dict[str, int]:
        """{chiave: dimensione in byte} degli oggetti sotto prefix."""
        sizes: dict[str, int] = {}
        token = None
        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            page = self._call(self._s3.list_objects_v2, **kwargs)
            sizes.update({item["Key"]: item["Size"] for item in page.get("Contents", [])})
            token = page.get("NextContinuationToken")
            if not token:
                return sizes

    def read_bytes(self, key: str) -> bytes | None:
        try:
            return self._s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404"):
                return None
            raise _unavailable(exc) from exc
        except BotoCoreError as exc:
            raise _unavailable(exc) from exc

    def read_json(self, key: str) -> dict | None:
        data = self.read_bytes(key)
        if data is None:
            return None
        try:
            return json.loads(data)
        except ValueError:
            return None  # scritto a metà durante una sincronizzazione: si rilegge al prossimo poll

    def keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        token = None
        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            page = self._call(self._s3.list_objects_v2, **kwargs)
            keys += [item["Key"] for item in page.get("Contents", [])]
            token = page.get("NextContinuationToken")
            if not token:
                return keys

    def download_prefix(self, prefix: str, directory: Path, skip: tuple[str, ...] = ()) -> None:
        """Copia in directory i file sotto prefix, tranne quelli il cui
        percorso relativo inizia con uno dei prefissi in skip."""
        for key in self.keys(prefix):
            relative = key[len(prefix):]
            if not relative or relative.endswith("/") or relative.startswith(skip):
                continue
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            self._transfer(self._s3.download_file, self.bucket, key, str(target))

    def delete(self, key: str) -> None:
        self._call(self._s3.delete_object, Bucket=self.bucket, Key=key)

    def delete_prefix(self, prefix: str) -> None:
        keys = self.keys(prefix)
        for start in range(0, len(keys), 1000):
            batch = [{"Key": key} for key in keys[start : start + 1000]]
            self._call(self._s3.delete_objects, Bucket=self.bucket, Delete={"Objects": batch})

    def _transfer(self, method, *args):
        """Un trasferimento di file, ripetuto se la rete lo interrompe (non se
        il servizio lo rifiuta: ClientError)."""
        for attempt in range(1, TRANSFER_ATTEMPTS + 1):
            try:
                return method(*args)
            except BotoCoreError as exc:
                if attempt == TRANSFER_ATTEMPTS:
                    raise _unavailable(exc) from exc
                time.sleep(TRANSFER_RETRY_SECONDS * attempt)
            except ClientError as exc:
                raise _unavailable(exc) from exc

    def _call(self, method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except (BotoCoreError, ClientError) as exc:
            raise _unavailable(exc) from exc


def _unavailable(exc: Exception) -> RunRejected:
    return RunRejected(JobErrorCode.cloud_unavailable, f"Object Storage non accessibile: {exc}")
