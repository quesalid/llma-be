"""
    Client minimo dell'API di OVHcloud AI Training
    (https://<region>.ai.cloud.ovh.net, specifica in /swagger.json).
    Autenticazione con un token AI (ruolo ai_training_operator) nell'header
    Authorization: Bearer.

    Gli errori diventano RunRejected con un codice che dice cosa fare: token
    rifiutato (cloud_auth_failed), servizio che non risponde nemmeno dopo i
    tentativi o che rifiuta la richiesta, es. quote GPU (cloud_unavailable).
"""
import time

import httpx

from lib.backends.errors import RunRejected
from lib.models import JobErrorCode

MAX_RETRIES = 3
RETRY_STATUSES = {429, 500, 502, 503, 504}


class OvhAiClient:
    def __init__(self, token: str, region: str, timeout: float = 30, transport: httpx.BaseTransport | None = None):
        self._client = httpx.Client(
            base_url=f"https://{region.lower()}.ai.cloud.ovh.net/v1",
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
            transport=transport,
        )

    def ensure_s3_datastore(self, alias: str, endpoint: str, region: str, access_key: str, secret_key: str) -> None:
        """Registra il bucket S3 come datastore dei job, se non c'è già:
        i volumi dei job lo montano per alias."""
        if self._request("GET", f"/data/{alias}", allow_404=True) is not None:
            return
        self._request(
            "POST",
            "/data",
            json={
                "alias": alias,
                "type": "s3",
                "owner": "customer",
                "endpoint": endpoint,
                "credentials": {"s3": {"accessKey": access_key, "secretKey": secret_key, "region": region}},
            },
        )

    def submit_job(self, spec: dict) -> dict:
        return self._request("POST", "/job", json=spec)

    def get_job(self, job_id: str) -> dict | None:
        return self._request("GET", f"/job/{job_id}", allow_404=True)

    def kill_job(self, job_id: str) -> None:
        # Idempotente: un job già finito o inesistente non è un errore.
        self._request("PUT", f"/job/{job_id}/kill", allow_404=True, allow_conflict=True)

    def push_data(self, job_id: str) -> None:
        """Copia nel bucket i file scritti finora dal job (avanzamento,
        checkpoint): senza, i volumi si sincronizzano solo a fine job."""
        self._request(
            "POST", f"/job/{job_id}/datasync", json={"direction": "push", "manual": True}, allow_conflict=True
        )

    def job_log(self, job_id: str) -> str:
        try:
            response = self._client.get(f"/job/{job_id}/log")
        except httpx.HTTPError:
            return ""
        return response.text if response.status_code == 200 else ""

    def _request(self, method: str, path: str, *, json=None, allow_404=False, allow_conflict=False):
        for attempt in range(MAX_RETRIES):
            try:
                response = self._client.request(method, path, json=json)
            except httpx.HTTPError as exc:
                if attempt == MAX_RETRIES - 1:
                    raise RunRejected(
                        JobErrorCode.cloud_unavailable, f"OVHcloud AI Training non raggiungibile ({exc})."
                    ) from exc
                time.sleep(2**attempt)
                continue
            if response.status_code in RETRY_STATUSES and attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)
                continue
            break
        if response.status_code in (401, 403):
            raise RunRejected(
                JobErrorCode.cloud_auth_failed,
                f"OVHcloud ha rifiutato il token AI Training (HTTP {response.status_code}): controlla OVH_AI_TOKEN "
                "e che abbia il ruolo ai_training_operator.",
            )
        if response.status_code == 404 and allow_404:
            return None
        if response.status_code == 409 and allow_conflict:
            return None
        if response.status_code >= 400:
            raise RunRejected(
                JobErrorCode.cloud_unavailable,
                f"OVHcloud AI Training ha rifiutato la richiesta {method} {path} "
                f"(HTTP {response.status_code}): {_error_detail(response)}",
            )
        return response.json() if response.content else {}


def _error_detail(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    return str(body.get("message") or body)[:300] if isinstance(body, dict) else str(body)[:300]
