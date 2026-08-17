"""Ephemeral NASA Earthdata S3 credentials for range-addressable Daymet data."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from src.ingest.credentials import redact_secret, resolve_local_secret

EARTHDATA_PROXY_ENV = "PHASE2_EARTHDATA_PROXY"


def _proxy_value() -> str | None:
    """Read an optional task-local proxy without rendering credentials."""

    import os

    value = os.environ.get(EARTHDATA_PROXY_ENV, "").strip()
    return value or None

EARTHDATA_S3_CREDENTIALS_ENDPOINT = (
    "https://data.ornldaac.earthdata.nasa.gov/s3credentials"
)
TRANSIENT_HTTP_STATUSES = {429, 500, 502, 503, 504}


class EarthdataCredentialError(RuntimeError):
    """Raised when Earthdata cannot issue usable temporary S3 credentials."""


class HttpResponse(Protocol):
    status_code: int
    text: str

    def json(self) -> Any: ...


class HttpSession(Protocol):
    def get(self, url: str, *, headers: dict[str, str], timeout: float) -> HttpResponse: ...


@dataclass(frozen=True)
class EarthdataS3Credentials:
    access_key_id: str
    secret_access_key: str
    session_token: str
    expiration: datetime

    def s3fs_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {
            "key": self.access_key_id,
            "secret": self.secret_access_key,
            "token": self.session_token,
            "client_kwargs": {"region_name": "us-west-2"},
        }
        proxy = _proxy_value()
        if proxy:
            options["config_kwargs"] = {"proxies": {"http": proxy, "https": proxy}}
        return options

    def public_summary(self) -> dict[str, Any]:
        return {
            "provider": "NASA Earthdata ORNL DAAC",
            "region": "us-west-2",
            "expiration": self.expiration.isoformat(),
            "credential_values_persisted": False,
        }


def _expiration(value: object) -> datetime:
    if isinstance(value, (int, float)):
        # Earthdata endpoints have used epoch seconds in some deployments.
        return datetime.fromtimestamp(float(value), UTC)
    rendered = str(value or "").strip().replace("Z", "+00:00")
    if not rendered:
        raise EarthdataCredentialError("Earthdata response is missing credential expiration")
    try:
        parsed = datetime.fromisoformat(rendered)
    except ValueError as exc:
        raise EarthdataCredentialError("Earthdata credential expiration is invalid") from exc
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def fetch_earthdata_s3_credentials(
    *,
    bearer_token: str | None = None,
    session: HttpSession | None = None,
    timeout: float = 60.0,
    retry_delays: Sequence[float] = (1.0, 3.0),
) -> EarthdataS3Credentials:
    token = bearer_token or resolve_local_secret("NASA_EARTHDATA_TOKEN")
    if session is None:
        try:
            import requests
        except ImportError as exc:
            raise RuntimeError("requests is required for Earthdata credential exchange") from exc
        session = requests.Session()
        session.trust_env = False
        proxy = _proxy_value()
        if proxy:
            session.proxies.update({"http": proxy, "https": proxy})
    attempts = len(retry_delays) + 1
    payload: Any = None
    for attempt in range(1, attempts + 1):
        try:
            response = session.get(
                EARTHDATA_S3_CREDENTIALS_ENDPOINT,
                headers={"Authorization": f"Bearer {token}"},
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001 - must redact all transport failures
            if attempt < attempts:
                time.sleep(max(0.0, float(retry_delays[attempt - 1])))
                continue
            raise EarthdataCredentialError(
                "Earthdata credential request failed after "
                f"{attempts} attempts: {redact_secret(exc, [token])[:500]}"
            ) from None
        if response.status_code != 200:
            excerpt = redact_secret(response.text[:500], [token])
            if response.status_code in TRANSIENT_HTTP_STATUSES and attempt < attempts:
                time.sleep(max(0.0, float(retry_delays[attempt - 1])))
                continue
            raise EarthdataCredentialError(
                f"Earthdata credential HTTP {response.status_code}: {excerpt}"
            )
        try:
            payload = response.json()
        except Exception as exc:  # noqa: BLE001 - body reads can fail after HTTP 200
            if attempt < attempts:
                time.sleep(max(0.0, float(retry_delays[attempt - 1])))
                continue
            excerpt = redact_secret(str(exc)[:500], [token])
            raise EarthdataCredentialError(
                f"Earthdata credential response is not JSON after {attempts} attempts: {excerpt}"
            ) from None
        break
    if not isinstance(payload, dict):
        raise EarthdataCredentialError("Earthdata credential response must be an object")
    aliases = {
        "access_key_id": ("accessKeyId", "accessKey", "AccessKeyId"),
        "secret_access_key": ("secretAccessKey", "secretKey", "SecretAccessKey"),
        "session_token": ("sessionToken", "token", "SessionToken"),
        "expiration": ("expiration", "Expiration"),
    }

    def first(names: tuple[str, ...]) -> object:
        for name in names:
            if payload.get(name) not in {None, ""}:
                return payload[name]
        return None

    access_key = str(first(aliases["access_key_id"]) or "").strip()
    secret_key = str(first(aliases["secret_access_key"]) or "").strip()
    session_token = str(first(aliases["session_token"]) or "").strip()
    if not access_key or not secret_key or not session_token:
        raise EarthdataCredentialError("Earthdata response is missing temporary S3 fields")
    expiration = _expiration(first(aliases["expiration"]))
    if expiration <= datetime.now(UTC):
        raise EarthdataCredentialError("Earthdata returned already-expired S3 credentials")
    return EarthdataS3Credentials(access_key, secret_key, session_token, expiration)
