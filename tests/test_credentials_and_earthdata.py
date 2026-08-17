from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from src.ingest.credentials import MissingCredentialError, redact_secret, resolve_local_secret
from src.ingest.earthdata import EarthdataCredentialError, fetch_earthdata_s3_credentials


class FakeResponse:
    def __init__(self, payload: object, *, status_code: int = 200, text: str = "") -> None:
        self.payload = payload
        self.status_code = status_code
        self.text = text

    def json(self) -> object:
        return self.payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.headers: dict[str, str] | None = None
        self.trust_env = True

    def get(self, url: str, *, headers: dict[str, str], timeout: float) -> FakeResponse:
        self.headers = headers
        return self.response


class FlakySession(FakeSession):
    def __init__(self, response: FakeResponse) -> None:
        super().__init__(response)
        self.calls = 0

    def get(self, url: str, *, headers: dict[str, str], timeout: float) -> FakeResponse:
        self.calls += 1
        if self.calls == 1:
            raise ConnectionError("temporary TLS EOF")
        return super().get(url, headers=headers, timeout=timeout)


def test_local_secret_uses_explicit_environment_without_registry() -> None:
    assert resolve_local_secret("TEST_SECRET", environment={"TEST_SECRET": " value "}) == "value"
    with pytest.raises(MissingCredentialError):
        resolve_local_secret("TEST_SECRET", environment={})


def test_local_secret_can_use_windows_user_environment_fallback() -> None:
    with (
        patch("src.ingest.credentials._windows_user_environment", return_value="registry-value"),
        patch.dict("os.environ", {}, clear=True),
    ):
        assert resolve_local_secret("TEST_SECRET") == "registry-value"


def test_earthdata_temporary_credentials_are_parsed_without_public_values() -> None:
    expiration = datetime.now(UTC) + timedelta(hours=1)
    session = FakeSession(
        FakeResponse(
            {
                "accessKeyId": "ACCESS",
                "secretAccessKey": "SECRET",
                "sessionToken": "SESSION",
                "expiration": expiration.isoformat(),
            }
        )
    )
    credentials = fetch_earthdata_s3_credentials(bearer_token="BEARER", session=session)
    assert session.headers == {"Authorization": "Bearer BEARER"}
    assert credentials.s3fs_options()["key"] == "ACCESS"
    assert "ACCESS" not in str(credentials.public_summary())
    assert credentials.public_summary()["credential_values_persisted"] is False


def test_earthdata_error_redacts_bearer_token() -> None:
    session = FakeSession(FakeResponse({}, status_code=401, text="bad BEARER"))
    with pytest.raises(EarthdataCredentialError) as context:
        fetch_earthdata_s3_credentials(
            bearer_token="BEARER", session=session, retry_delays=()
        )
    assert "BEARER" not in str(context.value)
    assert "<REDACTED>" in str(context.value)
    assert redact_secret("abc secret", ["secret"]) == "abc <REDACTED>"


def test_earthdata_transient_transport_is_retried() -> None:
    expiration = datetime.now(UTC) + timedelta(hours=1)
    session = FlakySession(
        FakeResponse(
            {
                "accessKeyId": "ACCESS",
                "secretAccessKey": "SECRET",
                "sessionToken": "SESSION",
                "expiration": expiration.isoformat(),
            }
        )
    )
    credentials = fetch_earthdata_s3_credentials(
        bearer_token="BEARER", session=session, retry_delays=(0.0,)
    )
    assert session.calls == 2
    assert credentials.public_summary()["credential_values_persisted"] is False


def test_earthdata_default_session_ignores_system_proxy() -> None:
    expiration = datetime.now(UTC) + timedelta(hours=1)
    session = FakeSession(
        FakeResponse(
            {
                "accessKeyId": "ACCESS",
                "secretAccessKey": "SECRET",
                "sessionToken": "SESSION",
                "expiration": expiration.isoformat(),
            }
        )
    )
    with patch("requests.Session", return_value=session):
        fetch_earthdata_s3_credentials(bearer_token="BEARER")
    assert session.trust_env is False
