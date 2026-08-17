"""Read locally configured secrets without persisting or rendering them."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any


class MissingCredentialError(RuntimeError):
    """Raised when a required credential has not been configured locally."""


def _windows_user_environment(name: str) -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
    except (FileNotFoundError, OSError):
        return None
    rendered = str(value).strip()
    return rendered or None


def resolve_local_secret(name: str, *, environment: Mapping[str, str] | None = None) -> str:
    """Resolve a secret from the process environment or Windows user registry."""

    source = os.environ if environment is None else environment
    value = str(source.get(name) or "").strip()
    if not value and environment is None:
        value = str(_windows_user_environment(name) or "").strip()
    if not value:
        raise MissingCredentialError(
            f"{name} is not configured locally. Set it in your user environment; "
            "do not paste credentials into chat or commit them to the repository."
        )
    return value


def credential_presence(names: list[str]) -> dict[str, bool]:
    output: dict[str, bool] = {}
    for name in names:
        try:
            resolve_local_secret(name)
        except MissingCredentialError:
            output[name] = False
        else:
            output[name] = True
    return output


def redact_secret(text: Any, secrets: list[str]) -> str:
    rendered = str(text)
    for secret in secrets:
        if secret:
            rendered = rendered.replace(secret, "<REDACTED>")
    return rendered
