"""Read a single explicitly scoped Infisical secret; suppress provider output."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class InfisicalReference:
    project_id: str
    secret_name: str
    environment: str = "prod"
    path: str = "/"

    @classmethod
    def parse(cls, value: object) -> InfisicalReference:
        if not isinstance(value, Mapping) or set(value) - {
            "project_id",
            "secret_name",
            "environment",
            "path",
        }:
            raise ValueError("Invalid Infisical reference")
        try:
            result = cls(**value)
            UUID(result.project_id)
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", result.secret_name):
                raise ValueError
            if not re.fullmatch(r"[a-z][a-z0-9-]*", result.environment):
                raise ValueError
            if not re.fullmatch(r"/(?:[a-zA-Z0-9_-]+/)*[a-zA-Z0-9_-]*", result.path):
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise ValueError("Invalid Infisical reference") from None
        return result


def read_secret(reference: InfisicalReference) -> str | None:
    try:
        result = subprocess.run(
            [
                "infisical",
                "secrets",
                "get",
                reference.secret_name,
                "--plain",
                "--projectId",
                reference.project_id,
                "--env",
                reference.environment,
                "--path",
                reference.path,
                "--domain",
                "https://app.infisical.com",
                "--expand=false",
                "--include-imports=false",
                "--silent",
                "--telemetry=false",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise ValueError("Infisical unavailable or timed out; provider output suppressed") from None
    if result.returncode:
        raise ValueError("Infisical access failed; check login and binding")
    value = result.stdout.rstrip("\n")
    if not value or "\0" in value:
        raise ValueError("Infisical returned an empty or invalid credential")
    return value
