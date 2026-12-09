"""Resolve R2 secrets from the process environment or an Infisical profile."""

import os
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from gymemu.secret_reference import InfisicalReference, read_secret

CREDENTIAL_PREFIX = "GYMEMU_MODELS_R2"
PUBLIC_CREDENTIAL_PREFIX = "GYMEMU_PUBLIC_R2"


def external_r2_origin():
    """Public account identity; the selecting host pins each signer's upstream."""
    value = os.environ.get("GYMEMU_R2_ORIGIN_URL", "")
    if not re.fullmatch(r"https://[0-9a-f]{32}\.r2\.cloudflarestorage\.com/?", value):
        raise ValueError("The explicit external S3 account origin is required")
    return value.rstrip("/")


def r2_credentials(*, public=False):
    prefix = PUBLIC_CREDENTIAL_PREFIX if public else CREDENTIAL_PREFIX
    config_variable = "GYMEMU_PUBLIC_R2_CONFIG" if public else "GYMEMU_R2_CONFIG"
    default_profile = "~/.config/gymemu/public-r2.toml" if public else "~/.config/gymemu/r2.toml"
    names = ("ENDPOINT_URL", "ACCESS_KEY_ID", "SECRET_ACCESS_KEY")
    mode = os.environ.get("GYMEMU_R2_TRANSPORT")
    if mode not in (None, "external-s3"):
        raise ValueError("The selected external S3 transport is invalid")
    if mode == "external-s3":
        external_r2_origin()
        values = {name: os.environ.get(f"{prefix}_{name}", "").strip() for name in names}
        role = "public" if public else "models"
        expected = {
            "ACCESS_KEY_ID": f"gymemu_{role}_access_placeholder",
            "SECRET_ACCESS_KEY": f"gymemu_{role}_secret_placeholder",
        }
        endpoint = urlsplit(values["ENDPOINT_URL"])
        try:
            safe_endpoint = (
                endpoint.scheme == "http"
                and endpoint.hostname == "127.0.0.1"
                and endpoint.port is not None
                and 1024 <= endpoint.port <= 65535
                and endpoint.path in ("", "/")
                and not endpoint.query
                and not endpoint.fragment
                and not endpoint.username
                and not endpoint.password
            )
        except ValueError:
            safe_endpoint = False
        if not safe_endpoint or any(values[name] != value for name, value in expected.items()):
            raise ValueError("The explicit external S3 endpoint and placeholders are required")
        return values
    # Treat an explicit environment as one complete credential set. Never combine
    # an overridden endpoint or key with credentials from another account's profile.
    if any(f"{prefix}_{name}" in os.environ for name in names):
        return {name: os.environ.get(f"{prefix}_{name}", "").strip() for name in names}
    path = Path(os.environ.get(config_variable, default_profile)).expanduser()
    if not path.exists():
        return dict.fromkeys(names, "")
    if path.stat().st_mode & 0o022:
        raise ValueError("The Gymemu R2 profile must not be writable by other users")
    profile = tomllib.loads(path.read_text())
    references = profile["infisical"]
    values = {"ENDPOINT_URL": profile["endpoint_url"]}
    for name in ("access_key_id", "secret_access_key"):
        reference = InfisicalReference.parse(references[name])
        values[name.upper()] = read_secret(reference)
    return values
