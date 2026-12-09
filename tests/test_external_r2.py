import json
import hashlib
import io
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gymemu.credentials import r2_credentials
from gymemu.storage import CheckpointStore, r2_client


@pytest.mark.parametrize("casing", ["sha256", "Sha256", "SHA256"])
@pytest.mark.parametrize("valid", [True, False])
def test_public_upload_verifies_checksum_after_proxy_header_canonicalization(casing, valid):
    body = b"synthetic-checkpoint"
    digest = hashlib.sha256(body).hexdigest()
    store = object.__new__(CheckpointStore)
    store.state = {"public_objects": {}}
    store.public_base_url = "https://public.example.test"
    store.public_bucket = "public"
    calls = []
    store.public_client = SimpleNamespace(
        upload_fileobj=lambda *args, **kwargs: calls.append(kwargs),
        head_object=lambda **kwargs: {
            "ContentLength": len(body),
            "Metadata": {casing: digest if valid else "0" * 64},
        },
    )
    if valid:
        store._upload_public(io.BytesIO(body), "model.pt", digest, len(body))
        assert store.state["public_objects"]["model.pt"]["sha256"] == digest
    else:
        with pytest.raises(RuntimeError, match="checksum"):
            store._upload_public(io.BytesIO(body), "model.pt", digest, len(body))
        assert store.state["public_objects"] == {}
    assert len(calls) == 1 and calls[0]["ExtraArgs"]["Metadata"] == {"sha256": digest}


def settings(public=False):
    prefix = "GYMEMU_PUBLIC_R2" if public else "GYMEMU_MODELS_R2"
    role = "public" if public else "models"
    return {
        "GYMEMU_R2_TRANSPORT": "external-s3",
        "GYMEMU_R2_ORIGIN_URL": "https://" + "0" * 32 + ".r2.cloudflarestorage.com",
        prefix + "_ENDPOINT_URL": "http://127.0.0.1:19404",
        prefix + "_ACCESS_KEY_ID": f"gymemu_{role}_access_placeholder",
        prefix + "_SECRET_ACCESS_KEY": f"gymemu_{role}_secret_placeholder",
    }


@pytest.mark.parametrize("public", [False, True])
def test_selected_gateway_uses_only_explicit_placeholders_and_no_source_lookup(public):
    values = settings(public)
    calls = []
    fake = SimpleNamespace(client=lambda *args, **kwargs: calls.append(kwargs) or object())
    with (
        patch.dict(os.environ, values, clear=True),
        patch("gymemu.credentials.read_secret", side_effect=AssertionError("Source read")),
        patch("gymemu.credentials.Path.read_text", side_effect=AssertionError("Profile read")),
        patch.dict(sys.modules, {"boto3": fake}),
    ):
        r2_client(public=public)
    assert len(calls) == 1 and calls[0]["endpoint_url"] == "http://127.0.0.1:19404"
    assert calls[0]["aws_secret_access_key"].endswith("_placeholder")
    assert calls[0]["config"].signature_version == "s3v4"


@pytest.mark.parametrize(
    "mutation",
    [
        "empty-mode",
        "unknown-mode",
        "missing-endpoint",
        "missing-access",
        "missing-secret",
        "remote",
        "userinfo",
        "path",
        "query",
        "bad-port",
        "raw-key",
    ],
)
def test_invalid_selected_gateway_stops_before_source_or_sdk(mutation):
    values = settings()
    prefix = "GYMEMU_MODELS_R2"
    if mutation == "empty-mode":
        values["GYMEMU_R2_TRANSPORT"] = ""
    elif mutation == "unknown-mode":
        values["GYMEMU_R2_TRANSPORT"] = "unknown"
    elif mutation == "missing-endpoint":
        del values[prefix + "_ENDPOINT_URL"]
    elif mutation == "missing-access":
        del values[prefix + "_ACCESS_KEY_ID"]
    elif mutation == "missing-secret":
        del values[prefix + "_SECRET_ACCESS_KEY"]
    elif mutation == "remote":
        values[prefix + "_ENDPOINT_URL"] = "http://other.test:19404"
    elif mutation == "userinfo":
        values[prefix + "_ENDPOINT_URL"] = "http://private-canary@127.0.0.1:19404"
    elif mutation == "path":
        values[prefix + "_ENDPOINT_URL"] += "/other"
    elif mutation == "query":
        values[prefix + "_ENDPOINT_URL"] += "?credential=private-canary"
    elif mutation == "bad-port":
        values[prefix + "_ENDPOINT_URL"] = "http://127.0.0.1:bad"
    else:
        values[prefix + "_SECRET_ACCESS_KEY"] = "private-canary"
    with (
        patch.dict(os.environ, values, clear=True),
        patch("gymemu.credentials.read_secret", side_effect=AssertionError("Source read")),
        patch("gymemu.credentials.Path.read_text", side_effect=AssertionError("Profile read")),
        patch.dict(
            sys.modules,
            {"boto3": SimpleNamespace(client=lambda *a, **k: pytest.fail("SDK constructed"))},
        ),
    ):
        with pytest.raises(ValueError) as error:
            r2_client()
        assert "private-canary" not in str(error.value)


def test_ordinary_complete_environment_still_uses_normal_https_r2_client():
    values = {
        "GYMEMU_MODELS_R2_ENDPOINT_URL": "https://account.r2.cloudflarestorage.com",
        "GYMEMU_MODELS_R2_ACCESS_KEY_ID": "ordinary-fixture-access",
        "GYMEMU_MODELS_R2_SECRET_ACCESS_KEY": "ordinary-fixture-secret",
    }
    calls = []
    with (
        patch.dict(os.environ, values, clear=True),
        patch.dict(
            sys.modules,
            {"boto3": SimpleNamespace(client=lambda *a, **k: calls.append(k) or object())},
        ),
    ):
        r2_client()
    assert calls[0]["endpoint_url"] == values["GYMEMU_MODELS_R2_ENDPOINT_URL"]
    assert calls[0]["aws_secret_access_key"] == "ordinary-fixture-secret"


def test_public_and_model_routes_cannot_substitute_for_each_other():
    with (
        patch.dict(os.environ, settings(True), clear=True),
        patch("gymemu.credentials.read_secret", side_effect=AssertionError("Source read")),
    ):
        with pytest.raises(ValueError):
            r2_credentials()


@pytest.mark.parametrize(
    "origin",
    [
        None,
        "",
        "http://" + "0" * 32 + ".r2.cloudflarestorage.com",
        "https://other.test",
        "https://" + "0" * 32 + ".r2.cloudflarestorage.com/other",
    ],
)
def test_external_mode_requires_public_origin_before_source_or_sdk(origin):
    values = settings()
    if origin is None:
        del values["GYMEMU_R2_ORIGIN_URL"]
    else:
        values["GYMEMU_R2_ORIGIN_URL"] = origin
    with (
        patch.dict(os.environ, values, clear=True),
        patch("gymemu.credentials.read_secret", side_effect=AssertionError("Source read")),
    ):
        with pytest.raises(ValueError):
            r2_credentials()


def test_separate_role_endpoints_retain_existing_account_receipt(tmp_path):
    origin = settings()["GYMEMU_R2_ORIGIN_URL"]
    models = SimpleNamespace(
        meta=SimpleNamespace(endpoint_url="http://127.0.0.1:19404"),
        head_bucket=lambda **kwargs: None,
    )
    public = SimpleNamespace(
        meta=SimpleNamespace(endpoint_url="http://127.0.0.1:19405"),
        head_bucket=lambda **kwargs: None,
    )
    config = {
        "r2": {
            "enabled": True,
            "bucket": "models",
            "public_bucket": "public",
            "prefix": "runs",
            "public_base_url": "https://public.example.test",
        },
        "wandb": {"mode": "online"},
        "game": {"env_id": "fixture"},
    }
    with (
        patch.dict(os.environ, settings(), clear=True),
        patch(
            "gymemu.storage.r2_client",
            side_effect=lambda *, public=False: public_client if public else models,
        ),
    ):
        public_client = public
        store = CheckpointStore(config, tmp_path)
        assert store.state["endpoint_url"] == origin
        receipt = dict(store.state)
        (tmp_path / "r2.json").write_text(json.dumps(receipt))
        assert CheckpointStore(config, tmp_path).state == receipt
        receipt["endpoint_url"] = "https://" + "1" * 32 + ".r2.cloudflarestorage.com"
        (tmp_path / "r2.json").write_text(json.dumps(receipt))
        with pytest.raises(ValueError, match="retry destination"):
            CheckpointStore(config, tmp_path)


def test_ordinary_mode_still_rejects_different_role_accounts(tmp_path):
    models = SimpleNamespace(
        meta=SimpleNamespace(endpoint_url="https://models.r2.cloudflarestorage.com")
    )
    public = SimpleNamespace(
        meta=SimpleNamespace(endpoint_url="https://public.r2.cloudflarestorage.com")
    )
    config = {
        "r2": {
            "enabled": True,
            "bucket": "models",
            "public_bucket": "public",
            "prefix": "runs",
            "public_base_url": "https://public.example.test",
        },
        "wandb": {"mode": "online"},
        "game": {"env_id": "fixture"},
    }
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("gymemu.storage.r2_client", side_effect=[models, public]),
    ):
        with pytest.raises(ValueError, match="same account"):
            CheckpointStore(config, tmp_path)
