"""Local profile credentials must stay separate from explicit environment overrides."""

from types import SimpleNamespace

import pytest

from gymemu.credentials import r2_credentials


@pytest.fixture
def profile(tmp_path, monkeypatch):
    for name in ("ENDPOINT_URL", "ACCESS_KEY_ID", "SECRET_ACCESS_KEY"):
        monkeypatch.delenv(f"GYMEMU_MODELS_R2_{name}", raising=False)
    path = tmp_path / "r2.toml"
    path.write_text(
        'endpoint_url = "https://account.r2.cloudflarestorage.com"\n'
        '[infisical.access_key_id]\nproject_id = "11111111-1111-4111-8111-111111111111"\n'
        'secret_name = "ACCESS_KEY_ID"\n'
        '[infisical.secret_access_key]\nproject_id = "11111111-1111-4111-8111-111111111111"\n'
        'secret_name = "SECRET_ACCESS_KEY"\n'
    )
    path.chmod(0o600)
    monkeypatch.setenv("GYMEMU_R2_CONFIG", str(path))
    return path


def test_profile_loads_named_infisical_credentials(profile, monkeypatch):
    calls = []

    def lookup(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout=f"value-{args[3]}\n")

    monkeypatch.setattr("gymemu.secret_reference.subprocess.run", lookup)
    values = r2_credentials()
    assert values["ENDPOINT_URL"] == "https://account.r2.cloudflarestorage.com"
    assert values["ACCESS_KEY_ID"] == "value-ACCESS_KEY_ID"
    assert values["SECRET_ACCESS_KEY"] == "value-SECRET_ACCESS_KEY"
    assert len(calls) == 2


def test_partial_environment_does_not_mix_with_profile(profile, monkeypatch):
    monkeypatch.setenv("GYMEMU_MODELS_R2_ACCESS_KEY_ID", "other-account-key")
    values = r2_credentials()
    assert values == {
        "ACCESS_KEY_ID": "other-account-key",
        "SECRET_ACCESS_KEY": "",
        "ENDPOINT_URL": "",
    }


def test_missing_infisical_entry_has_no_secret_in_error(profile, monkeypatch):
    monkeypatch.setattr(
        "gymemu.secret_reference.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="must-not-be-disclosed"),
    )
    with pytest.raises(ValueError, match="Infisical access failed") as error:
        r2_credentials()
    assert "must-not-be-disclosed" not in str(error.value)
