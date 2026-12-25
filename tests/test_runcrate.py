"""Unit tests for the Runcrate cloud environment provider."""

from __future__ import annotations

import io
import json
import shlex
import stat
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from harbor.cli.main import app
from harbor.environments.base import ExecResult
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from jsonschema import Draft202012Validator
from typer.testing import CliRunner

from harbor_runcrate import RuncrateEnvironment, RuncrateOptions, __version__
from harbor_runcrate import environment as runcrate_module
from harbor_runcrate.environment import (
    _normalize_gpu_type,
    _openssh_sha256_fingerprint,
    _RuncrateAPIError,
    _RuncrateClient,
    _select_cheapest_offer,
    _validate_ssh_host,
)

pytestmark = pytest.mark.unit


def _trial_paths(root: Path, *, suffix: str = "") -> TrialPaths:
    trial_dir = root / f"trial{suffix}"
    paths = TrialPaths(trial_dir=trial_dir)
    paths.mkdir()
    return paths


def _make_environment_dir(
    root: Path,
    *,
    suffix: str = "",
    dockerfile: str | None = "FROM ubuntu:24.04\n",
    compose: str | None = None,
) -> Path:
    env_dir = root / f"environment{suffix}"
    env_dir.mkdir()
    if dockerfile is not None:
        (env_dir / "Dockerfile").write_text(dockerfile)
    if compose is not None:
        (env_dir / "docker-compose.yaml").write_text(compose)
    return env_dir


def _make_runcrate_env(
    tmp_path: Path,
    *,
    suffix: str = "",
    dockerfile: str | None = "FROM ubuntu:24.04\n",
    compose: str | None = None,
    task_env_config: EnvironmentConfig | None = None,
    **kwargs: Any,
) -> RuncrateEnvironment:
    env_config = task_env_config or EnvironmentConfig(
        cpus=2,
        memory_mb=4096,
        storage_mb=10240,
    )
    return RuncrateEnvironment(
        environment_dir=_make_environment_dir(
            tmp_path,
            suffix=suffix,
            dockerfile=dockerfile,
            compose=compose,
        ),
        environment_name=f"test-task{suffix}",
        session_id=f"test-task{suffix}__abc123",
        trial_paths=_trial_paths(tmp_path, suffix=suffix),
        task_env_config=env_config,
        status_poll_interval_sec=0.1,
        **kwargs,
    )


def _tar_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in entries.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return buffer.getvalue()


def _compose_files_from_command(command: str) -> list[str]:
    parts = shlex.split(command)
    return [parts[index + 1] for index, part in enumerate(parts) if part == "-f"]


def _make_client(
    handler: Any, *, base_url: str = "https://www.runcrate.ai"
) -> _RuncrateClient:
    return _RuncrateClient(
        api_key="rc_test_secret",
        base_url=base_url,
        timeout_sec=10.0,
        transport=httpx.MockTransport(handler),
    )


def _offer(
    offer_id: str,
    *,
    gpu_type: str = "H100",
    gpu_count: int = 1,
    cpu_cores: int = 16,
    memory_gb: int = 64,
    storage_gb: int = 200,
    region: str = "us-east",
    deployment_type: str = "vm",
    host_tier: str = "datacenter",
    term_only: bool = False,
    port_mapped: bool = False,
    hourly_rate: float = 2.5,
) -> dict[str, object]:
    return {
        "id": offer_id,
        "gpu_type": gpu_type,
        "gpu_count": gpu_count,
        "cpu_cores": cpu_cores,
        "memory_gb": memory_gb,
        "storage_gb": storage_gb,
        "region": region,
        "deployment_type": deployment_type,
        "host_tier": host_tier,
        "term_only": term_only,
        "port_mapped": port_mapped,
        "hourly_rate": hourly_rate,
    }


def test_runcrate_plugin_resolution_capabilities_and_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import_path = "harbor_runcrate:RuncrateEnvironment"
    assert __version__ == "0.1.0"
    assert (
        EnvironmentFactory.get_environment_class(import_path=import_path)
        is RuncrateEnvironment
    )
    assert RuncrateEnvironment.options_model is RuncrateOptions

    monkeypatch.setenv("RUNCRATE_API_KEY", "rc_preflight_key")
    monkeypatch.setattr("shutil.which", lambda _cmd: "/usr/bin/ssh")
    EnvironmentFactory.run_preflight(
        type=None,
        import_path=import_path,
        kwargs={"gpu_type": "H100"},
    )

    caps = EnvironmentFactory.resource_capabilities(type=None, import_path=import_path)
    assert caps is not None
    assert caps.cpu_limit is True
    assert caps.memory_limit is True
    assert caps.cpu_request is False
    assert caps.memory_request is False

    env = EnvironmentFactory.create_environment_from_config(
        TrialEnvironmentConfig(
            import_path=import_path,
            override_gpus=1,
            kwargs={"gpu_type": "H100"},
        ),
        environment_dir=_make_environment_dir(tmp_path),
        environment_name="test-task",
        session_id="test-task__abc123",
        trial_paths=_trial_paths(tmp_path),
        task_env_config=EnvironmentConfig(cpus=2, memory_mb=4096, storage_mb=10240),
    )
    assert isinstance(env, RuncrateEnvironment)
    assert env.type() == "runcrate"
    assert env._uses_compose is True
    assert env.capabilities.gpus is True
    assert env.capabilities.disable_internet is True
    assert env.capabilities.docker_compose is True
    assert env.capabilities.network_allowlist is False

    monkeypatch.setenv("RUNCRATE_API_BASE_URL", "https://staging.runcrate.ai")
    monkeypatch.setenv("RUNCRATE_API_KEY", "rc_never_in_schema")
    schema_with_env = RuncrateEnvironment.options_schema()
    monkeypatch.delenv("RUNCRATE_API_BASE_URL")
    monkeypatch.delenv("RUNCRATE_API_KEY")
    schema_without_env = RuncrateEnvironment.options_schema()

    assert schema_with_env == schema_without_env
    assert "rc_never_in_schema" not in json.dumps(schema_with_env)
    assert schema_with_env["properties"]["api_base_url"]["default"] is None
    Draft202012Validator.check_schema(schema_without_env)

    cli_result = CliRunner().invoke(
        app, ["environment", "schema", import_path, "--json"]
    )
    assert cli_result.exit_code == 0, cli_result.exception
    assert json.loads(cli_result.stdout) == schema_without_env


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"launch_mode": "attach"}, "requires instance_id"),
        ({"launch_mode": "ephemeral", "instance_id": "inst-1"}, "launch_mode='attach'"),
        ({"api_base_url": "ftp://runcrate.ai"}, "http:// or https://"),
        ({"api_base_url": "   "}, "non-empty URL"),
        ({"include_community": 1}, "boolean"),
        ({"include_spot": "true"}, "boolean"),
        ({"eea_only": 0}, "boolean"),
        ({"bootstrap_docker": "yes"}, "boolean"),
        ({"max_runtime_minutes": True}, "integer"),
        ({"max_hourly_rate": True}, "number"),
        ({"max_hourly_rate": float("nan")}, "finite"),
        ({"max_hourly_rate": 0}, "greater than 0"),
        ({"unknown_option": True}, "Unknown option"),
    ],
)
def test_options_validation(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        RuncrateEnvironment.parse_options(kwargs)


def test_missing_ssh_key_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ssh_key_path"):
        _make_runcrate_env(tmp_path, ssh_key_path=tmp_path / "missing_key")


def test_region_global_or_blank_normalized_to_none(tmp_path: Path) -> None:
    env_global = _make_runcrate_env(tmp_path, suffix="-g", region="global")
    env_blank = _make_runcrate_env(tmp_path, suffix="-b", region="   ")
    env_us = _make_runcrate_env(tmp_path, suffix="-u", region=" us-east ")

    assert env_global.region is None
    assert env_blank.region is None
    assert env_us.region == "us-east"


def test_preflight_checks_options_api_key_and_ssh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RUNCRATE_API_KEY", raising=False)
    monkeypatch.setattr(runcrate_module.shutil, "which", lambda _cmd: None)

    with pytest.raises(ValueError, match="Unknown option"):
        RuncrateEnvironment.preflight({"not_real": True})

    with pytest.raises(SystemExit, match="RUNCRATE_API_KEY"):
        RuncrateEnvironment.preflight()

    monkeypatch.setenv("RUNCRATE_API_KEY", "   ")
    with pytest.raises(SystemExit, match="RUNCRATE_API_KEY"):
        RuncrateEnvironment.preflight()

    monkeypatch.setenv("RUNCRATE_API_KEY", "rc_valid_key")
    with pytest.raises(SystemExit, match="OpenSSH"):
        RuncrateEnvironment.preflight()

    monkeypatch.setattr(runcrate_module.shutil, "which", lambda _cmd: "/usr/bin/ssh")
    RuncrateEnvironment.preflight()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("B300", "B300"),
        ("b200", "B200"),
        ("H200", "H200"),
        ("H200-NVL", "H200_nvl"),
        ("h200_nvl", "H200_nvl"),
        ("H100-80GB", "H100"),
        ("H100-SXM", "H100"),
        ("H100-PCIE", "H100"),
        ("NVIDIA H100 80GB", "H100"),
        ("GH200", "GH200"),
        ("A100-80GB", "A100_80G"),
        ("A100", "A100_80G"),
        ("A100-40GB", "A100"),
        ("L40S", "L40S"),
        ("L40", "L40"),
        ("RTX-PRO-6000", "RTXPro6000"),
        ("RTX-6000-Ada", "RTX6000Ada"),
        ("RTX-5090", "RTX5090"),
        ("RTX-4090", "RTX4090"),
        ("A40", "A40"),
        ("RTX-A6000", "A6000"),
        ("A10", "A10"),
        ("RTX-A4000", "A4000"),
        ("V100", "V100"),
        ("V100-32GB", "V100_32G"),
        ("mi355x", "MI355X"),
        ("MI350X", "MI350X"),
        ("AMD Instinct MI300X", "MI300X"),
        ("MI250X", "MI250X"),
        ("MI210", "MI210"),
        ("cpu", "CPU"),
        ("NotARealGPU", None),
    ],
)
def test_gpu_type_normalization(raw: str, expected: str | None) -> None:
    assert _normalize_gpu_type(raw) == expected


@pytest.mark.parametrize("gpu_count", [3, 5, 6, 7, 16])
def test_unsupported_gpu_count_rejected(tmp_path: Path, gpu_count: int) -> None:
    with pytest.raises(ValueError, match="does not support"):
        _make_runcrate_env(
            tmp_path,
            suffix=f"-gpu{gpu_count}",
            task_env_config=EnvironmentConfig(gpus=gpu_count, gpu_types=["H100"]),
        )


def test_unsupported_gpu_types_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported Runcrate GPU type"):
        _make_runcrate_env(
            tmp_path,
            suffix="-bad-opt",
            task_env_config=EnvironmentConfig(gpus=1),
            gpu_type="ImaginaryGPU",
        )

    with pytest.raises(ValueError, match="supports none of the task's gpu_types"):
        _make_runcrate_env(
            tmp_path,
            suffix="-bad-task",
            task_env_config=EnvironmentConfig(gpus=1, gpu_types=["ImaginaryGPU"]),
        )

    with pytest.raises(ValueError, match="requires a non-zero GPU count"):
        _make_runcrate_env(
            tmp_path,
            suffix="-gpu-on-cpu",
            task_env_config=EnvironmentConfig(gpus=0),
            gpu_type="H100",
        )


def test_select_cheapest_offer_filters_vm_only_ondemand_direct_ssh_and_resources() -> (
    None
):
    offers = [
        _offer("container-cheap", deployment_type="container", hourly_rate=1.0),
        _offer("baremetal-cheap", deployment_type="baremetal", hourly_rate=1.1),
        _offer("term-only-cheap", term_only=True, hourly_rate=1.2),
        _offer("port-mapped-cheap", port_mapped=True, hourly_rate=1.3),
        _offer("low-cpu", cpu_cores=2, hourly_rate=1.4),
        _offer("low-ram", memory_gb=8, hourly_rate=1.5),
        _offer("low-disk", storage_gb=20, hourly_rate=1.6),
        _offer("wrong-gpu-count", gpu_count=2, hourly_rate=1.7),
        _offer(
            "eligible-expensive",
            cpu_cores=16,
            memory_gb=64,
            storage_gb=100,
            hourly_rate=3.2,
        ),
        _offer(
            "eligible-cheapest",
            cpu_cores=8,
            memory_gb=32,
            storage_gb=50,
            hourly_rate=2.1,
        ),
    ]

    selected = _select_cheapest_offer(
        offers,
        requested_gpus=1,
        expected_gpu_type="H100",
        min_cpus=4,
        min_memory_gb=16,
        min_storage_gb=40,
    )

    assert selected is not None
    assert selected.id == "eligible-cheapest"
    assert selected.hourly_rate == 2.1


async def test_select_offer_falls_back_across_task_gpu_types_and_omits_global_region(
    tmp_path: Path,
) -> None:
    seen_queries: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer rc_test_secret"
        assert request.url.path == "/api/v1/instances/types"
        params = dict(request.url.params)
        seen_queries.append(params)
        if params.get("gpu_type") == "H100":
            return httpx.Response(
                200,
                json={
                    "data": [
                        _offer("h100-port-mapped", gpu_type="H100", port_mapped=True)
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    _offer("a100-expensive", gpu_type="A100_80G", hourly_rate=1.9),
                    _offer("a100-cheap", gpu_type="A100_80G", hourly_rate=1.4),
                ]
            },
        )

    env = _make_runcrate_env(
        tmp_path,
        task_env_config=EnvironmentConfig(
            cpus=4,
            memory_mb=8192,
            storage_mb=20480,
            gpus=1,
            gpu_types=["H100-SXM", "A100-80GB"],
        ),
        region="global",
        include_community=True,
        include_spot=True,
    )
    env._client = _make_client(handler)

    offer = await env._select_offer()

    assert offer.id == "a100-cheap"
    assert offer.gpu_type == "A100_80G"
    assert seen_queries == [
        {
            "gpu_type": "H100",
            "gpu_count": "1",
            "include_community": "true",
            "include_spot": "true",
        },
        {
            "gpu_type": "A100_80G",
            "gpu_count": "1",
            "include_community": "true",
            "include_spot": "true",
        },
    ]
    await env._client.aclose()


async def test_select_offer_cpu_omits_gpu_count_and_accepts_bare_list(
    tmp_path: Path,
) -> None:
    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        return httpx.Response(
            200,
            json=[
                _offer(
                    "cpu-vm-1",
                    gpu_type="CPU",
                    gpu_count=0,
                    cpu_cores=4,
                    memory_gb=8,
                    storage_gb=40,
                    hourly_rate=0.12,
                ),
                _offer(
                    "cpu-vm-2",
                    gpu_type="CPU",
                    gpu_count=0,
                    cpu_cores=8,
                    memory_gb=16,
                    storage_gb=80,
                    hourly_rate=0.20,
                ),
            ],
        )

    env = _make_runcrate_env(
        tmp_path,
        task_env_config=EnvironmentConfig(cpus=4, memory_mb=4096, storage_mb=10240),
    )
    env._client = _make_client(handler)

    offer = await env._select_offer()
    assert offer.id == "cpu-vm-1"
    assert seen_params == [{"gpu_type": "CPU"}]
    await env._client.aclose()


async def test_select_offer_explicit_instance_type_id_rejects_port_mapped(
    tmp_path: Path,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [_offer("mapped-slug", port_mapped=True)]},
        )

    env = _make_runcrate_env(
        tmp_path,
        task_env_config=EnvironmentConfig(gpus=1),
        instance_type_id="mapped-slug",
    )
    env._client = _make_client(handler)

    with pytest.raises(ValueError, match="direct-SSH on-demand VM"):
        await env._select_offer()
    await env._client.aclose()


async def test_client_rejects_redirects_and_url_quotes_path_ids() -> None:
    seen_raw_paths: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_raw_paths.append(request.url.raw_path)
        if request.url.raw_path.startswith(b"/api/v1/instances/types"):
            return httpx.Response(302, headers={"Location": "https://other.example/x"})
        return httpx.Response(204)

    client = _make_client(handler)
    with pytest.raises(_RuncrateAPIError) as exc_info:
        await client.list_instance_types()
    assert exc_info.value.status_code == 302
    assert exc_info.value.outcome_unknown is False

    await client.delete_ssh_key("key/with spaces?x=1")
    await client.delete_instance("inst/123#frag")
    assert seen_raw_paths[1] == b"/api/v1/ssh-keys/key%2Fwith%20spaces%3Fx%3D1"
    assert seen_raw_paths[2] == b"/api/v1/instances/inst%2F123%23frag"
    await client.aclose()


async def test_ephemeral_ssh_key_generation_upload_and_cleanup_ownership(
    tmp_path: Path,
) -> None:
    deleted_keys: list[str] = []
    uploaded_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/v1/ssh-keys":
            body = json.loads(request.content)
            uploaded_payloads.append(body)
            return httpx.Response(
                201,
                json={
                    "data": {
                        "id": "ssh-ephemeral-1",
                        "fingerprint": _openssh_sha256_fingerprint(body["public_key"]),
                    }
                },
            )
        if (
            request.method == "DELETE"
            and request.url.path == "/api/v1/ssh-keys/ssh-ephemeral-1"
        ):
            deleted_keys.append("ssh-ephemeral-1")
            return httpx.Response(204)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    env = _make_runcrate_env(tmp_path)
    env._client = _make_client(handler)

    key_id = await env._ensure_ssh_key_id("abc12345")

    assert key_id == "ssh-ephemeral-1"
    assert env._created_ephemeral_ssh_key_id == "ssh-ephemeral-1"
    assert env.ssh_key_path is not None
    ephemeral_path = env.ssh_key_path
    assert ephemeral_path.is_file()
    mode = stat.S_IMODE(ephemeral_path.stat().st_mode)
    assert mode == 0o600
    assert uploaded_payloads[0]["public_key"].startswith("ssh-ed25519 ")

    await env.stop(delete=True)
    assert deleted_keys == ["ssh-ephemeral-1"]
    assert env.ssh_key_path is None
    assert not ephemeral_path.exists()
    assert not Path(f"{ephemeral_path}.pub").exists()


async def test_ssh_key_409_reuses_by_sha256_fingerprint_and_is_not_deleted(
    tmp_path: Path,
) -> None:
    private_key = ed25519.Ed25519PrivateKey.generate()
    priv_path = tmp_path / "user_ed25519"
    priv_path.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.OpenSSH,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    pub_key = (
        private_key.public_key()
        .public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
        .decode("ascii")
    )
    expected_fp = _openssh_sha256_fingerprint(pub_key)
    delete_called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal delete_called
        if request.method == "POST" and request.url.path == "/api/v1/ssh-keys":
            return httpx.Response(
                409,
                json={"error": {"code": "conflict", "message": "already exists"}},
            )
        if request.method == "GET" and request.url.path == "/api/v1/ssh-keys":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "other-key", "fingerprint": "SHA256:different"},
                        {"id": "reused-key-42", "fingerprint": expected_fp},
                    ]
                },
            )
        if request.method == "DELETE":
            delete_called = True
            return httpx.Response(204)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    env = _make_runcrate_env(tmp_path, ssh_key_path=priv_path)
    env._client = _make_client(handler)

    key_id = await env._ensure_ssh_key_id("abc12345")
    assert key_id == "reused-key-42"
    assert env._created_ephemeral_ssh_key_id is None

    await env.stop(delete=True)
    assert delete_called is False
    assert priv_path.exists()


@pytest.mark.parametrize("mode", ["timeout", "html_502", "html_504"])
async def test_create_instance_recovers_on_timeout_and_unstructured_gateway_errors(
    mode: str,
) -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "POST" and request.url.path == "/api/v1/instances":
            if mode == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            status = 502 if mode == "html_502" else 504
            return httpx.Response(status, text="<html>Gateway Error</html>")
        if request.method == "GET" and request.url.path == "/api/v1/instances":
            assert request.url.params.get("search") == "harbor-unique-123"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "inst-recovered",
                            "name": "harbor-unique-123",
                            "status": "starting",
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = _make_client(handler)
    instance = await client.create_instance(
        {
            "name": "harbor-unique-123",
            "instance_type_id": "h100-slug",
            "ssh_key_id": "ssh-1",
            "expected_hourly_rate": 2.5,
            "template": "ubuntu-devbox",
        }
    )
    assert instance["id"] == "inst-recovered"
    assert len(calls) == 2
    await client.aclose()


async def test_create_instance_structured_502_is_deterministic_no_recovery() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        return httpx.Response(
            502,
            json={
                "error": {
                    "code": "launch_refused",
                    "message": "Launch refused for request",
                }
            },
        )

    client = _make_client(handler)
    with pytest.raises(_RuncrateAPIError) as exc_info:
        await client.create_instance(
            {
                "name": "harbor-unique-456",
                "instance_type_id": "h100-slug",
                "ssh_key_id": "ssh-1",
                "expected_hourly_rate": 2.5,
                "template": "ubuntu-devbox",
            }
        )

    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "launch_refused"
    assert exc_info.value.outcome_unknown is False
    assert calls == [("POST", "/api/v1/instances")]
    await client.aclose()


async def test_wait_for_instance_ready_polls_status_and_resolves_ssh_endpoint(
    tmp_path: Path,
) -> None:
    statuses = iter(["starting", "deploying", "running"])
    status_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal status_calls
        if request.url.path == "/api/v1/instances/inst-99/status":
            status_calls += 1
            return httpx.Response(
                200,
                json={"data": {"id": "inst-99", "status": next(statuses), "ip": None}},
            )
        if request.url.path == "/api/v1/instances/inst-99":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "id": "inst-99",
                        "status": "running",
                        "ip": "198.51.100.10",
                        "ssh_host": "203.0.113.42",
                        "ssh_port": 2222,
                        "gpu_type": "H100",
                        "gpu_count": 1,
                    }
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    env = _make_runcrate_env(
        tmp_path,
        launch_mode="attach",
        instance_id="inst-99",
    )
    env._client = _make_client(handler)

    await env._wait_for_instance_ready()

    assert status_calls == 3
    assert env._host == "203.0.113.42"
    assert env._ssh_port == 2222
    assert env._resolved_gpu_type == "H100"
    await env._client.aclose()


@pytest.mark.parametrize("terminal_status", ["error", "terminated"])
async def test_wait_for_instance_ready_fails_fast_on_terminal_status(
    tmp_path: Path,
    terminal_status: str,
) -> None:
    status_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal status_calls
        status_calls += 1
        return httpx.Response(
            200,
            json={"data": {"id": "inst-bad", "status": terminal_status, "ip": None}},
        )

    env = _make_runcrate_env(
        tmp_path,
        suffix=f"-{terminal_status}",
        launch_mode="attach",
        instance_id="inst-bad",
    )
    env._client = _make_client(handler)

    with pytest.raises(RuntimeError, match=terminal_status):
        await env._wait_for_instance_ready()

    assert status_calls == 1
    await env._client.aclose()


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (204, None),
        (404, None),
        (
            202,
            {
                "data": {
                    "id": "inst-del",
                    "ended": False,
                    "code": "PAID_WINDOW",
                    "ends_at": "2026-12-25T10:00:00Z",
                }
            },
        ),
    ],
)
async def test_stop_delete_instance_accepts_204_404_and_202(
    tmp_path: Path,
    status_code: int,
    body: dict[str, Any] | None,
) -> None:
    delete_requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        delete_requests.append(request.url.path)
        if body is None:
            return httpx.Response(status_code)
        return httpx.Response(status_code, json=body)

    env = _make_runcrate_env(tmp_path, suffix=f"-del{status_code}")
    env.instance_id = "inst-del"
    env._host = "203.0.113.10"
    env._ssh_ready = True
    env._compose_started = True
    env._client = _make_client(handler)
    env._compose_exec = AsyncMock(return_value=ExecResult(return_code=0))
    env._ssh_exec = AsyncMock(return_value=ExecResult(return_code=0))

    await env.stop(delete=True)
    # Second stop() is a clean idempotent no-op.
    await env.stop(delete=True)

    assert delete_requests == ["/api/v1/instances/inst-del"]
    env._compose_exec.assert_awaited_once_with(
        ["down", "--remove-orphans"], timeout_sec=60
    )
    env._ssh_exec.assert_not_awaited()


async def test_nvidia_vs_amd_rocm_gpu_compose_generation_and_user_override(
    tmp_path: Path,
) -> None:
    # 1. NVIDIA GPU without user compose: writes nvidia reservation, no ROCm file.
    env_nvidia = _make_runcrate_env(
        tmp_path,
        suffix="-nvidia",
        task_env_config=EnvironmentConfig(
            cpus=4, memory_mb=8192, gpus=2, gpu_types=["H100"]
        ),
    )
    env_nvidia._resolved_gpu_type = "H100"
    uploaded_nvidia: dict[str, dict[str, Any]] = {}

    async def capture_nvidia(src: Path | str, target: str) -> None:
        uploaded_nvidia[Path(target).name] = json.loads(Path(src).read_text())

    env_nvidia._upload_file_to_host = AsyncMock(side_effect=capture_nvidia)
    await env_nvidia._stage_resources_and_gpu_compose_files()

    assert env_nvidia._use_rocm_compose is False
    assert "docker-compose-rocm.json" not in uploaded_nvidia
    devices = uploaded_nvidia["docker-compose-resources.json"]["services"]["main"][
        "deploy"
    ]["resources"]["reservations"]["devices"]
    assert devices == [{"driver": "nvidia", "count": 2, "capabilities": ["gpu"]}]

    # 2. NVIDIA GPU with user compose already declaring GPUs: skips nvidia reservation.
    env_nvidia_user = _make_runcrate_env(
        tmp_path,
        suffix="-nvidia-user",
        compose="services:\n  main:\n    gpus: all\n",
        task_env_config=EnvironmentConfig(gpus=1, gpu_types=["H100"]),
    )
    env_nvidia_user._resolved_gpu_type = "H100"
    env_nvidia_user._compose_exec = AsyncMock(return_value=ExecResult(return_code=0))
    env_nvidia_user._ssh_exec = AsyncMock(
        return_value=ExecResult(
            stdout=json.dumps(
                {
                    "services": {
                        "main": {
                            "deploy": {
                                "resources": {
                                    "reservations": {
                                        "devices": [{"capabilities": ["gpu"]}]
                                    }
                                }
                            }
                        }
                    }
                }
            ),
            return_code=0,
        )
    )
    uploaded_user: dict[str, dict[str, Any]] = {}

    async def capture_user(src: Path | str, target: str) -> None:
        uploaded_user[Path(target).name] = json.loads(Path(src).read_text())

    env_nvidia_user._upload_file_to_host = AsyncMock(side_effect=capture_user)
    await env_nvidia_user._stage_resources_and_gpu_compose_files()

    assert (
        "deploy"
        not in uploaded_user["docker-compose-resources.json"]["services"]["main"]
    )

    # 3. AMD ROCm GPU (MI355X): no driver:nvidia; adds docker-compose-rocm.json with /dev/kfd + /dev/dri.
    env_amd = _make_runcrate_env(
        tmp_path,
        suffix="-amd",
        task_env_config=EnvironmentConfig(
            cpus=8, memory_mb=16384, gpus=8, gpu_types=["MI355X"]
        ),
    )
    env_amd._resolved_gpu_type = "MI355X"
    uploaded_amd: dict[str, dict[str, Any]] = {}

    async def capture_amd(src: Path | str, target: str) -> None:
        uploaded_amd[Path(target).name] = json.loads(Path(src).read_text())

    env_amd._upload_file_to_host = AsyncMock(side_effect=capture_amd)
    await env_amd._stage_resources_and_gpu_compose_files()

    assert env_amd._use_rocm_compose is True
    assert (
        "deploy"
        not in uploaded_amd["docker-compose-resources.json"]["services"]["main"]
    )
    assert uploaded_amd["docker-compose-rocm.json"] == {
        "services": {
            "main": {
                "devices": ["/dev/kfd:/dev/kfd", "/dev/dri:/dev/dri"],
            }
        }
    }
    compose_files = _compose_files_from_command(env_amd._compose_cmd(["up", "-d"]))
    assert any(path.endswith("/docker-compose-rocm.json") for path in compose_files)

    # 4. AMD ROCm GPU where user compose already maps /dev/kfd: skips docker-compose-rocm.json.
    env_amd_user = _make_runcrate_env(
        tmp_path,
        suffix="-amd-user",
        compose="services:\n  main:\n    devices:\n      - /dev/kfd:/dev/kfd\n",
        task_env_config=EnvironmentConfig(gpus=8, gpu_types=["MI355X"]),
    )
    env_amd_user._resolved_gpu_type = "MI355X"
    env_amd_user._compose_exec = AsyncMock(return_value=ExecResult(return_code=0))
    env_amd_user._ssh_exec = AsyncMock(
        return_value=ExecResult(
            stdout=json.dumps(
                {"services": {"main": {"devices": ["/dev/kfd:/dev/kfd"]}}}
            ),
            return_code=0,
        )
    )
    uploaded_amd_user: dict[str, dict[str, Any]] = {}

    async def capture_amd_user(src: Path | str, target: str) -> None:
        uploaded_amd_user[Path(target).name] = json.loads(Path(src).read_text())

    env_amd_user._upload_file_to_host = AsyncMock(side_effect=capture_amd_user)
    await env_amd_user._stage_resources_and_gpu_compose_files()

    assert env_amd_user._use_rocm_compose is False
    assert "docker-compose-rocm.json" not in uploaded_amd_user


async def test_launch_payload_includes_optional_fields(tmp_path: Path) -> None:
    posted_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/v1/instances/types":
            return httpx.Response(
                200,
                json={"data": [_offer("slug-h100", gpu_type="H100", hourly_rate=2.75)]},
            )
        if request.method == "POST" and request.url.path == "/api/v1/instances":
            body = json.loads(request.content)
            posted_bodies.append(body)
            return httpx.Response(
                201,
                json={"data": {"id": "inst-created", "gpu_type": "H100"}},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    env = _make_runcrate_env(
        tmp_path,
        task_env_config=EnvironmentConfig(gpus=1, gpu_types=["H100"]),
        ssh_key_id="existing-key-id",
        region="eu-west",
        include_community=True,
        include_spot=True,
        eea_only=True,
        max_runtime_minutes=90,
        idle_shutdown_minutes=15,
    )
    env._client = _make_client(handler)

    instance_id = await env._launch_instance()
    assert instance_id == "inst-created"
    assert len(posted_bodies) == 1
    body = posted_bodies[0]
    assert body["instance_type_id"] == "slug-h100"
    assert body["ssh_key_id"] == "existing-key-id"
    assert body["expected_hourly_rate"] == 2.75
    assert body["template"] == "ubuntu-devbox"
    assert body["region"] == "eu-west"
    assert body["include_community"] is True
    assert body["include_spot"] is True
    assert body["eea_only"] is True
    assert body["max_runtime_minutes"] == 90
    assert body["idle_shutdown_minutes"] == 15
    await env._client.aclose()


async def test_ephemeral_start_exec_transfer_stop_lifecycle(tmp_path: Path) -> None:
    env = _make_runcrate_env(
        tmp_path,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        mounts=[{"type": "bind", "source": "/host/logs", "target": "/logs/agent"}],
    )
    env._launch_instance = AsyncMock(return_value="inst-life")
    env._wait_for_instance_ready = AsyncMock()
    env._wait_for_ssh = AsyncMock()
    env._wait_for_cloud_init = AsyncMock()
    env._bootstrap_docker = AsyncMock()
    env._start_compose = AsyncMock()

    await env.start(force_build=True)
    assert env.instance_id == "inst-life"
    env._launch_instance.assert_awaited_once()
    env._wait_for_instance_ready.assert_awaited_once()
    env._wait_for_ssh.assert_awaited_once()
    env._wait_for_cloud_init.assert_awaited_once()
    env._bootstrap_docker.assert_awaited_once()
    env._start_compose.assert_awaited_once_with(True)

    # Verify compose command includes no-network and environment files.
    compose_files = _compose_files_from_command(env._compose_cmd(["up", "-d"]))
    assert any(
        path.endswith("/docker-compose-environment.json") for path in compose_files
    )
    assert any(
        path.endswith("/docker-compose-no-network.yaml") for path in compose_files
    )

    # Verify detached exec polling.
    env._compose_ops._POLL_INTERVAL_SEC = 0
    env._compose_exec = AsyncMock(
        side_effect=[
            ExecResult(return_code=0),
            ExecResult(stdout="0", return_code=0),
            ExecResult(stdout="ok\n", return_code=0),
            ExecResult(stdout="", return_code=0),
            ExecResult(return_code=0),
        ]
    )
    result = await env.exec("echo ok", cwd="/work", env={"FOO": "bar"}, timeout_sec=10)
    assert result.return_code == 0
    assert result.stdout == "ok\n"

    # Verify upload/download file & dir over tar + SSH.
    upload_src = tmp_path / "local.txt"
    upload_src.write_text("payload")
    env._ssh_raw = AsyncMock(return_value=(b"", b"", 0))
    env._compose_exec = AsyncMock(return_value=ExecResult(return_code=0))
    env._ssh_exec = AsyncMock(return_value=ExecResult(return_code=0))
    await env.upload_file(upload_src, "/app/local.txt")
    assert "tar xf - -C /tmp" in env._ssh_raw.await_args.args[0]

    upload_dir = tmp_path / "src_dir"
    upload_dir.mkdir()
    (upload_dir / "a.txt").write_text("alpha")
    await env.upload_dir(upload_dir, "/app/dir")

    # Fast-path download from self-bound /logs/agent.
    env._ssh_raw = AsyncMock(return_value=(_tar_bytes({"out.txt": b"done"}), b"", 0))
    downloaded_file = tmp_path / "dl" / "out.txt"
    await env.download_file("/logs/agent/out.txt", downloaded_file)
    assert downloaded_file.read_bytes() == b"done"
    assert "sudo" not in env._ssh_raw.await_args.args[0]

    env._ssh_raw = AsyncMock(return_value=(_tar_bytes({"sub.txt": b"dirdata"}), b"", 0))
    downloaded_dir = tmp_path / "dl_dir"
    await env.download_dir("/logs/agent", downloaded_dir)
    assert (downloaded_dir / "sub.txt").read_bytes() == b"dirdata"

    # Stop with delete=False retains instance and cleans staging dir.
    env._host = "203.0.113.10"
    env._ssh_ready = True
    env._compose_started = True
    env._compose_exec = AsyncMock(return_value=ExecResult(return_code=0))
    env._ssh_exec = AsyncMock(return_value=ExecResult(return_code=0))
    await env.stop(delete=False)
    assert env._ssh_exec.await_args.args[0] == "rm -rf /harbor/test-task__abc123"


async def test_attach_mode_reuses_instance_and_never_deletes_on_stop(
    tmp_path: Path,
) -> None:
    deleted = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal deleted
        deleted = True
        return httpx.Response(204)

    env = _make_runcrate_env(
        tmp_path,
        launch_mode="attach",
        instance_id="inst-attached",
    )
    env._client = _make_client(handler)
    env._launch_instance = AsyncMock()
    env._wait_for_instance_ready = AsyncMock()
    env._wait_for_ssh = AsyncMock()
    env._wait_for_cloud_init = AsyncMock()
    env._bootstrap_docker = AsyncMock()
    env._start_compose = AsyncMock()

    await env.start(force_build=False)
    env._launch_instance.assert_not_called()
    env._wait_for_instance_ready.assert_awaited_once()
    env._start_compose.assert_awaited_once_with(False)

    env._host = "203.0.113.99"
    env._ssh_ready = True
    env._compose_started = True
    env._compose_exec = AsyncMock(return_value=ExecResult(return_code=0))
    env._ssh_exec = AsyncMock(return_value=ExecResult(return_code=0))

    await env.stop(delete=True)
    assert deleted is False
    env._compose_exec.assert_awaited_once_with(
        ["down", "--remove-orphans"], timeout_sec=60
    )


async def test_non_root_ssh_user_uses_sudo_and_docker_fallback(tmp_path: Path) -> None:
    env = _make_runcrate_env(tmp_path, ssh_user="ubuntu")
    env._ssh_exec = AsyncMock(
        side_effect=[
            ExecResult(stderr="permission denied", return_code=1),
            ExecResult(return_code=0),
        ]
    )

    await env._ensure_docker_ready()
    assert [call.args[0] for call in env._ssh_exec.await_args_list] == [
        "docker info",
        "sudo docker info",
    ]
    assert env._docker_cmd == "sudo docker"


async def test_hardening_ssh_args_env_isolation_output_callback_and_partial_start(
    tmp_path: Path,
) -> None:
    # 1. Option validation rejects SSH injection, inf/nan strings, and orphan ssh_public_key_path.
    with pytest.raises(ValueError, match="ssh_user"):
        RuncrateEnvironment.parse_options({"ssh_user": "-oProxyCommand=id"})
    with pytest.raises(ValueError, match="max_hourly_rate"):
        RuncrateEnvironment.parse_options({"max_hourly_rate": "inf"})
    with pytest.raises(ValueError, match="ssh_public_key_path"):
        RuncrateEnvironment.parse_options({"ssh_public_key_path": "/tmp/id.pub"})

    # 2. Mid-string GB aliases and exact canonical A100 vs task A100 alias.
    assert _normalize_gpu_type("H100-80GB-SXM5") == "H100"
    assert _normalize_gpu_type("H200-141GB-NVL") == "H200_nvl"
    assert _normalize_gpu_type("A100-40GB-PCIe") == "A100"
    assert _normalize_gpu_type("A100-80GB-SXM4") == "A100_80G"
    assert _normalize_gpu_type("A100") == "A100_80G"
    assert _normalize_gpu_type("A100", exact_canonical=True) == "A100"

    # 3. _ssh_base_cmd uses IdentitiesOnly=yes, -l user -- host, and quotes known_hosts with spaces.
    spaced_dir = tmp_path / "dir with spaces"
    spaced_dir.mkdir()
    key_file = spaced_dir / "id_ed25519"
    key_file.write_text("KEY")
    env = _make_runcrate_env(
        tmp_path,
        suffix="-hardening",
        ssh_key_path=key_file,
        ssh_known_hosts_path=spaced_dir / "known_hosts",
        task_env_config=EnvironmentConfig(env={"LD_PRELOAD": "/evil.so", "FOO": "bar"}),
    )
    env._host = "203.0.113.55"
    ssh_cmd = env._ssh_base_cmd(stdin_null=True)
    assert "IdentitiesOnly=yes" in ssh_cmd
    assert ssh_cmd[-4:] == ["-l", "root", "--", "203.0.113.55"]
    assert any(
        arg == f'UserKnownHostsFile="{spaced_dir / "known_hosts"}"' for arg in ssh_cmd
    )

    # 4. Task env vars stay in VM --env-file, NEVER in host docker compose process env.
    staged_env_file_content: list[str] = []

    async def capture_env_file(src: Path | str, _target: str) -> None:
        staged_env_file_content.append(Path(src).read_text(encoding="utf-8"))

    env._upload_file_to_host = AsyncMock(side_effect=capture_env_file)
    await env._stage_compose_env_file()
    assert env._has_compose_env_file is True
    assert "FOO='bar'" in staged_env_file_content[0]
    assert "--env-file" in env._compose_cmd(["up", "-d"])

    captured_ssh_env: list[dict[str, str] | None] = []

    async def capture_ssh_exec(
        _command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        captured_ssh_env.append(env)
        return ExecResult(return_code=0)

    env._ssh_exec = AsyncMock(side_effect=capture_ssh_exec)
    await env._compose_exec(["ps"])
    assert captured_ssh_env[0] is not None
    assert "LD_PRELOAD" not in captured_ssh_env[0]
    assert "FOO" not in captured_ssh_env[0]
    assert "MAIN_IMAGE_NAME" in captured_ssh_env[0]

    # 5. _ssh_exec rejects invalid env keys and uses `env --` safely, never streaming internal output.
    env_raw = _make_runcrate_env(tmp_path, suffix="-raw")
    env_raw._host = "203.0.113.56"
    env_raw._ssh_raw = AsyncMock(return_value=(b"secret-config\n", b"", 0))
    streamed: list[tuple[str, str]] = []

    async def cb(text: str, stream: str) -> None:
        streamed.append((stream, text))

    with env_raw.scoped_output_callback(cb):
        await env_raw._ssh_exec("cat secret", env={"VALID_KEY": "val"})
    assert streamed == []
    assert env_raw._ssh_raw.await_args.args[0].startswith(
        "env -- VALID_KEY=val bash -lc "
    )

    with pytest.raises(ValueError, match="Invalid environment variable name"):
        await env_raw._ssh_exec("true", env={"BAD;id": "1"})

    # 6. Partial start failure automatically cleans up billed VM and ephemeral SSH key.
    deleted_paths: list[str] = []

    def cleanup_handler(request: httpx.Request) -> httpx.Response:
        deleted_paths.append(request.url.path)
        return httpx.Response(204)

    env_fail = _make_runcrate_env(tmp_path, suffix="-partial")
    env_fail._client = _make_client(cleanup_handler)
    env_fail._created_ephemeral_ssh_key_id = "ephem-key-1"
    env_fail._launch_instance = AsyncMock(return_value="inst-leaked")
    env_fail._wait_for_instance_ready = AsyncMock(
        side_effect=RuntimeError("boot timeout")
    )

    with pytest.raises(RuntimeError, match="boot timeout"):
        await env_fail.start(force_build=False)

    assert deleted_paths == [
        "/api/v1/instances/inst-leaked",
        "/api/v1/ssh-keys/ephem-key-1",
    ]
    assert env_fail._instance_deleted is True
    assert env_fail._client is None


async def test_standalone_p2_hardenings(tmp_path: Path) -> None:
    # 1. _validate_ssh_host rejects IPv6 scope IDs and whitespace/control characters.
    for bad_host in ("fe80::1%eth0", "fe80::1%a b", "203.0.113.1\n", "-oProxy=1"):
        with pytest.raises(ValueError, match="Invalid Runcrate SSH host"):
            _validate_ssh_host(bad_host)

    # 2. ssh_known_hosts_path rejects quotes and newlines.
    for bad_path in ('/tmp/a"b', "/tmp/a\nb", "/tmp/a\rb"):
        with pytest.raises(ValueError, match="ssh_known_hosts_path"):
            RuncrateEnvironment.parse_options({"ssh_known_hosts_path": bad_path})

    # 3. _ssh_exec places `env --` inside `sudo -n -u <user>` when user + env are combined.
    env = _make_runcrate_env(tmp_path, suffix="-sudoenv")
    env._host = "203.0.113.70"
    env._ssh_raw = AsyncMock(return_value=(b"ok\n", b"", 0))
    await env._ssh_exec("echo $FOO", env={"FOO": "bar"}, user="agent")
    sent_cmd = env._ssh_raw.await_args.args[0]
    assert sent_cmd.startswith("sudo -n -u agent env -- FOO=bar bash -lc ")

    # 4. _exec_main_detached propagates -u <user> across poll/read/rm calls.
    env._compose_ops._POLL_INTERVAL_SEC = 0
    env._compose_exec = AsyncMock(
        side_effect=[
            ExecResult(return_code=0),
            ExecResult(stdout="0", return_code=0),
            ExecResult(stdout="done\n", return_code=0),
            ExecResult(stdout="", return_code=0),
            ExecResult(return_code=0),
        ]
    )
    res = await env.exec("echo done", user="worker")
    assert res.return_code == 0
    for call in env._compose_exec.await_args_list:
        subcmd = call.args[0]
        assert "-u" in subcmd and subcmd[subcmd.index("-u") + 1] == "worker"

    # 5. Ephemeral key deletion remains retryable after transient failure, and local unlink clears ssh_key_path.
    attempts = 0

    def flaky_delete(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500, json={"error": {"message": "transient"}})
        return httpx.Response(204)

    env_retry = _make_runcrate_env(tmp_path, suffix="-retrykey")
    ephem = tmp_path / "ephem_id_ed25519"
    ephem.write_text("KEY")
    env_retry.ssh_key_path = ephem
    env_retry._ephemeral_ssh_key_path = ephem
    env_retry._created_ephemeral_ssh_key_id = "ephem-retry-1"
    env_retry._client = _make_client(flaky_delete)

    await env_retry.stop(delete=True)
    assert env_retry._created_ephemeral_ssh_key_id == "ephem-retry-1"
    assert env_retry.ssh_key_path is None
    assert not ephem.exists()

    env_retry._client = _make_client(flaky_delete)
    await env_retry.stop(delete=True)
    assert env_retry._created_ephemeral_ssh_key_id is None
    assert attempts == 2
