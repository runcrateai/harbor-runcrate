from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import io
import ipaddress
import json
import logging
import math
import os
import re
import shlex
import shutil
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self, override
from urllib.parse import quote, urlparse
from uuid import uuid4

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519
from harbor.constants import MAIN_SERVICE_NAME
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.compose_service_ops import (
    ComposeServiceOpsMixin,
    ComposeServiceTransport,
)
from harbor.environments.definition import (
    require_agent_environment_definition,
    should_use_prebuilt_docker_image,
)
from harbor.environments.dind_compose import DinDComposeOps
from harbor.environments.docker import (
    COMPOSE_BUILD_PATH,
    COMPOSE_NO_NETWORK_PATH,
    COMPOSE_PREBUILT_PATH,
    ENV_COMPOSE_NAME,
    RESOURCES_COMPOSE_NAME,
    self_bind_mount,
    write_mounts_compose_file,
    write_resources_compose_file,
)
from harbor.environments.docker.compose_env import (
    ComposeInfraEnvVars,
    legacy_log_mount_env_vars,
    merge_compose_env,
    render_compose_env_file,
)
from harbor.environments.docker.docker import (
    _sanitize_docker_compose_project_name,
    _sanitize_docker_image_name,
)
from harbor.environments.options import EnvironmentOptions
from harbor.environments.tar_transfer import (
    extract_dir_from_bytes,
    extract_file_from_bytes,
    pack_dir_to_bytes,
    tar_pack_succeeded,
)
from harbor.models.task.config import (
    EnvironmentConfig,
    NetworkPolicy,
    TpuSpec,
)
from harbor.models.trial.config import ResourceMode, ServiceVolumeConfig
from harbor.models.trial.paths import TrialPaths
from harbor.utils.env import resolve_env_vars
from pydantic import Field, StrictBool, ValidationInfo, field_validator, model_validator

_DEFAULT_API_BASE_URL = "https://www.runcrate.ai"
_DEFAULT_TEMPLATE = "ubuntu-devbox"
_HARBOR_ROOT_VM = "/harbor"
_COMPOSE_DIR_NAME = "compose"
_ENVIRONMENT_DIR_NAME = "environment"
_MOUNTS_COMPOSE_NAME = "docker-compose-mounts.json"
_ROCM_COMPOSE_NAME = "docker-compose-rocm.json"
_COMPOSE_ENV_FILE_NAME = "docker-compose-interpolation.env"

_SHELL_ENV_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SSH_USER_PATTERN = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._-]*$")
_SSH_HOST_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

_DEFAULT_SSH_USER = "root"
_DEFAULT_SSH_PORT = 22
_DEFAULT_HTTP_TIMEOUT_SEC = 120.0
_DEFAULT_STATUS_POLL_INTERVAL_SEC = 5.0
_DEFAULT_SSH_CONNECT_TIMEOUT_SEC = 300
_DEFAULT_DOCKER_READY_TIMEOUT_SEC = 600
_DEFAULT_COMPOSE_UP_TIMEOUT_SEC = 180
_DEFAULT_INSTANCE_READY_TIMEOUT_SEC = 900

_ALLOWED_GPU_COUNTS = frozenset({1, 2, 4, 8})
_TERMINAL_FAILURE_STATUSES = frozenset({"error", "terminated"})
_RUNNING_STATUSES = frozenset({"running"})
_AMBIGUOUS_GATEWAY_STATUSES = frozenset({502, 504})

_CANONICAL_GPU_TYPES: tuple[str, ...] = (
    "B300",
    "B200",
    "H200",
    "H200_nvl",
    "H100",
    "GH200",
    "A100_80G",
    "A100",
    "L40S",
    "L40",
    "RTXPro6000",
    "RTX6000Ada",
    "RTX5090",
    "RTX4090",
    "A40",
    "A6000",
    "A10",
    "A4000",
    "V100",
    "V100_32G",
    "MI355X",
    "MI350X",
    "MI300X",
    "MI250X",
    "MI210",
    "CPU",
)

_AMD_GPU_TYPES = frozenset({"MI355X", "MI350X", "MI300X", "MI250X", "MI210"})

_GPU_TYPE_ALIASES: dict[str, str] = {
    "B300": "B300",
    "B300288": "B300",
    "B200": "B200",
    "B200180": "B200",
    "B200192": "B200",
    "H200": "H200",
    "H200141": "H200",
    "H200SXM": "H200",
    "H200SXM5": "H200",
    "H200141SXM": "H200",
    "H200NVL": "H200_nvl",
    "H200141NVL": "H200_nvl",
    "H200NVL141": "H200_nvl",
    "H100": "H100",
    "H10080": "H100",
    "H100SXM": "H100",
    "H100SXM5": "H100",
    "H100PCIE": "H100",
    "H10080SXM": "H100",
    "H10080SXM5": "H100",
    "H10080PCIE": "H100",
    "H100SXM80": "H100",
    "H100SXM580": "H100",
    "H100PCIE80": "H100",
    "GH200": "GH200",
    "GH20096": "GH200",
    "GH200144": "GH200",
    "GH200480": "GH200",
    "A100": "A100_80G",
    "A10080": "A100_80G",
    "A100XL": "A100_80G",
    "A100SXM": "A100_80G",
    "A100SXM480": "A100_80G",
    "A10080SXM4": "A100_80G",
    "A100PCIE80": "A100_80G",
    "A10080SXM": "A100_80G",
    "A10080PCIE": "A100_80G",
    "A10040": "A100",
    "A100SXM440": "A100",
    "A10040SXM4": "A100",
    "A100PCIE40": "A100",
    "A10040SXM": "A100",
    "A10040PCIE": "A100",
    "L40S": "L40S",
    "L40S48": "L40S",
    "L40": "L40",
    "L4048": "L40",
    "RTXPRO6000": "RTXPro6000",
    "RTXPRO600096": "RTXPro6000",
    "RTXPRO6000BLACKWELL": "RTXPro6000",
    "RTXPRO6000SERVER": "RTXPro6000",
    "RTX6000ADA": "RTX6000Ada",
    "RTX6000ADA48": "RTX6000Ada",
    "6000ADA": "RTX6000Ada",
    "RTX5090": "RTX5090",
    "RTX509032": "RTX5090",
    "5090": "RTX5090",
    "RTX4090": "RTX4090",
    "RTX409024": "RTX4090",
    "4090": "RTX4090",
    "A40": "A40",
    "A4048": "A40",
    "A6000": "A6000",
    "RTXA6000": "A6000",
    "A600048": "A6000",
    "RTXA600048": "A6000",
    "A10": "A10",
    "A1024": "A10",
    "A4000": "A4000",
    "RTXA4000": "A4000",
    "A400016": "A4000",
    "RTXA400016": "A4000",
    "V100": "V100",
    "V10016": "V100",
    "V100SXM216": "V100",
    "V100PCIE16": "V100",
    "V10032": "V100_32G",
    "V100SXM232": "V100_32G",
    "V100PCIE32": "V100_32G",
    "MI355X": "MI355X",
    "MI355X288": "MI355X",
    "MI350X": "MI350X",
    "MI350X288": "MI350X",
    "MI300X": "MI300X",
    "MI300X192": "MI300X",
    "MI250X": "MI250X",
    "MI250X128": "MI250X",
    "MI210": "MI210",
    "MI21064": "MI210",
    "CPU": "CPU",
}


_CANONICAL_GPU_BY_EXACT: dict[str, str] = {
    code.upper(): code for code in _CANONICAL_GPU_TYPES
}


def _gpu_type_key(value: str) -> str:
    """Normalize a GPU type spelling: case, separators, vendor prefix, and GB suffix."""
    key = re.sub(r"[\s_-]", "", value.strip().upper())
    key = re.sub(r"^(?:NVIDIA|AMDINSTINCT|AMD)", "", key)
    return re.sub(r"(\d)(?:GIB|GB|GI|G)(?=$|[A-Z])", r"\1", key)


def _normalize_gpu_type(
    value: str,
    *,
    exact_canonical: bool = False,
) -> str | None:
    """Resolve a user or task GPU type spelling to Runcrate's canonical code.

    When *exact_canonical* is True (provider-specific ``gpu_type`` option), exact
    Runcrate canonical codes such as ``A100`` (40GB) are preserved instead of
    applying the portable ``A100 -> A100_80G`` task alias.
    """
    stripped = value.strip()
    if exact_canonical and stripped.upper() in _CANONICAL_GPU_BY_EXACT:
        return _CANONICAL_GPU_BY_EXACT[stripped.upper()]
    key = _gpu_type_key(stripped)
    return _GPU_TYPE_ALIASES.get(key)


def _validate_ssh_host(host: str) -> str:
    """Validate an SSH host (IP literal or safe hostname without leading dash)."""
    if any(char in host for char in ("\n", "\r", "\x00")):
        raise ValueError(f"Invalid Runcrate SSH host: {host!r}")
    cleaned = host.strip()
    if (
        not cleaned
        or cleaned.startswith("-")
        or "%" in cleaned
        or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in cleaned)
    ):
        raise ValueError(f"Invalid Runcrate SSH host: {host!r}")
    try:
        ipaddress.ip_address(cleaned)
        return cleaned
    except ValueError:
        pass
    if not _SSH_HOST_PATTERN.fullmatch(cleaned):
        raise ValueError(f"Invalid Runcrate SSH host: {host!r}")
    return cleaned


def _validate_env_vars(env: dict[str, str]) -> list[str]:
    """Validate environment variable names for safe host-side ``env --`` passing."""
    assignments: list[str] = []
    for key, value in env.items():
        if not _SHELL_ENV_NAME_PATTERN.fullmatch(key):
            raise ValueError(f"Invalid environment variable name: {key!r}")
        assignments.append(f"{key}={value}")
    return assignments


def _is_amd_gpu_type(gpu_type: str | None) -> bool:
    if gpu_type is None:
        return False
    upper = gpu_type.strip().upper()
    return upper in _AMD_GPU_TYPES or upper.startswith("MI")


def _normalize_region(region: str | None) -> str | None:
    if region is None:
        return None
    cleaned = region.strip()
    if not cleaned or cleaned.lower() == "global":
        return None
    return cleaned


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:12]


def _instance_name(environment_name: str, session_id: str, launch_nonce: str) -> str:
    raw = f"harbor-{environment_name}-{session_id}-{launch_nonce}"
    safe = "".join(char if char.isalnum() or char in "-_" else "-" for char in raw)
    safe = re.sub(r"-+", "-", safe).strip("-_")
    if len(safe) <= 120:
        return safe
    return f"{safe[:107].rstrip('-_')}-{_short_hash(raw)}"


def _ssh_key_name(session_id: str, launch_nonce: str) -> str:
    raw = f"harbor-{session_id}-{launch_nonce}"
    safe = "".join(char if char.isalnum() or char in "-_" else "-" for char in raw)
    safe = re.sub(r"-+", "-", safe).strip("-_")
    if len(safe) <= 80:
        return safe
    return f"{safe[:67].rstrip('-_')}-{_short_hash(raw)}"


def _openssh_sha256_fingerprint(public_key: str) -> str:
    """Compute OpenSSH's SHA256 fingerprint (``SHA256:...`` without padding)."""
    parts = public_key.strip().split()
    if len(parts) < 2:
        raise ValueError("Invalid OpenSSH public key format.")
    try:
        blob = base64.b64decode(parts[1].encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 payload in OpenSSH public key.") from exc
    digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    return f"SHA256:{digest}"


def _generate_ephemeral_ed25519_keypair(private_key_path: Path) -> str:
    """Generate an Ed25519 SSH keypair at *private_key_path* (0o600) and return the public key."""
    private_key = ed25519.Ed25519PrivateKey.generate()
    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.OpenSSH,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_bytes = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.OpenSSH,
        format=serialization.PublicFormat.OpenSSH,
    )
    public_key = f"{public_bytes.decode('ascii')} harbor-runcrate"
    private_key_path.parent.mkdir(parents=True, exist_ok=True)
    private_key_path.touch(mode=0o600, exist_ok=True)
    private_key_path.chmod(0o600)
    private_key_path.write_bytes(private_bytes)
    private_key_path.chmod(0o600)
    public_key_path = Path(f"{private_key_path}.pub")
    public_key_path.write_text(f"{public_key}\n", encoding="utf-8")
    return public_key


def _load_public_key_for_private_key(
    private_key_path: Path,
    public_key_path: Path | None = None,
) -> str:
    """Read or derive the OpenSSH public key matching *private_key_path*."""
    if public_key_path is not None:
        text = public_key_path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"SSH public key file is empty: {public_key_path}")
        return text

    sibling_pub = Path(f"{private_key_path}.pub")
    if sibling_pub.is_file():
        text = sibling_pub.read_text(encoding="utf-8").strip()
        if text:
            return text

    key_bytes = private_key_path.read_bytes()
    try:
        private_key = serialization.load_ssh_private_key(key_bytes, password=None)
    except (ValueError, TypeError):
        try:
            private_key = serialization.load_pem_private_key(key_bytes, password=None)
        except Exception as exc:
            raise ValueError(
                f"Could not derive an OpenSSH public key from {private_key_path}; "
                "provide ssh_public_key_path or a '<ssh_key_path>.pub' file."
            ) from exc

    public_key_obj = private_key.public_key()
    try:
        pub_bytes = public_key_obj.public_bytes(
            encoding=serialization.Encoding.OpenSSH,
            format=serialization.PublicFormat.OpenSSH,
        )
    except Exception as exc:
        raise ValueError(
            f"Unsupported SSH private key type in {private_key_path}; "
            "provide ssh_public_key_path or a '<ssh_key_path>.pub' file."
        ) from exc
    return pub_bytes.decode("ascii")


def _write_rocm_compose_file(path: Path) -> Path:
    """Write a Compose override exposing AMD ROCm devices to services.main."""
    compose = {
        "services": {
            MAIN_SERVICE_NAME: {
                "devices": ["/dev/kfd:/dev/kfd", "/dev/dri:/dev/dri"],
            }
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compose, indent=2), encoding="utf-8")
    return path


def _as_dict(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {str(key): item for key, item in value.items()}


def _as_dict_list(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        return []
    items: list[dict[str, object]] = []
    for raw in value:
        parsed = _as_dict(raw)
        if parsed is not None:
            items.append(parsed)
    return items


def _as_str(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        if math.isfinite(numeric):
            return numeric
    return None


def _as_bool(value: object) -> bool:
    return value is True


@dataclass(frozen=True)
class _RuncrateOffer:
    id: str
    gpu_type: str
    gpu_count: int
    cpu_cores: int | None
    memory_gb: float | None
    storage_gb: float | None
    region: str | None
    deployment_type: str | None
    host_tier: str | None
    term_only: bool
    port_mapped: bool
    hourly_rate: float


def _parse_offer(raw: dict[str, object]) -> _RuncrateOffer | None:
    offer_id = _as_str(raw.get("id"))
    gpu_type = _as_str(raw.get("gpu_type"))
    gpu_count = _as_int(raw.get("gpu_count"))
    hourly_rate = _as_float(raw.get("hourly_rate"))
    if (
        offer_id is None
        or gpu_type is None
        or gpu_count is None
        or gpu_count < 0
        or hourly_rate is None
        or hourly_rate <= 0
    ):
        return None
    return _RuncrateOffer(
        id=offer_id,
        gpu_type=gpu_type,
        gpu_count=gpu_count,
        cpu_cores=_as_int(raw.get("cpu_cores")),
        memory_gb=_as_float(raw.get("memory_gb")),
        storage_gb=_as_float(raw.get("storage_gb")),
        region=_as_str(raw.get("region")),
        deployment_type=_as_str(raw.get("deployment_type")),
        host_tier=_as_str(raw.get("host_tier")),
        term_only=_as_bool(raw.get("term_only")),
        port_mapped=_as_bool(raw.get("port_mapped")),
        hourly_rate=hourly_rate,
    )


def _is_direct_ssh_ondemand_vm(offer: _RuncrateOffer) -> bool:
    return (
        offer.deployment_type is not None
        and offer.deployment_type.lower() == "vm"
        and not offer.term_only
        and not offer.port_mapped
    )


def _offer_meets_resources(
    offer: _RuncrateOffer,
    *,
    min_cpus: int | None,
    min_memory_gb: int | None,
    min_storage_gb: int | None,
    max_hourly_rate: float | None,
) -> bool:
    if min_cpus is not None and (offer.cpu_cores is None or offer.cpu_cores < min_cpus):
        return False
    if min_memory_gb is not None and (
        offer.memory_gb is None or offer.memory_gb < min_memory_gb
    ):
        return False
    if min_storage_gb is not None and (
        offer.storage_gb is None or offer.storage_gb < min_storage_gb
    ):
        return False
    return not (max_hourly_rate is not None and offer.hourly_rate > max_hourly_rate)


def _select_cheapest_offer(
    raw_offers: Sequence[dict[str, object]],
    *,
    requested_gpus: int,
    expected_gpu_type: str | None = None,
    min_cpus: int | None = None,
    min_memory_gb: int | None = None,
    min_storage_gb: int | None = None,
    max_hourly_rate: float | None = None,
) -> _RuncrateOffer | None:
    """Filter Runcrate offers to direct-SSH on-demand VMs and pick the cheapest."""
    eligible: list[_RuncrateOffer] = []
    for raw in raw_offers:
        offer = _parse_offer(raw)
        if offer is None:
            continue
        if not _is_direct_ssh_ondemand_vm(offer):
            continue
        if requested_gpus == 0:
            if offer.gpu_count != 0:
                continue
        else:
            if offer.gpu_count != requested_gpus:
                continue
            if offer.gpu_type.upper() == "CPU":
                continue
        if expected_gpu_type is not None and (
            offer.gpu_type.lower() != expected_gpu_type.lower()
        ):
            continue
        if not _offer_meets_resources(
            offer,
            min_cpus=min_cpus,
            min_memory_gb=min_memory_gb,
            min_storage_gb=min_storage_gb,
            max_hourly_rate=max_hourly_rate,
        ):
            continue
        eligible.append(offer)
    if not eligible:
        return None
    eligible.sort(key=lambda item: (item.hourly_rate, item.id))
    return eligible[0]


class _RuncrateAPIError(RuntimeError):
    """Error raised when a Runcrate REST v1 request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        outcome_unknown: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.outcome_unknown = outcome_unknown


class _RuncrateClient:
    """Minimal async HTTP client for Runcrate REST API v1."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = _DEFAULT_API_BASE_URL,
        timeout_sec: float = _DEFAULT_HTTP_TIMEOUT_SEC,
        transport: httpx.AsyncBaseTransport | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._logger = logger or logging.getLogger(__name__)
        self._http = httpx.AsyncClient(
            base_url=self._base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
            },
            timeout=httpx.Timeout(timeout_sec),
            follow_redirects=False,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    @staticmethod
    def _parse_error(response: httpx.Response) -> tuple[str | None, str]:
        code: str | None = None
        message: str | None = None
        try:
            payload = response.json()
        except ValueError:
            payload = None
        parsed = _as_dict(payload)
        if parsed is not None:
            error_obj = _as_dict(parsed.get("error"))
            if error_obj is not None:
                code = _as_str(error_obj.get("code"))
                message = _as_str(error_obj.get("message"))
            else:
                code = _as_str(parsed.get("code"))
                message = _as_str(parsed.get("message")) or _as_str(parsed.get("error"))
        if message is None:
            text = response.text.strip()
            message = text[:300] if text else (response.reason_phrase or "HTTP error")
        return code, message

    @staticmethod
    def _unwrap_data(payload: object) -> object:
        parsed = _as_dict(payload)
        if parsed is not None and "data" in parsed:
            return parsed["data"]
        return payload

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict[str, object] | None = None,
        allowed_statuses: frozenset[int] = frozenset({200, 201}),
    ) -> httpx.Response:
        try:
            response = await self._http.request(
                method,
                path,
                params=params,
                json=json_body,
            )
        except httpx.RequestError as exc:
            raise _RuncrateAPIError(
                f"Runcrate API request {method} {path} failed: {exc}",
                status_code=None,
                code=None,
                outcome_unknown=True,
            ) from exc

        if 300 <= response.status_code < 400:
            raise _RuncrateAPIError(
                f"Runcrate API returned unexpected redirect ({response.status_code}) "
                f"for {method} {path}.",
                status_code=response.status_code,
                code=None,
                outcome_unknown=False,
            )

        if response.status_code in allowed_statuses:
            return response

        code, message = self._parse_error(response)
        outcome_unknown = (
            response.status_code in _AMBIGUOUS_GATEWAY_STATUSES and code is None
        )
        code_suffix = f" [{code}]" if code is not None else ""
        raise _RuncrateAPIError(
            f"Runcrate API {method} {path} failed with HTTP {response.status_code}"
            f"{code_suffix}: {message}",
            status_code=response.status_code,
            code=code,
            outcome_unknown=outcome_unknown,
        )

    def _decode_json(self, response: httpx.Response, *, context: str) -> object:
        try:
            return response.json()
        except ValueError as exc:
            raise _RuncrateAPIError(
                f"Runcrate API returned invalid JSON for {context}.",
                status_code=response.status_code,
                outcome_unknown=False,
            ) from exc

    async def list_instance_types(
        self,
        *,
        gpu_type: str | None = None,
        gpu_count: int | None = None,
        region: str | None = None,
        include_community: bool = False,
        include_spot: bool = False,
    ) -> list[dict[str, object]]:
        params: dict[str, str] = {}
        if gpu_type is not None and gpu_type.strip():
            params["gpu_type"] = gpu_type.strip()
        if gpu_count is not None:
            if gpu_count not in _ALLOWED_GPU_COUNTS:
                raise ValueError(
                    f"Runcrate supports GPU counts in {sorted(_ALLOWED_GPU_COUNTS)}; "
                    f"got {gpu_count}."
                )
            params["gpu_count"] = str(gpu_count)
        normalized_region = _normalize_region(region)
        if normalized_region is not None:
            params["region"] = normalized_region
        if include_community:
            params["include_community"] = "true"
        if include_spot:
            params["include_spot"] = "true"

        response = await self._request(
            "GET",
            "/api/v1/instances/types",
            params=params or None,
            allowed_statuses=frozenset({200}),
        )
        payload = self._decode_json(response, context="GET /api/v1/instances/types")
        data = self._unwrap_data(payload)
        if not isinstance(data, list):
            raise _RuncrateAPIError(
                "Runcrate GET /api/v1/instances/types returned a non-list payload.",
                status_code=response.status_code,
                outcome_unknown=False,
            )
        return _as_dict_list(data)

    async def list_ssh_keys(self) -> list[dict[str, object]]:
        response = await self._request(
            "GET",
            "/api/v1/ssh-keys",
            allowed_statuses=frozenset({200}),
        )
        payload = self._decode_json(response, context="GET /api/v1/ssh-keys")
        data = self._unwrap_data(payload)
        if not isinstance(data, list):
            raise _RuncrateAPIError(
                "Runcrate GET /api/v1/ssh-keys returned a non-list payload.",
                status_code=response.status_code,
                outcome_unknown=False,
            )
        return _as_dict_list(data)

    async def create_ssh_key(
        self,
        *,
        name: str,
        public_key: str,
    ) -> tuple[str, bool]:
        """Upload an SSH public key, returning ``(key_id, created)``.

        On HTTP 409 conflict, looks up the existing key by OpenSSH SHA256
        fingerprint and returns ``(existing_id, False)``.
        """
        cleaned_key = public_key.strip()
        try:
            response = await self._request(
                "POST",
                "/api/v1/ssh-keys",
                json_body={"name": name, "public_key": cleaned_key},
                allowed_statuses=frozenset({200, 201}),
            )
        except _RuncrateAPIError as exc:
            if exc.status_code != 409:
                raise
            expected_fp = _openssh_sha256_fingerprint(cleaned_key)
            existing_keys = await self.list_ssh_keys()
            for entry in existing_keys:
                entry_fp = _as_str(entry.get("fingerprint"))
                entry_id = _as_str(entry.get("id"))
                if (
                    entry_fp is not None
                    and entry_id is not None
                    and entry_fp.rstrip("=") == expected_fp
                ):
                    self._logger.debug(
                        f"Reusing existing Runcrate SSH key {entry_id} matching fingerprint"
                    )
                    return entry_id, False
            raise _RuncrateAPIError(
                "Runcrate SSH key upload returned 409 conflict, but no existing key "
                f"matched fingerprint {expected_fp}.",
                status_code=409,
                code=exc.code,
                outcome_unknown=False,
            ) from exc

        payload = self._decode_json(response, context="POST /api/v1/ssh-keys")
        data = _as_dict(self._unwrap_data(payload))
        key_id = _as_str(data.get("id")) if data is not None else None
        if key_id is None:
            raise _RuncrateAPIError(
                "Runcrate POST /api/v1/ssh-keys did not return an SSH key ID.",
                status_code=response.status_code,
                outcome_unknown=False,
            )
        return key_id, True

    async def delete_ssh_key(self, key_id: str) -> None:
        quoted_id = quote(key_id, safe="")
        await self._request(
            "DELETE",
            f"/api/v1/ssh-keys/{quoted_id}",
            allowed_statuses=frozenset({200, 204, 404}),
        )

    async def list_instances(
        self,
        *,
        search: str | None = None,
    ) -> list[dict[str, object]]:
        params = {"search": search} if search is not None and search.strip() else None
        response = await self._request(
            "GET",
            "/api/v1/instances",
            params=params,
            allowed_statuses=frozenset({200}),
        )
        payload = self._decode_json(response, context="GET /api/v1/instances")
        data = self._unwrap_data(payload)
        if not isinstance(data, list):
            raise _RuncrateAPIError(
                "Runcrate GET /api/v1/instances returned a non-list payload.",
                status_code=response.status_code,
                outcome_unknown=False,
            )
        return _as_dict_list(data)

    async def create_instance(
        self,
        payload: dict[str, object],
    ) -> dict[str, object]:
        try:
            response = await self._request(
                "POST",
                "/api/v1/instances",
                json_body=payload,
                allowed_statuses=frozenset({200, 201}),
            )
        except _RuncrateAPIError as exc:
            if not exc.outcome_unknown:
                raise
            unique_name = _as_str(payload.get("name"))
            if unique_name is None:
                raise
            self._logger.debug(
                "Runcrate POST /api/v1/instances ended with ambiguous outcome; "
                f"checking for existing instance named {unique_name!r}."
            )
            recovered = await self._recover_instance_by_name(unique_name)
            if recovered is not None:
                return recovered
            raise

        raw_payload = self._decode_json(response, context="POST /api/v1/instances")
        data = _as_dict(self._unwrap_data(raw_payload))
        if data is None or _as_str(data.get("id")) is None:
            raise _RuncrateAPIError(
                "Runcrate POST /api/v1/instances did not return an instance ID.",
                status_code=response.status_code,
                outcome_unknown=False,
            )
        return data

    async def _recover_instance_by_name(self, name: str) -> dict[str, object] | None:
        try:
            instances = await self.list_instances(search=name)
        except _RuncrateAPIError as exc:
            self._logger.debug(
                f"Failed to recover Runcrate instance {name!r} after ambiguous launch: {exc}"
            )
            return None

        matches = [
            item
            for item in instances
            if _as_str(item.get("name")) == name and _as_str(item.get("id")) is not None
        ]
        active = [
            item
            for item in matches
            if (_as_str(item.get("status")) or "").lower() != "terminated"
        ]
        if not active:
            return None
        active.sort(
            key=lambda item: _as_str(item.get("created_at")) or "", reverse=True
        )
        recovered = active[0]
        self._logger.debug(
            f"Recovered Runcrate instance {recovered.get('id')} for launch {name!r}."
        )
        return recovered

    async def get_instance_status(self, instance_id: str) -> dict[str, object]:
        quoted_id = quote(instance_id, safe="")
        response = await self._request(
            "GET",
            f"/api/v1/instances/{quoted_id}/status",
            allowed_statuses=frozenset({200}),
        )
        payload = self._decode_json(
            response, context=f"GET /api/v1/instances/{quoted_id}/status"
        )
        data = _as_dict(self._unwrap_data(payload))
        if data is None:
            raise _RuncrateAPIError(
                f"Runcrate status check for {instance_id} returned a non-object payload.",
                status_code=response.status_code,
                outcome_unknown=False,
            )
        return data

    async def get_instance(self, instance_id: str) -> dict[str, object]:
        quoted_id = quote(instance_id, safe="")
        response = await self._request(
            "GET",
            f"/api/v1/instances/{quoted_id}",
            allowed_statuses=frozenset({200}),
        )
        payload = self._decode_json(
            response, context=f"GET /api/v1/instances/{quoted_id}"
        )
        data = _as_dict(self._unwrap_data(payload))
        if data is None:
            raise _RuncrateAPIError(
                f"Runcrate GET instance {instance_id} returned a non-object payload.",
                status_code=response.status_code,
                outcome_unknown=False,
            )
        return data

    async def delete_instance(
        self, instance_id: str
    ) -> tuple[int, dict[str, object] | None]:
        quoted_id = quote(instance_id, safe="")
        response = await self._request(
            "DELETE",
            f"/api/v1/instances/{quoted_id}",
            allowed_statuses=frozenset({200, 202, 204, 404}),
        )
        if response.status_code == 202 and response.content:
            try:
                parsed = self._unwrap_data(response.json())
            except ValueError:
                return 202, None
            return 202, _as_dict(parsed)
        return response.status_code, None


class _RuncrateComposeOps(DinDComposeOps):
    """Remote Docker Compose operations over a Runcrate VM."""

    _SELF_BIND_LOG_DIRS = True
    _CP_FILE_TIMEOUT_SEC = 120
    _CP_DIR_TIMEOUT_SEC = 300
    _POLL_INTERVAL_SEC = 1
    _STATUS_POLL_FAILURE_LIMIT = 5

    def __init__(self, env: RuncrateEnvironment) -> None:
        self._env = env
        self._runcrate_env = env

    @override
    async def _compose_exec(
        self,
        subcommand: list[str],
        timeout_sec: int | None = None,
    ) -> ExecResult:
        return await self._runcrate_env._compose_exec(
            subcommand, timeout_sec=timeout_sec
        )

    @override
    async def _host_exec(
        self,
        command: str,
        timeout_sec: int | None = None,
    ) -> ExecResult:
        return await self._runcrate_env._ssh_exec(
            command, cwd="/", timeout_sec=timeout_sec
        )

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
        *,
        service: str | None = None,
    ) -> ExecResult:
        target_service = (
            service if service is not None and service else MAIN_SERVICE_NAME
        )
        if target_service != MAIN_SERVICE_NAME:
            result = await super().exec(
                command,
                cwd=cwd,
                env=env,
                timeout_sec=timeout_sec,
                user=user,
                service=target_service,
            )
            callback = self._runcrate_env._output_callback()
            if callback is not None:
                if result.stdout is not None and result.stdout:
                    await callback(result.stdout, "stdout")
                if result.stderr is not None and result.stderr:
                    await callback(result.stderr, "stderr")
            return result
        return await self._exec_main_detached(
            command,
            cwd=cwd,
            env=env,
            timeout_sec=timeout_sec,
            user=user,
        )

    async def _exec_main_detached(
        self,
        command: str,
        cwd: str | None,
        env: dict[str, str] | None,
        timeout_sec: int | None,
        user: str | int | None,
    ) -> ExecResult:
        token = uuid4().hex
        base_path = f"/tmp/runtime_exec_{token}"
        stdout_path = f"{base_path}.stdout"
        stderr_path = f"{base_path}.stderr"
        status_path = f"{base_path}.status"
        pid_path = f"{base_path}.pid"
        paths = " ".join(
            shlex.quote(path)
            for path in (stdout_path, stderr_path, status_path, pid_path)
        )
        wrapper = (
            f"rm -f {paths}; "
            f"(bash -lc {shlex.quote(command)} > {shlex.quote(stdout_path)} "
            f"2> {shlex.quote(stderr_path)}; "
            f"code=$?; printf '%s' \"$code\" > {shlex.quote(status_path)}) "
            f"& echo $! > {shlex.quote(pid_path)}"
        )

        user_flags: list[str] = ["-u", str(user)] if user is not None else []
        parts: list[str] = ["exec", "-T", "-d"]
        if cwd is not None and cwd:
            parts.extend(["-w", cwd])
        if env is not None and env:
            for key, value in env.items():
                parts.extend(["-e", f"{key}={value}"])
        parts.extend(user_flags)
        parts.extend([MAIN_SERVICE_NAME, "bash", "-lc", wrapper])

        start_result = await self._compose_exec(parts, timeout_sec=30)
        if start_result.return_code != 0:
            return start_result

        timed_out = False
        status_poll_failed = False
        status_poll_error: str | None = None
        consecutive_status_poll_failures = 0
        return_code = 1
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec if timeout_sec is not None else None
        while True:
            status_result = await self._compose_exec(
                [
                    "exec",
                    "-T",
                    *user_flags,
                    MAIN_SERVICE_NAME,
                    "sh",
                    "-c",
                    f"cat {shlex.quote(status_path)} 2>/dev/null || true",
                ],
                timeout_sec=10,
            )
            status_text = (status_result.stdout or "").strip()
            if status_text:
                consecutive_status_poll_failures = 0
                try:
                    return_code = int(status_text.splitlines()[-1])
                except ValueError:
                    return_code = 1
                break
            if status_result.return_code != 0:
                consecutive_status_poll_failures += 1
                status_poll_error = status_result.stderr or status_result.stdout
                if consecutive_status_poll_failures >= self._STATUS_POLL_FAILURE_LIMIT:
                    status_poll_failed = True
                    return_code = status_result.return_code
                    break
            else:
                consecutive_status_poll_failures = 0
            if deadline is not None and loop.time() >= deadline:
                timed_out = True
                await self._compose_exec(
                    [
                        "exec",
                        "-T",
                        *user_flags,
                        MAIN_SERVICE_NAME,
                        "sh",
                        "-c",
                        (
                            f"if [ -s {shlex.quote(pid_path)} ]; then "
                            f"kill -TERM $(cat {shlex.quote(pid_path)}) "
                            "2>/dev/null || true; fi"
                        ),
                    ],
                    timeout_sec=10,
                )
                return_code = 124
                break
            await asyncio.sleep(self._POLL_INTERVAL_SEC)

        stdout_text = await self._read_exec_output_file(
            stdout_path, user_flags=user_flags
        )
        stderr_text = await self._read_exec_output_file(
            stderr_path, user_flags=user_flags
        )
        await self._compose_exec(
            [
                "exec",
                "-T",
                *user_flags,
                MAIN_SERVICE_NAME,
                "sh",
                "-c",
                f"rm -f -- {paths}",
            ],
            timeout_sec=10,
        )

        if timed_out:
            timeout_message = f"Command timed out after {timeout_sec} seconds"
            stderr_text = (
                f"{stderr_text}\n{timeout_message}" if stderr_text else timeout_message
            )
        if status_poll_failed:
            failure_message = (
                "Main container appears to have stopped while waiting for detached "
                "exec status."
            )
            if status_poll_error is not None and status_poll_error:
                failure_message = (
                    f"{failure_message} Last status poll error: {status_poll_error}"
                )
            stderr_text = (
                f"{stderr_text}\n{failure_message}" if stderr_text else failure_message
            )

        callback = self._runcrate_env._output_callback()
        if callback is not None:
            if stdout_text:
                await callback(stdout_text, "stdout")
            if stderr_text:
                await callback(stderr_text, "stderr")
        return ExecResult(
            stdout=stdout_text or None,
            stderr=stderr_text or None,
            return_code=return_code,
        )

    async def _read_exec_output_file(
        self,
        path: str,
        *,
        user_flags: Sequence[str] = (),
    ) -> str:
        result = await self._compose_exec(
            [
                "exec",
                "-T",
                *user_flags,
                MAIN_SERVICE_NAME,
                "sh",
                "-c",
                f"cat {shlex.quote(path)} 2>/dev/null || true",
            ],
            timeout_sec=30,
        )
        return result.stdout or ""

    @override
    async def _stage_file_to_host(
        self, source_path: Path | str, host_path: str
    ) -> None:
        await self._runcrate_env._upload_file_to_host(source_path, host_path)

    @override
    async def _stage_dir_to_host(self, source_dir: Path | str, host_dir: str) -> None:
        await self._runcrate_env._upload_dir_to_host(source_dir, host_dir)

    @override
    async def _fetch_file_from_host(
        self, host_path: str, target_path: Path | str
    ) -> None:
        await self._runcrate_env._download_file_from_host(host_path, target_path)

    @override
    async def _fetch_dir_from_host(self, host_dir: str, target_dir: Path | str) -> None:
        await self._runcrate_env._download_dir_from_host(host_dir, target_dir)


class RuncrateOptions(EnvironmentOptions):
    """User-facing kwargs for RuncrateEnvironment."""

    api_base_url: str | None = Field(
        default=None,
        description=(
            "Runcrate REST API base URL; defaults to RUNCRATE_API_BASE_URL or "
            "https://www.runcrate.ai."
        ),
    )
    launch_mode: Literal["ephemeral", "attach"] = Field(
        default="ephemeral",
        description=(
            "Launch a fresh Runcrate VM ('ephemeral') or reuse an existing one ('attach')."
        ),
    )
    instance_id: str | None = Field(
        default=None,
        description="Existing Runcrate instance ID to reuse when launch_mode='attach'.",
    )
    instance_type_id: str | None = Field(
        default=None,
        description=(
            "Specific Runcrate instance type slug from GET /api/v1/instances/types."
        ),
    )
    gpu_type: str | None = Field(
        default=None,
        description=(
            "Runcrate GPU type (for example H100, A100_80G, RTX4090, MI355X, or CPU); "
            "defaults to the task's gpu_types."
        ),
    )
    region: str | None = Field(
        default=None,
        description="Optional Runcrate region filter; omitted when unset or 'global'.",
    )
    template: str = Field(
        default=_DEFAULT_TEMPLATE,
        min_length=1,
        description="Runcrate OS template slug for new instances.",
    )
    include_community: StrictBool = Field(
        default=False,
        description="Include community-tier hosts when selecting and launching an instance.",
    )
    include_spot: StrictBool = Field(
        default=False,
        description="Include spot capacity when selecting and launching an instance.",
    )
    eea_only: StrictBool = Field(
        default=False,
        description="Restrict launches to hosts in the European Economic Area.",
    )
    max_hourly_rate: float | None = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description="Optional maximum hourly rate in USD when selecting an instance type.",
    )
    max_runtime_minutes: int | None = Field(
        default=None,
        ge=1,
        description="Optional automatic termination limit in minutes.",
    )
    idle_shutdown_minutes: int | None = Field(
        default=None,
        ge=1,
        description="Optional automatic idle shutdown limit in minutes.",
    )
    ssh_key_id: str | None = Field(
        default=None,
        description="Existing Runcrate SSH key ID to attach to newly created VMs.",
    )
    ssh_key_path: str | Path | None = Field(
        default=None,
        description=(
            "Path to an existing SSH private key; if omitted in ephemeral mode, "
            "an ephemeral Ed25519 keypair is generated automatically."
        ),
    )
    ssh_public_key_path: str | Path | None = Field(
        default=None,
        description=(
            "Optional path to the OpenSSH public key matching ssh_key_path; "
            "defaults to '<ssh_key_path>.pub' or derives it from the private key."
        ),
    )
    ssh_user: str = Field(
        default=_DEFAULT_SSH_USER,
        min_length=1,
        description="SSH username on the Runcrate VM.",
    )
    bootstrap_docker: StrictBool = Field(
        default=True,
        description="Install Docker Engine and Docker Compose plugin on the VM if absent.",
    )
    http_timeout_sec: float = Field(
        default=_DEFAULT_HTTP_TIMEOUT_SEC,
        gt=0,
        allow_inf_nan=False,
        description="Timeout in seconds for Runcrate API HTTP requests.",
    )
    instance_ready_timeout_sec: int = Field(
        default=_DEFAULT_INSTANCE_READY_TIMEOUT_SEC,
        ge=1,
        description="Seconds to wait for the Runcrate VM to reach running status.",
    )
    status_poll_interval_sec: float = Field(
        default=_DEFAULT_STATUS_POLL_INTERVAL_SEC,
        ge=0.1,
        allow_inf_nan=False,
        description="Seconds between Runcrate instance status polls.",
    )
    ssh_connect_timeout_sec: int = Field(
        default=_DEFAULT_SSH_CONNECT_TIMEOUT_SEC,
        ge=1,
        description="Seconds to wait for SSH connectivity after the VM is running.",
    )
    docker_ready_timeout_sec: int = Field(
        default=_DEFAULT_DOCKER_READY_TIMEOUT_SEC,
        ge=1,
        description="Seconds to wait for the Docker daemon on the VM to be ready.",
    )
    compose_up_timeout_sec: int = Field(
        default=_DEFAULT_COMPOSE_UP_TIMEOUT_SEC,
        ge=1,
        description="Seconds to wait for docker compose up.",
    )
    strict_host_key_checking: Literal["accept-new", "yes", "no"] = Field(
        default="accept-new",
        description="OpenSSH StrictHostKeyChecking option.",
    )
    ssh_known_hosts_path: str | Path | None = Field(
        default=None,
        description="Path to the OpenSSH known_hosts file; defaults to a per-trial file.",
    )

    @field_validator(
        "max_runtime_minutes",
        "idle_shutdown_minutes",
        "instance_ready_timeout_sec",
        "ssh_connect_timeout_sec",
        "docker_ready_timeout_sec",
        "compose_up_timeout_sec",
        mode="before",
    )
    @classmethod
    def _validate_strict_int(cls, value: object, info: ValidationInfo) -> object:
        if value is not None and isinstance(value, bool):
            raise ValueError(f"Runcrate {info.field_name} must be an integer.")
        return value

    @field_validator(
        "max_hourly_rate",
        "http_timeout_sec",
        "status_poll_interval_sec",
        mode="before",
    )
    @classmethod
    def _validate_strict_float(cls, value: object, info: ValidationInfo) -> object:
        if value is not None:
            if isinstance(value, bool):
                raise ValueError(f"Runcrate {info.field_name} must be a number.")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"Runcrate {info.field_name} must be a finite number.")
        return value

    @field_validator(
        "instance_id",
        "instance_type_id",
        "gpu_type",
        "ssh_key_id",
        "template",
        "ssh_user",
        mode="before",
    )
    @classmethod
    def _validate_non_empty_string(cls, value: object, info: ValidationInfo) -> object:
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"Runcrate {info.field_name} must be a non-empty string.")
        return value.strip() if isinstance(value, str) else value

    @field_validator("api_base_url", mode="before")
    @classmethod
    def _validate_api_base_url(cls, value: object) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Runcrate api_base_url must be a non-empty URL.")
        cleaned = value.strip().rstrip("/")
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "Runcrate api_base_url must be an http:// or https:// URL with a host."
            )
        return cleaned

    @field_validator("ssh_known_hosts_path", mode="after")
    @classmethod
    def _validate_ssh_known_hosts_path(
        cls, value: str | Path | None
    ) -> str | Path | None:
        if value is not None:
            raw = str(value)
            if any(char in raw for char in ('"', "\n", "\r")):
                raise ValueError(
                    "Runcrate ssh_known_hosts_path cannot contain quotes or newlines."
                )
        return value

    @field_validator("ssh_user", mode="after")
    @classmethod
    def _validate_ssh_user_format(cls, value: str) -> str:
        if not _SSH_USER_PATTERN.fullmatch(value):
            raise ValueError(
                f"Runcrate ssh_user must be a valid SSH username (got {value!r})."
            )
        return value

    @model_validator(mode="after")
    def _validate_combinations(self) -> Self:
        if self.launch_mode == "attach" and self.instance_id is None:
            raise ValueError("Runcrate launch_mode='attach' requires instance_id.")
        if self.launch_mode == "ephemeral" and self.instance_id is not None:
            raise ValueError(
                "Runcrate instance_id is only supported when launch_mode='attach'."
            )
        if self.ssh_public_key_path is not None and self.ssh_key_path is None:
            raise ValueError(
                "Runcrate ssh_public_key_path requires ssh_key_path to be set."
            )
        return self


class RuncrateEnvironment(ComposeServiceOpsMixin, BaseEnvironment):
    """Runcrate cloud VM environment using remote Docker Compose as the task runtime."""

    options_model = RuncrateOptions

    @classmethod
    @override
    def preflight(cls, kwargs: dict[str, Any] | None = None) -> None:
        super().preflight(kwargs)
        api_key = os.environ.get("RUNCRATE_API_KEY")
        if api_key is None or not api_key.strip():
            raise SystemExit(
                "Runcrate requires RUNCRATE_API_KEY to be set. "
                "Please set this environment variable and try again."
            )
        if shutil.which("ssh") is None:
            raise SystemExit(
                "Runcrate requires the OpenSSH client (`ssh`) to be installed "
                "and on PATH."
            )

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths: TrialPaths,
        task_env_config: EnvironmentConfig,
        *,
        logger: logging.Logger | None = None,
        override_cpus: float | None = None,
        override_memory_mb: int | None = None,
        override_storage_mb: int | None = None,
        override_gpus: int | None = None,
        override_tpu: TpuSpec | None = None,
        cpu_enforcement_policy: ResourceMode = ResourceMode.AUTO,
        memory_enforcement_policy: ResourceMode = ResourceMode.AUTO,
        persistent_env: dict[str, str] | None = None,
        mounts: list[ServiceVolumeConfig] | None = None,
        network_policy: NetworkPolicy | None = None,
        phase_network_policies: Sequence[NetworkPolicy] | None = None,
        extra_docker_compose: Sequence[Path | str] | None = None,
        enable_ssh: bool = False,
        enable_environment_dir_upload: bool = True,
        auto_mounts: list[ServiceVolumeConfig] | None = None,
        auto_mounting: bool = False,
        **kwargs: Any,
    ) -> None:
        parsed_options = self.parse_options({"auto_mounting": auto_mounting, **kwargs})
        if not isinstance(parsed_options, RuncrateOptions):
            raise TypeError("Failed to parse RuncrateOptions.")
        self.options = parsed_options
        self._runcrate_options = parsed_options

        if (
            parsed_options.ssh_key_path is not None
            and not Path(parsed_options.ssh_key_path).expanduser().is_file()
        ):
            raise FileNotFoundError(
                f"Runcrate ssh_key_path not found: {parsed_options.ssh_key_path}"
            )
        if (
            parsed_options.ssh_public_key_path is not None
            and not Path(parsed_options.ssh_public_key_path).expanduser().is_file()
        ):
            raise FileNotFoundError(
                "Runcrate ssh_public_key_path not found: "
                f"{parsed_options.ssh_public_key_path}"
            )

        self.launch_mode: Literal["ephemeral", "attach"] = parsed_options.launch_mode
        self.instance_id: str | None = parsed_options.instance_id
        self.instance_type_id: str | None = parsed_options.instance_type_id
        self.gpu_type: str | None = parsed_options.gpu_type
        self.region: str | None = _normalize_region(parsed_options.region)
        self.template: str = parsed_options.template
        self.include_community: bool = parsed_options.include_community
        self.include_spot: bool = parsed_options.include_spot
        self.eea_only: bool = parsed_options.eea_only
        self.max_hourly_rate: float | None = parsed_options.max_hourly_rate
        self.max_runtime_minutes: int | None = parsed_options.max_runtime_minutes
        self.idle_shutdown_minutes: int | None = parsed_options.idle_shutdown_minutes
        self.ssh_key_id: str | None = parsed_options.ssh_key_id
        self.ssh_key_path: Path | None = (
            Path(parsed_options.ssh_key_path).expanduser()
            if parsed_options.ssh_key_path is not None
            else None
        )
        self.ssh_public_key_path: Path | None = (
            Path(parsed_options.ssh_public_key_path).expanduser()
            if parsed_options.ssh_public_key_path is not None
            else None
        )
        self.ssh_user: str = parsed_options.ssh_user
        self.bootstrap_docker: bool = parsed_options.bootstrap_docker
        self.http_timeout_sec: float = parsed_options.http_timeout_sec
        self.instance_ready_timeout_sec: int = parsed_options.instance_ready_timeout_sec
        self.status_poll_interval_sec: float = parsed_options.status_poll_interval_sec
        self.ssh_connect_timeout_sec: int = parsed_options.ssh_connect_timeout_sec
        self.docker_ready_timeout_sec: int = parsed_options.docker_ready_timeout_sec
        self.compose_up_timeout_sec: int = parsed_options.compose_up_timeout_sec
        self.strict_host_key_checking: Literal["accept-new", "yes", "no"] = (
            parsed_options.strict_host_key_checking
        )
        self.ssh_known_hosts_path: Path = (
            Path(parsed_options.ssh_known_hosts_path).expanduser()
            if parsed_options.ssh_known_hosts_path is not None
            else trial_paths.trial_dir / "runcrate_known_hosts"
        )
        self.ssh_known_hosts_path.parent.mkdir(parents=True, exist_ok=True)

        self._owns_instance = self.launch_mode == "ephemeral"
        self._client: _RuncrateClient | None = None
        self._host: str | None = None
        self._ssh_port: int = _DEFAULT_SSH_PORT
        self._ssh_ready = False
        self._instance_deleted = False
        self._docker_cmd = "docker"
        self._use_prebuilt = False
        self._use_rocm_compose = False
        self._has_compose_env_file = False
        self._compose_started = False
        self._resolved_gpu_type: str | None = None
        self._created_ephemeral_ssh_key_id: str | None = None
        self._ephemeral_ssh_key_path: Path | None = None
        self._resolved_task_env: dict[str, str] = {}
        self._compose_ops = _RuncrateComposeOps(self)

        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            logger=logger,
            override_cpus=override_cpus,
            override_memory_mb=override_memory_mb,
            override_storage_mb=override_storage_mb,
            override_gpus=override_gpus,
            override_tpu=override_tpu,
            cpu_enforcement_policy=cpu_enforcement_policy,
            memory_enforcement_policy=memory_enforcement_policy,
            persistent_env=persistent_env,
            mounts=mounts,
            network_policy=network_policy,
            phase_network_policies=phase_network_policies,
            extra_docker_compose=extra_docker_compose,
            enable_ssh=enable_ssh,
            enable_environment_dir_upload=enable_environment_dir_upload,
            auto_mounts=auto_mounts,
            auto_mounting=auto_mounting,
        )

        if self.task_env_config.env:
            self._resolved_task_env = resolve_env_vars(self.task_env_config.env)

    @staticmethod
    @override
    def type() -> str:
        return "runcrate"

    @property
    @override
    def _uses_compose(self) -> bool:
        return True

    @classmethod
    @override
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        return EnvironmentResourceCapabilities(cpu_limit=True, memory_limit=True)

    @property
    @override
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(
            gpus=True,
            disable_internet=True,
            docker_compose=True,
        )

    @property
    def _environment_docker_compose_path(self) -> Path:
        return self.environment_dir / "docker-compose.yaml"

    def _has_user_compose_files(self) -> bool:
        return self._environment_docker_compose_path.exists() or bool(
            self.extra_docker_compose_paths
        )

    @override
    def _validate_definition(self) -> None:
        require_agent_environment_definition(
            self.environment_dir,
            docker_image=self.task_env_config.docker_image,
            extra_docker_compose_paths=self.extra_docker_compose_paths,
        )
        if self.launch_mode == "ephemeral":
            self._resolve_candidate_gpu_types()

    def _resolve_candidate_gpu_types(self) -> list[str]:
        """Validate GPU count and normalize candidate Runcrate GPU types."""
        gpu_count = self._effective_gpus
        if gpu_count < 0:
            raise ValueError(f"Runcrate gpu count cannot be negative: {gpu_count}.")
        if gpu_count > 0 and gpu_count not in _ALLOWED_GPU_COUNTS:
            raise ValueError(
                f"Runcrate does not support {gpu_count} GPUs per VM. "
                f"Supported non-zero GPU counts: {sorted(_ALLOWED_GPU_COUNTS)}."
            )

        supported = ", ".join(_CANONICAL_GPU_TYPES)
        if gpu_count == 0:
            if self.gpu_type is not None:
                normalized = _normalize_gpu_type(self.gpu_type, exact_canonical=True)
                if normalized is None:
                    raise ValueError(
                        f"Unsupported Runcrate GPU type {self.gpu_type!r}. "
                        f"Supported types: {supported}."
                    )
                if normalized != "CPU":
                    raise ValueError(
                        f"Runcrate gpu_type={self.gpu_type!r} requires a non-zero GPU "
                        "count; set [environment].gpus or override_gpus, or use 'CPU'."
                    )
            return ["CPU"]

        if self.gpu_type is not None:
            normalized = _normalize_gpu_type(self.gpu_type, exact_canonical=True)
            if normalized is None or normalized == "CPU":
                raise ValueError(
                    f"Unsupported Runcrate GPU type {self.gpu_type!r} for a "
                    f"{gpu_count}-GPU task. Supported types: {supported}."
                )
            return [normalized]

        if self.instance_type_id is not None:
            return []

        requested = self.task_env_config.gpu_types or []
        if not requested:
            return []

        candidates: list[str] = []
        for spelling in requested:
            normalized = _normalize_gpu_type(spelling)
            if (
                normalized is not None
                and normalized != "CPU"
                and normalized not in candidates
            ):
                candidates.append(normalized)
        if not candidates:
            raise ValueError(
                f"Runcrate supports none of the task's gpu_types {requested}. "
                f"Supported types: {supported}."
            )
        return candidates

    def _resolved_api_base_url(self) -> str:
        if self._runcrate_options.api_base_url is not None:
            return self._runcrate_options.api_base_url
        env_url = os.environ.get("RUNCRATE_API_BASE_URL")
        if env_url is not None and env_url.strip():
            cleaned = env_url.strip().rstrip("/")
            parsed = urlparse(cleaned)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(
                    "RUNCRATE_API_BASE_URL must be an http:// or https:// URL with a host."
                )
            return cleaned
        return _DEFAULT_API_BASE_URL

    def _api_client(self) -> _RuncrateClient:
        if self._client is None:
            api_key = os.environ.get("RUNCRATE_API_KEY")
            if api_key is None or not api_key.strip():
                raise RuntimeError(
                    "RUNCRATE_API_KEY environment variable is required for Runcrate."
                )
            self._client = _RuncrateClient(
                api_key=api_key.strip(),
                base_url=self._resolved_api_base_url(),
                timeout_sec=self.http_timeout_sec,
                logger=self.logger,
            )
        return self._client

    def _resource_floors(self) -> tuple[int | None, int | None, int | None]:
        min_cpus = (
            math.ceil(self._effective_cpus)
            if self._effective_cpus is not None
            else None
        )
        min_memory_gb = (
            math.ceil(self._effective_memory_mb / 1024)
            if self._effective_memory_mb is not None
            else None
        )
        min_storage_gb = (
            math.ceil(self._effective_storage_mb / 1024)
            if self._effective_storage_mb is not None
            else None
        )
        return min_cpus, min_memory_gb, min_storage_gb

    async def _select_offer(self) -> _RuncrateOffer:
        client = self._api_client()
        requested_gpus = self._effective_gpus
        min_cpus, min_memory_gb, min_storage_gb = self._resource_floors()
        query_gpu_count = requested_gpus if requested_gpus > 0 else None

        if self.instance_type_id is not None:
            offers = await client.list_instance_types(
                region=self.region,
                include_community=self.include_community,
                include_spot=self.include_spot,
            )
            matched: _RuncrateOffer | None = None
            for raw in offers:
                parsed = _parse_offer(raw)
                if parsed is not None and parsed.id == self.instance_type_id:
                    matched = parsed
                    break
            if matched is None:
                raise RuntimeError(
                    f"Runcrate instance_type_id {self.instance_type_id!r} was not found "
                    "in GET /api/v1/instances/types."
                )
            if not _is_direct_ssh_ondemand_vm(matched):
                raise ValueError(
                    f"Runcrate instance_type_id {self.instance_type_id!r} is not a "
                    "direct-SSH on-demand VM (requires deployment_type='vm', "
                    "term_only=false, port_mapped=false)."
                )
            if self.gpu_type is not None:
                expected_gpu = _normalize_gpu_type(self.gpu_type, exact_canonical=True)
                if (
                    expected_gpu is None
                    or matched.gpu_type.lower() != expected_gpu.lower()
                ):
                    raise ValueError(
                        f"Runcrate instance_type_id {self.instance_type_id!r} provides "
                        f"gpu_type={matched.gpu_type!r}, which does not match "
                        f"gpu_type={self.gpu_type!r}."
                    )
            if requested_gpus > 0 and matched.gpu_count < requested_gpus:
                raise ValueError(
                    f"Runcrate instance_type_id {self.instance_type_id!r} provides "
                    f"{matched.gpu_count} GPUs, fewer than requested ({requested_gpus})."
                )
            if not _offer_meets_resources(
                matched,
                min_cpus=min_cpus,
                min_memory_gb=min_memory_gb,
                min_storage_gb=min_storage_gb,
                max_hourly_rate=self.max_hourly_rate,
            ):
                raise ValueError(
                    f"Runcrate instance_type_id {self.instance_type_id!r} does not meet "
                    "the task's CPU, memory, storage, or max_hourly_rate requirements."
                )
            return matched

        candidates = self._resolve_candidate_gpu_types()
        if not candidates:
            offers = await client.list_instance_types(
                gpu_count=query_gpu_count,
                region=self.region,
                include_community=self.include_community,
                include_spot=self.include_spot,
            )
            selected = _select_cheapest_offer(
                offers,
                requested_gpus=requested_gpus,
                min_cpus=min_cpus,
                min_memory_gb=min_memory_gb,
                min_storage_gb=min_storage_gb,
                max_hourly_rate=self.max_hourly_rate,
            )
            if selected is not None:
                return selected
            raise RuntimeError(
                "No direct-SSH on-demand Runcrate VM offer matched the task "
                f"requirements (gpus={requested_gpus}, min_cpus={min_cpus}, "
                f"min_memory_gb={min_memory_gb}, min_storage_gb={min_storage_gb}, "
                f"region={self.region!r})."
            )

        for candidate_gpu_type in candidates:
            offers = await client.list_instance_types(
                gpu_type=candidate_gpu_type,
                gpu_count=query_gpu_count,
                region=self.region,
                include_community=self.include_community,
                include_spot=self.include_spot,
            )
            selected = _select_cheapest_offer(
                offers,
                requested_gpus=requested_gpus,
                expected_gpu_type=candidate_gpu_type,
                min_cpus=min_cpus,
                min_memory_gb=min_memory_gb,
                min_storage_gb=min_storage_gb,
                max_hourly_rate=self.max_hourly_rate,
            )
            if selected is not None:
                return selected

        raise RuntimeError(
            "No direct-SSH on-demand Runcrate VM offer matched "
            f"gpu_types={candidates}, gpus={requested_gpus}, min_cpus={min_cpus}, "
            f"min_memory_gb={min_memory_gb}, min_storage_gb={min_storage_gb}, "
            f"region={self.region!r}."
        )

    async def _ensure_ssh_key_id(self, launch_nonce: str) -> str:
        if self.ssh_key_id is not None:
            return self.ssh_key_id

        client = self._api_client()
        if self.ssh_key_path is not None:
            public_key = _load_public_key_for_private_key(
                self.ssh_key_path,
                self.ssh_public_key_path,
            )
            key_id, _created = await client.create_ssh_key(
                name=_ssh_key_name(self.session_id, launch_nonce),
                public_key=public_key,
            )
            # Never delete a user-supplied SSH key on teardown.
            return key_id

        ephemeral_path = self.trial_paths.trial_dir / "runcrate_id_ed25519"
        public_key = _generate_ephemeral_ed25519_keypair(ephemeral_path)
        self._ephemeral_ssh_key_path = ephemeral_path
        self.ssh_key_path = ephemeral_path
        key_id, created = await client.create_ssh_key(
            name=_ssh_key_name(self.session_id, launch_nonce),
            public_key=public_key,
        )
        if created:
            self._created_ephemeral_ssh_key_id = key_id
        return key_id

    def _create_instance_payload(
        self,
        *,
        name: str,
        offer: _RuncrateOffer,
        ssh_key_id: str,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": name,
            "instance_type_id": offer.id,
            "ssh_key_id": ssh_key_id,
            "expected_hourly_rate": offer.hourly_rate,
            "template": self.template,
        }
        if self.region is not None:
            payload["region"] = self.region
        if self.include_community:
            payload["include_community"] = True
        if self.include_spot:
            payload["include_spot"] = True
        if self.eea_only:
            payload["eea_only"] = True
        if self.max_runtime_minutes is not None:
            payload["max_runtime_minutes"] = self.max_runtime_minutes
        if self.idle_shutdown_minutes is not None:
            payload["idle_shutdown_minutes"] = self.idle_shutdown_minutes
        return payload

    async def _launch_instance(self) -> str:
        launch_nonce = uuid4().hex[:8]
        offer = await self._select_offer()
        self._resolved_gpu_type = offer.gpu_type
        ssh_key_id = await self._ensure_ssh_key_id(launch_nonce)
        name = _instance_name(self.environment_name, self.session_id, launch_nonce)
        payload = self._create_instance_payload(
            name=name,
            offer=offer,
            ssh_key_id=ssh_key_id,
        )
        self.logger.debug(
            f"Launching Runcrate VM {name} using instance_type_id={offer.id} "
            f"({offer.gpu_count}x {offer.gpu_type}, ${offer.hourly_rate:.4f}/hr)"
        )
        instance = await self._api_client().create_instance(payload)
        instance_id = _as_str(instance.get("id"))
        if instance_id is None:
            raise RuntimeError("Runcrate instance launch returned no instance ID.")
        if (gpu_type := _as_str(instance.get("gpu_type"))) is not None:
            self._resolved_gpu_type = gpu_type
        self.logger.debug(f"Launched Runcrate instance {instance_id}")
        return instance_id

    async def _wait_for_instance_ready(self) -> None:
        if self.instance_id is None:
            raise RuntimeError("Runcrate instance_id is not set.")

        client = self._api_client()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.instance_ready_timeout_sec
        last_status = "unknown"

        while True:
            status_payload = await client.get_instance_status(self.instance_id)
            status = (_as_str(status_payload.get("status")) or "").lower()
            if status:
                last_status = status

            if status in _TERMINAL_FAILURE_STATUSES:
                raise RuntimeError(
                    f"Runcrate instance {self.instance_id} entered terminal failure "
                    f"status {status!r}."
                )

            if status in _RUNNING_STATUSES:
                details = await client.get_instance(self.instance_id)
                detail_status = (_as_str(details.get("status")) or "").lower()
                if detail_status in _TERMINAL_FAILURE_STATUSES:
                    raise RuntimeError(
                        f"Runcrate instance {self.instance_id} entered terminal failure "
                        f"status {detail_status!r}."
                    )
                if (gpu_type := _as_str(details.get("gpu_type"))) is not None:
                    self._resolved_gpu_type = gpu_type
                elif self._resolved_gpu_type is None and self.gpu_type is not None:
                    self._resolved_gpu_type = (
                        _normalize_gpu_type(self.gpu_type, exact_canonical=True)
                        or self.gpu_type
                    )
                host = (
                    _as_str(details.get("ssh_host"))
                    or _as_str(details.get("ip"))
                    or _as_str(status_payload.get("ip"))
                )
                if host is not None:
                    self._host = _validate_ssh_host(host)
                    port = _as_int(details.get("ssh_port"))
                    self._ssh_port = (
                        port
                        if port is not None and 1 <= port <= 65535
                        else _DEFAULT_SSH_PORT
                    )
                    self.logger.debug(
                        f"Runcrate instance {self.instance_id} is running at "
                        f"{self._host}:{self._ssh_port}"
                    )
                    return

            remaining = deadline - loop.time()
            if remaining <= 0:
                raise RuntimeError(
                    f"Runcrate instance {self.instance_id} did not become ready within "
                    f"{self.instance_ready_timeout_sec}s (last status: {last_status!r})."
                )
            await asyncio.sleep(min(self.status_poll_interval_sec, remaining))

    def _sudo_prefix(self) -> str:
        return "" if self.ssh_user == "root" else "sudo "

    def _ssh_base_cmd(self, *, stdin_null: bool = False) -> list[str]:
        if self._host is None:
            raise RuntimeError("Runcrate SSH host is not resolved yet.")
        known_hosts = str(self.ssh_known_hosts_path)
        if any(char in known_hosts for char in ('"', "\n", "\r")):
            raise ValueError(
                "Runcrate ssh_known_hosts_path cannot contain quotes or newlines."
            )
        known_hosts_opt = (
            f'UserKnownHostsFile="{known_hosts}"'
            if any(char.isspace() for char in known_hosts)
            else f"UserKnownHostsFile={known_hosts}"
        )
        cmd = [
            "ssh",
            "-p",
            str(self._ssh_port),
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={min(30, max(1, self.ssh_connect_timeout_sec))}",
            "-o",
            f"StrictHostKeyChecking={self.strict_host_key_checking}",
            "-o",
            known_hosts_opt,
        ]
        if stdin_null:
            cmd.append("-n")
        if self.ssh_key_path is not None:
            cmd.extend(["-i", str(self.ssh_key_path), "-o", "IdentitiesOnly=yes"])
        cmd.extend(["-l", self.ssh_user, "--", self._host])
        return cmd

    @staticmethod
    async def _collect_process(
        process: asyncio.subprocess.Process,
        *,
        timeout_sec: int | None,
        stdin: bytes | None = None,
    ) -> tuple[bytes, bytes, int]:
        try:
            if timeout_sec is None:
                stdout, stderr = await process.communicate(stdin)
            else:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(stdin),
                    timeout=timeout_sec,
                )
        except TimeoutError:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), timeout=5)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                    await process.wait()
            return b"", f"Command timed out after {timeout_sec} seconds".encode(), 124
        return stdout or b"", stderr or b"", process.returncode or 0

    async def _ssh_raw(
        self,
        command: str,
        *,
        stdin: bytes | None = None,
        timeout_sec: int | None = None,
    ) -> tuple[bytes, bytes, int]:
        process = await asyncio.create_subprocess_exec(
            *self._ssh_base_cmd(stdin_null=stdin is None),
            command,
            stdin=asyncio.subprocess.PIPE if stdin is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        return await self._collect_process(
            process,
            timeout_sec=timeout_sec,
            stdin=stdin,
        )

    async def _ssh_exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        script = command
        if cwd is not None and cwd:
            script = f"cd {shlex.quote(cwd)} && {script}"
        assignments = _validate_env_vars(env) if env is not None and env else []
        if user is not None:
            inner_argv = (
                ["env", "--", *assignments, "bash", "-lc", script]
                if assignments
                else ["bash", "-lc", script]
            )
            remote_command = shlex.join(["sudo", "-n", "-u", str(user), *inner_argv])
        elif assignments:
            remote_command = shlex.join(
                ["env", "--", *assignments, "bash", "-lc", script]
            )
        else:
            remote_command = f"bash -lc {shlex.quote(script)}"

        stdout, stderr, return_code = await self._ssh_raw(
            remote_command,
            timeout_sec=timeout_sec,
        )
        stdout_text = stdout.decode(errors="replace") if stdout else None
        stderr_text = stderr.decode(errors="replace") if stderr else None
        return ExecResult(
            stdout=stdout_text,
            stderr=stderr_text,
            return_code=return_code,
        )

    async def _wait_for_ssh(self) -> None:
        self.logger.debug(f"Waiting for SSH on Runcrate instance {self.instance_id}")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.ssh_connect_timeout_sec
        last_error = ""
        while True:
            remaining = deadline - loop.time()
            probe_timeout = max(1, min(10, math.ceil(remaining)))
            result = await self._ssh_exec("true", timeout_sec=probe_timeout)
            if result.return_code == 0:
                self._ssh_ready = True
                return
            last_error = result.stderr or result.stdout or ""
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(5.0, remaining))
        raise RuntimeError(
            f"SSH did not become ready on Runcrate instance {self.instance_id}. "
            f"Last error: {last_error}"
        )

    async def _wait_for_cloud_init(self) -> None:
        sudo = self._sudo_prefix()
        result = await self._ssh_exec(
            f"command -v cloud-init >/dev/null 2>&1 && "
            f"{sudo}cloud-init status --wait || true",
            timeout_sec=300,
        )
        if result.return_code != 0:
            self.logger.debug(
                f"cloud-init wait returned {result.return_code}: "
                f"{result.stdout} {result.stderr}"
            )

    async def _bootstrap_docker(self) -> None:
        if not self.bootstrap_docker:
            return

        install_script = r"""
set -e
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  SUDO="sudo"
fi
if ! command -v docker >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    $SUDO apt-get update
    $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y ca-certificates curl
    $SUDO install -m 0755 -d /etc/apt/keyrings
    $SUDO rm -f /etc/apt/keyrings/docker.asc
    $SUDO curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    $SUDO chmod a+r /etc/apt/keyrings/docker.asc
    . /etc/os-release
    codename="${UBUNTU_CODENAME:-$VERSION_CODENAME}"
    printf 'Types: deb\nURIs: https://download.docker.com/linux/ubuntu\nSuites: %s\nComponents: stable\nArchitectures: %s\nSigned-By: /etc/apt/keyrings/docker.asc\n' "$codename" "$(dpkg --print-architecture)" | $SUDO tee /etc/apt/sources.list.d/docker.sources >/dev/null
    $SUDO apt-get update
    $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  elif command -v dnf >/dev/null 2>&1; then
    $SUDO dnf install -y docker docker-compose-plugin
  elif command -v yum >/dev/null 2>&1; then
    $SUDO yum install -y docker
  else
    echo "No supported package manager found for Docker bootstrap." >&2
    exit 1
  fi
fi
$SUDO systemctl enable --now docker >/dev/null 2>&1 || $SUDO service docker start >/dev/null 2>&1 || true
docker compose version >/dev/null 2>&1 || $SUDO docker compose version >/dev/null 2>&1
"""
        result = await self._ssh_exec(install_script, timeout_sec=600)
        if result.return_code != 0:
            raise RuntimeError(
                f"Failed to bootstrap Docker on Runcrate instance {self.instance_id}: "
                f"{result.stdout} {result.stderr}"
            )

    async def _ensure_docker_ready(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.docker_ready_timeout_sec
        last_output = ""
        while True:
            remaining = deadline - loop.time()
            probe_timeout = max(1, min(15, math.ceil(remaining)))
            result = await self._ssh_exec("docker info", timeout_sec=probe_timeout)
            if result.return_code == 0:
                self._docker_cmd = "docker"
                return
            last_output = (result.stdout or "") + (result.stderr or "")
            if self.ssh_user != "root":
                remaining = deadline - loop.time()
                if remaining <= 0:
                    break
                probe_timeout = max(1, min(15, math.ceil(remaining)))
                result = await self._ssh_exec(
                    "sudo docker info", timeout_sec=probe_timeout
                )
                if result.return_code == 0:
                    self._docker_cmd = "sudo docker"
                    return
                last_output = (result.stdout or "") + (result.stderr or "")
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(3.0, remaining))
        raise RuntimeError(
            f"Docker did not become ready on Runcrate instance {self.instance_id}. "
            f"Last output: {last_output}"
        )

    def _docker_parts(self, env_vars: dict[str, str] | None = None) -> list[str]:
        if self._docker_cmd == "sudo docker":
            parts = ["sudo", "env", "--"]
            if env_vars is not None and env_vars:
                parts.extend(_validate_env_vars(env_vars))
            parts.append("docker")
            return parts
        return ["docker"]

    def _resolve_volumes(self) -> list[ServiceVolumeConfig]:
        return [
            self_bind_mount(mount) if mount.get("type") == "bind" else mount
            for mount in self._mounts
        ]

    def _compose_infra_env_vars(self) -> dict[str, str]:
        volumes = self._resolve_volumes()
        memory_mb = self._effective_memory_mb
        env_vars = ComposeInfraEnvVars(
            main_image_name=_sanitize_docker_image_name(f"hb__{self.environment_name}"),
            context_dir=self._environment_dir_vm,
            prebuilt_image_name=(
                self.task_env_config.docker_image if self._use_prebuilt else None
            ),
            cpus=self._effective_cpus,
            memory=f"{memory_mb}M" if memory_mb is not None and memory_mb > 0 else None,
        ).to_env_dict()
        env_vars.update(legacy_log_mount_env_vars(volumes, host_value="target"))
        return env_vars

    def _compose_env_vars(self) -> dict[str, str]:
        user_env: dict[str, str] = {}
        if self._resolved_task_env:
            user_env.update(self._resolved_task_env)
        if self._persistent_env:
            user_env.update(self._persistent_env)
        return merge_compose_env(
            user_env=user_env,
            infra_env=self._compose_infra_env_vars(),
            logger=self.logger,
        )

    def _extra_compose_target_paths(self) -> list[str]:
        return [
            f"{self._compose_dir_vm}/docker-compose-extra-{index}.yaml"
            for index, _ in enumerate(self.extra_docker_compose_paths)
        ]

    def _user_and_base_compose_files(self) -> list[str]:
        files: list[str] = []
        if self._use_prebuilt:
            files.append(f"{self._compose_dir_vm}/docker-compose-prebuilt.yaml")
        elif (self.environment_dir / "Dockerfile").is_file():
            files.append(f"{self._compose_dir_vm}/docker-compose-build.yaml")
        if self._environment_docker_compose_path.exists():
            files.append(f"{self._environment_dir_vm}/docker-compose.yaml")
        files.extend(self._extra_compose_target_paths())
        return files

    def _compose_file_flags(self, *, files: Sequence[str] | None = None) -> list[str]:
        if files is None:
            resolved_files = [
                f"{self._compose_dir_vm}/{RESOURCES_COMPOSE_NAME}",
                *self._user_and_base_compose_files(),
                f"{self._compose_dir_vm}/{ENV_COMPOSE_NAME}",
                f"{self._compose_dir_vm}/{_MOUNTS_COMPOSE_NAME}",
            ]
            if self._use_rocm_compose:
                resolved_files.append(f"{self._compose_dir_vm}/{_ROCM_COMPOSE_NAME}")
            if self._network_disabled:
                resolved_files.append(
                    f"{self._compose_dir_vm}/docker-compose-no-network.yaml"
                )
        else:
            resolved_files = list(files)

        flags: list[str] = []
        for path in resolved_files:
            flags.extend(["-f", path])
        return flags

    @property
    def _compose_project_name(self) -> str:
        return _sanitize_docker_compose_project_name(self.session_id)

    @property
    def _session_dir_vm(self) -> str:
        return f"{_HARBOR_ROOT_VM}/{self._compose_project_name}"

    @property
    def _compose_dir_vm(self) -> str:
        return f"{self._session_dir_vm}/{_COMPOSE_DIR_NAME}"

    @property
    def _environment_dir_vm(self) -> str:
        return f"{self._session_dir_vm}/{_ENVIRONMENT_DIR_NAME}"

    @property
    def _compose_env_file_vm(self) -> str:
        return f"{self._compose_dir_vm}/{_COMPOSE_ENV_FILE_NAME}"

    def _compose_cmd(
        self,
        subcommand: list[str],
        *,
        env_vars_for_sudo: dict[str, str] | None = None,
        compose_files: Sequence[str] | None = None,
    ) -> str:
        env_file_flags = (
            ["--env-file", self._compose_env_file_vm]
            if self._has_compose_env_file
            else []
        )
        parts = [
            *self._docker_parts(env_vars_for_sudo),
            "compose",
            "-p",
            self._compose_project_name,
            "--project-directory",
            self._environment_dir_vm,
            *env_file_flags,
            *self._compose_file_flags(files=compose_files),
            *subcommand,
        ]
        return shlex.join(parts)

    async def _compose_exec(
        self,
        subcommand: list[str],
        timeout_sec: int | None = None,
        *,
        compose_files: Sequence[str] | None = None,
    ) -> ExecResult:
        # Only Harbor infra vars enter the host docker compose process environment;
        # task/persistent vars are staged strictly in the VM --env-file.
        infra_env = self._compose_infra_env_vars()
        if self._docker_cmd == "sudo docker":
            return await self._ssh_exec(
                self._compose_cmd(
                    subcommand,
                    env_vars_for_sudo=infra_env,
                    compose_files=compose_files,
                ),
                cwd="/",
                timeout_sec=timeout_sec,
            )
        return await self._ssh_exec(
            self._compose_cmd(subcommand, compose_files=compose_files),
            cwd="/",
            env=infra_env,
            timeout_sec=timeout_sec,
        )

    @staticmethod
    def _main_service_declares_gpu(
        compose_json: dict[str, object], *, amd: bool
    ) -> bool:
        services = _as_dict(compose_json.get("services"))
        if services is None:
            return False
        main = _as_dict(services.get(MAIN_SERVICE_NAME))
        if main is None:
            return False
        if main.get("gpus"):
            return True

        if amd:
            raw_devices = main.get("devices")
            if isinstance(raw_devices, list):
                for entry in raw_devices:
                    if isinstance(entry, str) and (
                        entry in {"/dev/kfd", "/dev/dri"}
                        or entry.startswith(("/dev/kfd:", "/dev/dri:"))
                    ):
                        return True
                    entry_dict = _as_dict(entry)
                    if entry_dict is not None:
                        source = _as_str(entry_dict.get("source"))
                        target = _as_str(entry_dict.get("target"))
                        if source in {"/dev/kfd", "/dev/dri"} or target in {
                            "/dev/kfd",
                            "/dev/dri",
                        }:
                            return True
            return False

        deploy = _as_dict(main.get("deploy"))
        resources = _as_dict(deploy.get("resources")) if deploy is not None else None
        reservations = (
            _as_dict(resources.get("reservations")) if resources is not None else None
        )
        devices = (
            _as_dict_list(reservations.get("devices"))
            if reservations is not None
            else []
        )
        for device in devices:
            capabilities = device.get("capabilities")
            if not isinstance(capabilities, list):
                continue
            for capability in capabilities:
                if isinstance(capability, str) and (
                    capability == "gpu" or capability.startswith("nvidia-")
                ):
                    return True
        return False

    async def _user_compose_declares_gpu(self, *, amd: bool) -> bool:
        if not self._has_user_compose_files():
            return False
        config_output = f"{self._compose_dir_vm}/resolved-compose-config.json"
        config_result = await self._compose_exec(
            ["config", "--format", "json", "--output", config_output],
            timeout_sec=60,
            compose_files=self._user_and_base_compose_files(),
        )
        sudo = self._sudo_prefix()
        quoted_out = shlex.quote(config_output)
        if config_result.return_code != 0:
            self.logger.debug(
                "Could not inspect user compose GPU configuration: "
                f"{config_result.stdout} {config_result.stderr}"
            )
            await self._ssh_exec(
                f"{sudo}rm -f -- {quoted_out}",
                cwd="/",
                timeout_sec=15,
            )
            return False
        read_result = await self._ssh_exec(
            f"{sudo}cat -- {quoted_out}; status=$?; {sudo}rm -f -- {quoted_out}; exit $status",
            cwd="/",
            timeout_sec=30,
        )
        if (
            read_result.return_code != 0
            or read_result.stdout is None
            or not read_result.stdout
        ):
            return False
        try:
            parsed = _as_dict(json.loads(read_result.stdout))
        except ValueError:
            return False
        if parsed is None:
            return False
        return self._main_service_declares_gpu(parsed, amd=amd)

    async def _stage_resources_and_gpu_compose_files(self) -> None:
        requested_gpus = self._effective_gpus
        nvidia_gpus: int | None = None
        self._use_rocm_compose = False

        if requested_gpus > 0:
            is_amd = _is_amd_gpu_type(self._resolved_gpu_type)
            user_declared = await self._user_compose_declares_gpu(amd=is_amd)
            if not user_declared:
                if is_amd:
                    self._use_rocm_compose = True
                else:
                    nvidia_gpus = requested_gpus

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            resources_path = temp_root / RESOURCES_COMPOSE_NAME
            write_resources_compose_file(
                resources_path,
                cpu_request=self._resource_request_value(
                    "cpu", auto_mode=ResourceMode.LIMIT
                ),
                cpu_limit=self._resource_limit_value(
                    "cpu", auto_mode=ResourceMode.LIMIT
                ),
                memory_request_mb=self._resource_request_value(
                    "memory", auto_mode=ResourceMode.LIMIT
                ),
                memory_limit_mb=self._resource_limit_value(
                    "memory", auto_mode=ResourceMode.LIMIT
                ),
                gpus=nvidia_gpus,
            )
            await self._upload_file_to_host(
                resources_path,
                f"{self._compose_dir_vm}/{RESOURCES_COMPOSE_NAME}",
            )
            if self._use_rocm_compose:
                rocm_path = temp_root / _ROCM_COMPOSE_NAME
                _write_rocm_compose_file(rocm_path)
                await self._upload_file_to_host(
                    rocm_path,
                    f"{self._compose_dir_vm}/{_ROCM_COMPOSE_NAME}",
                )

    async def _stage_compose_env_file(self) -> None:
        rendered = render_compose_env_file(self._compose_env_vars())
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = Path(temp_dir) / _COMPOSE_ENV_FILE_NAME
            local_path.touch(mode=0o600, exist_ok=True)
            local_path.chmod(0o600)
            local_path.write_text(rendered, encoding="utf-8")
            local_path.chmod(0o600)
            await self._upload_file_to_host(local_path, self._compose_env_file_vm)
        self._has_compose_env_file = True

    async def _stage_mounts_compose_file(
        self,
        volumes: list[ServiceVolumeConfig],
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = Path(temp_dir) / _MOUNTS_COMPOSE_NAME
            write_mounts_compose_file(local_path, volumes)
            await self._upload_file_to_host(
                local_path,
                f"{self._compose_dir_vm}/{_MOUNTS_COMPOSE_NAME}",
            )

    async def _stage_extra_compose_files(self) -> None:
        for source, target in zip(
            self.extra_docker_compose_paths,
            self._extra_compose_target_paths(),
            strict=True,
        ):
            await self._upload_file_to_host(source, target)

    async def _start_compose(self, force_build: bool) -> None:
        await self._ensure_docker_ready()
        sudo = self._sudo_prefix()
        session_dir = self._session_dir_vm
        chown_part = (
            ""
            if self.ssh_user == "root"
            else f" && {sudo}chown -R {shlex.quote(self.ssh_user)}: {shlex.quote(session_dir)}"
        )
        stage_result = await self._ssh_exec(
            f"{sudo}mkdir -p -- {shlex.quote(_HARBOR_ROOT_VM)} "
            f"&& {sudo}rm -rf -- {shlex.quote(session_dir)} "
            f"&& {sudo}mkdir -p -- "
            f"{shlex.quote(self._compose_dir_vm)} "
            f"{shlex.quote(self._environment_dir_vm)} "
            f"&& {sudo}chmod 700 -- {shlex.quote(self._compose_dir_vm)}"
            f"{chown_part}",
            cwd="/",
            timeout_sec=30,
        )
        if stage_result.return_code != 0:
            raise RuntimeError(
                "Failed to prepare Runcrate staging directories: "
                f"{stage_result.stdout} {stage_result.stderr}"
            )

        for path in (
            COMPOSE_BUILD_PATH,
            COMPOSE_PREBUILT_PATH,
            COMPOSE_NO_NETWORK_PATH,
        ):
            await self._upload_file_to_host(path, f"{self._compose_dir_vm}/{path.name}")

        self._use_prebuilt = should_use_prebuilt_docker_image(
            self.environment_dir,
            docker_image=self.task_env_config.docker_image,
            force_build=force_build,
        )

        await self._upload_dir_to_host(self.environment_dir, self._environment_dir_vm)
        await self._stage_extra_compose_files()
        await self._stage_compose_env_file()
        await self._stage_resources_and_gpu_compose_files()
        await self._compose_ops._stage_env_compose_file(self._compose_dir_vm)

        volumes = self._resolve_volumes()
        await self._stage_mounts_compose_file(volumes)

        bind_sources = [
            volume["source"] for volume in volumes if volume["type"] == "bind"
        ]
        if bind_sources:
            quoted = " ".join(shlex.quote(source) for source in bind_sources)
            result = await self._ssh_exec(
                f"{sudo}mkdir -p -- {quoted} && {sudo}chmod 777 -- {quoted}",
                cwd="/",
                timeout_sec=30,
            )
            if result.return_code != 0:
                raise RuntimeError(
                    "Failed to prepare Runcrate bind mount directories: "
                    f"{result.stdout} {result.stderr}"
                )

        build_result = await self._compose_exec(
            ["build"],
            timeout_sec=round(self.task_env_config.build_timeout_sec),
        )
        if build_result.return_code != 0:
            raise RuntimeError(
                "docker compose build failed on Runcrate: "
                f"{build_result.stdout} {build_result.stderr}"
            )

        self._compose_started = True
        up_result = await self._compose_exec(
            ["up", "-d"],
            timeout_sec=self.compose_up_timeout_sec,
        )
        if up_result.return_code != 0:
            raise RuntimeError(
                "docker compose up failed on Runcrate: "
                f"{up_result.stdout} {up_result.stderr}"
            )

        await self._wait_for_main_container()
        await self._upload_environment_dir_after_start()

    async def _wait_for_main_container(self, timeout_sec: int = 120) -> None:
        self.logger.debug("Waiting for Runcrate Docker Compose main service...")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_sec
        while True:
            remaining = deadline - loop.time()
            probe_timeout = max(1, min(10, math.ceil(remaining)))
            result = await self._compose_exec(
                ["exec", "-T", MAIN_SERVICE_NAME, "true"],
                timeout_sec=probe_timeout,
            )
            if result.return_code == 0:
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(2.0, remaining))
        raise RuntimeError(
            f"Main compose service was not ready on Runcrate after {timeout_sec}s."
        )

    @override
    async def start(self, force_build: bool) -> None:
        try:
            if self.launch_mode == "ephemeral":
                self.instance_id = await self._launch_instance()
            await self._wait_for_instance_ready()
            await self._wait_for_ssh()
            await self._wait_for_cloud_init()
            await self._bootstrap_docker()
            await self._start_compose(force_build)
        except BaseException:
            await asyncio.shield(self.stop(delete=self._owns_instance))
            raise

    @override
    async def stop(self, delete: bool) -> None:
        instance_id = self.instance_id
        should_delete_vm = (
            delete
            and self._owns_instance
            and instance_id is not None
            and not self._instance_deleted
        )
        if not delete and instance_id is not None and not self._instance_deleted:
            self.logger.warning(
                f"Leaving Runcrate instance {instance_id} running because "
                "delete=False; stopping the Runcrate Docker Compose workload."
            )

        try:
            if self._host is not None and self._ssh_ready and self._compose_started:
                try:
                    down_result = await self._compose_exec(
                        ["down", "--remove-orphans"],
                        timeout_sec=60,
                    )
                    if down_result.return_code != 0:
                        self.logger.warning(
                            "docker compose down failed on Runcrate: "
                            f"{down_result.stdout} {down_result.stderr}"
                        )
                except (RuntimeError, OSError) as exc:
                    self.logger.warning(
                        f"Failed to stop Runcrate Docker Compose project: {exc}"
                    )

            if self._host is not None and self._ssh_ready and not should_delete_vm:
                sudo = self._sudo_prefix()
                try:
                    cleanup_result = await self._ssh_exec(
                        f"{sudo}rm -rf {shlex.quote(self._session_dir_vm)}",
                        cwd="/",
                        timeout_sec=30,
                    )
                    if cleanup_result.return_code != 0:
                        self.logger.warning(
                            "Failed to clean Runcrate staging directory: "
                            f"{cleanup_result.stdout} {cleanup_result.stderr}"
                        )
                except (RuntimeError, OSError) as exc:
                    self.logger.warning(
                        f"Failed to clean Runcrate staging directory: {exc}"
                    )

            if (
                delete
                and self._owns_instance
                and not self._instance_deleted
                and instance_id is not None
            ):
                try:
                    status_code, data = await self._api_client().delete_instance(
                        instance_id
                    )
                    self._instance_deleted = True
                    if status_code == 202:
                        ends_at = (
                            _as_str(data.get("ends_at")) if data is not None else None
                        )
                        detail = f" until {ends_at}" if ends_at is not None else ""
                        self.logger.info(
                            f"Runcrate instance {instance_id} is within its "
                            f"minimum paid window and will auto-terminate{detail}."
                        )
                    elif status_code == 404:
                        self.logger.debug(
                            f"Runcrate instance {instance_id} was already deleted."
                        )
                    else:
                        self.logger.debug(f"Deleted Runcrate instance {instance_id}.")
                except (RuntimeError, OSError, httpx.HTTPError) as exc:
                    self.logger.warning(
                        f"Failed to delete Runcrate instance {instance_id}: {exc}"
                    )

            if delete and self._created_ephemeral_ssh_key_id is not None:
                key_id = self._created_ephemeral_ssh_key_id
                try:
                    await self._api_client().delete_ssh_key(key_id)
                    self._created_ephemeral_ssh_key_id = None
                    self.logger.debug(f"Deleted ephemeral Runcrate SSH key {key_id}.")
                except (RuntimeError, OSError, httpx.HTTPError) as exc:
                    self.logger.warning(
                        f"Failed to delete ephemeral Runcrate SSH key {key_id}: {exc}"
                    )

            if delete and self._ephemeral_ssh_key_path is not None:
                ephemeral_path = self._ephemeral_ssh_key_path
                for key_file in (
                    ephemeral_path,
                    Path(f"{ephemeral_path}.pub"),
                ):
                    try:
                        key_file.unlink(missing_ok=True)
                    except OSError as exc:
                        self.logger.warning(
                            f"Failed to remove local ephemeral SSH key {key_file}: {exc}"
                        )
                if self.ssh_key_path == ephemeral_path:
                    self.ssh_key_path = None
                self._ephemeral_ssh_key_path = None
        finally:
            self._compose_started = False
            self._has_compose_env_file = False
            self._ssh_ready = False
            self._host = None
            if self._client is not None:
                try:
                    await self._client.aclose()
                finally:
                    self._client = None

    async def _upload_file_to_host(
        self,
        source_path: Path | str,
        target_path: str,
    ) -> None:
        source = Path(source_path)
        target = PurePosixPath(target_path)
        target_dir = str(target.parent)
        tar_buffer = io.BytesIO()
        with tarfile.open(fileobj=tar_buffer, mode="w") as tar:
            tar.add(source, arcname=target.name)
        tar_data = tar_buffer.getvalue()

        remote_command = (
            f"mkdir -p -- {shlex.quote(target_dir)} && "
            f"tar xf - -C {shlex.quote(target_dir)}"
        )
        _, stderr, return_code = await self._ssh_raw(
            f"sh -c {shlex.quote(remote_command)}",
            stdin=tar_data,
            timeout_sec=120,
        )
        if return_code != 0:
            raise RuntimeError(
                f"Failed to upload {source} to Runcrate {target_path}: "
                f"{stderr.decode(errors='replace')}"
            )

    async def _upload_dir_to_host(
        self,
        source_dir: Path | str,
        target_dir: str,
    ) -> None:
        source = Path(source_dir)
        if not source.is_dir():
            self.logger.warning(f"No files to upload from {source}")
            return
        tar_buffer = pack_dir_to_bytes(source)
        remote_command = (
            f"mkdir -p -- {shlex.quote(target_dir)} && "
            f"tar xf - -C {shlex.quote(target_dir)}"
        )
        _, stderr, return_code = await self._ssh_raw(
            f"sh -c {shlex.quote(remote_command)}",
            stdin=tar_buffer.getvalue(),
            timeout_sec=300,
        )
        if return_code != 0:
            raise RuntimeError(
                f"Failed to upload directory {source} to Runcrate {target_dir}: "
                f"{stderr.decode(errors='replace')}"
            )

    async def _download_file_from_host(
        self,
        host_path: str,
        target_path: Path | str,
    ) -> None:
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        host = PurePosixPath(host_path)
        sudo = self._sudo_prefix()
        remote_command = (
            f"{sudo}tar cf - -C {shlex.quote(str(host.parent))} -- "
            f"{shlex.quote(host.name)}"
        )
        stdout, stderr, return_code = await self._ssh_raw(
            f"sh -c {shlex.quote(remote_command)}",
            timeout_sec=120,
        )
        if return_code != 0:
            raise RuntimeError(
                f"Failed to download Runcrate file {host_path}: "
                f"{stderr.decode(errors='replace')}"
            )
        extract_file_from_bytes(stdout, target)

    async def _download_dir_from_host(
        self,
        host_dir: str,
        target_dir: Path | str,
    ) -> None:
        target = Path(target_dir)
        target.mkdir(parents=True, exist_ok=True)
        sudo = self._sudo_prefix()
        remote_command = f"cd {shlex.quote(host_dir)} && {sudo}tar cf - ."
        stdout, stderr, return_code = await self._ssh_raw(
            f"sh -c {shlex.quote(remote_command)}",
            timeout_sec=300,
        )
        if not tar_pack_succeeded(
            return_code, stderr=stderr.decode(errors="replace"), logger=self.logger
        ):
            raise RuntimeError(
                f"Failed to download Runcrate directory {host_dir}: "
                f"{stderr.decode(errors='replace')}"
            )
        extract_dir_from_bytes(stdout, target)

    @override
    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        await self._compose_ops.upload_file(source_path, target_path)

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        await self._compose_ops.upload_dir(source_dir, target_dir)

    @override
    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self._compose_ops.download_file(source_path, target_path)

    @override
    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        await self._compose_ops.download_dir(source_dir, target_dir)

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        return await self._compose_ops.exec(
            command,
            cwd=cwd or self.task_env_config.workdir,
            env=self._merge_env(env),
            timeout_sec=timeout_sec,
            user=self._resolve_user(user),
        )

    @override
    def _compose_service_transport(
        self,
        service: str | None,
    ) -> ComposeServiceTransport:
        return self._compose_ops
