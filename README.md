# harbor-runcrate

Run [Harbor](https://github.com/harbor-framework/harbor) agent evaluations and RL rollouts on [Runcrate](https://www.runcrate.ai), an AI cloud offering on-demand GPU and CPU virtual machines.

`harbor-runcrate` implements Harbor's `BaseEnvironment` contract using Harbor's custom sandbox `import_path` mechanism (`harbor_runcrate:RuncrateEnvironment`) with zero extra vendor SDK dependencies beyond core `harbor` (`httpx`, `cryptography`, `pydantic`) and the OpenSSH client (`ssh`).

Full setup guide and options reference: [Runcrate Harbor integration docs](https://www.runcrate.ai/docs/integrations/harbor).

## Features

- **Single-container and multi-container Docker Compose tasks** via `ComposeServiceOpsMixin` and `DinDComposeOps`.
- **On-demand GPU and CPU VMs:** Filters `/api/v1/instances/types` to direct-SSH on-demand virtual machines (`deployment_type == "vm"`, excluding term-only and port-mapped offers), enforces CPU/memory/storage floors, and picks the lowest hourly rate.
- **NVIDIA and AMD ROCm GPU passthrough:** Automatically adds NVIDIA Compose reservations for NVIDIA GPUs and `/dev/kfd` + `/dev/dri` device mounts for AMD Instinct GPUs (`MI*`), while deferring if your task's `docker-compose.yaml` already declares GPUs.
- **Zero-setup SSH keys:** Automatically generates a per-trial `0600` Ed25519 keypair, uploads it to Runcrate (reusing existing keys on HTTP 409 SHA256 fingerprint match), and cleans up only ephemeral keys it created.
- **Safety and isolation:** Stages task environment variables into a VM-side `0600` `--env-file` isolated from the host `docker compose` process, validates SSH users/hosts, recovers from ambiguous launch transport failures by unique instance name, fails fast on terminal states, handles HTTP 202 minimum-paid-window deletes cleanly, and cleans up partial-start failures automatically.
- **Ephemeral and attach modes:** Provision a fresh VM per trial (`launch_mode="ephemeral"`, default) or target an existing VM (`launch_mode="attach"`, `instance_id="..."`).

## Installation

Install `harbor-runcrate` in the same Python environment as `harbor`:

```bash
pip install harbor-runcrate
```

Or with `uv`:

```bash
uv tool install harbor --with harbor-runcrate
```

## Quick Start

Set your Runcrate API key:

```bash
export RUNCRATE_API_KEY="your-api-key"
```

### CLI

```bash
harbor run \
  -d terminal-bench@2.0 \
  -a codex -m openai/gpt-5 \
  -e harbor_runcrate:RuncrateEnvironment \
  --ek gpu_type=H100 \
  --override-gpus 1
```

Inspect all supported `--ek` options as JSON Schema:

```bash
harbor environment schema harbor_runcrate:RuncrateEnvironment --json
```

### Job Config (`config.json`)

```json
{
  "environment": {
    "import_path": "harbor_runcrate:RuncrateEnvironment",
    "override_gpus": 1,
    "kwargs": {
      "gpu_type": "H100",
      "max_hourly_rate": 3.5,
      "max_runtime_minutes": 120
    }
  }
}
```

### Python API

```python
from harbor.models.trial.config import EnvironmentConfig

env_config = EnvironmentConfig(
    import_path="harbor_runcrate:RuncrateEnvironment",
    override_gpus=1,
    kwargs={"gpu_type": "A100_80G", "region": "us-east"},
)
```

## Environment Variables

- `RUNCRATE_API_KEY` (required): API key from your Runcrate workspace.
- `RUNCRATE_API_BASE_URL` (optional): Override API base URL (defaults to `https://www.runcrate.ai`).

## Supported Options (`--ek`)

| Option | Default | Description |
| --- | --- | --- |
| `gpu_type` | `None` | Runcrate GPU type (`H100`, `H200`, `H200_nvl`, `B200`, `B300`, `A100_80G`, `A100`, `L40S`, `RTX5090`, `RTX4090`, `RTXPro6000`, `A6000`, `MI300X`, `MI350X`, `MI355X`, `CPU`, or common aliases). |
| `instance_type_id` | `None` | Explicit offer slug from `GET /api/v1/instances/types`. |
| `region` | `None` | Optional Runcrate region filter (omitted when unset or `global`). |
| `template` | `ubuntu-devbox` | Runcrate OS template slug. |
| `launch_mode` | `ephemeral` | `ephemeral` (launch and terminate per trial) or `attach` (reuse existing `instance_id`). |
| `instance_id` | `None` | Existing Runcrate instance ID (required when `launch_mode="attach"`). |
| `max_hourly_rate` | `None` | Maximum hourly rate in USD for automatic offer selection. |
| `max_runtime_minutes` | `None` | Optional server-side automatic termination cap in minutes. |
| `idle_shutdown_minutes` | `None` | Optional server-side idle shutdown cap in minutes. |
| `include_community` | `false` | Include community hosts when selecting and launching. |
| `include_spot` | `false` | Include spot offers when selecting and launching. |
| `eea_only` | `false` | Restrict launches to hosts in the European Economic Area. |
| `ssh_key_id` | `None` | Existing Runcrate SSH key ID to attach. |
| `ssh_key_path` | `None` | Local SSH private key path (auto-generates ephemeral Ed25519 key if omitted). |
| `ssh_public_key_path` | `None` | Optional public key path matching `ssh_key_path`. |
| `ssh_user` | `root` | SSH username on the VM. |
| `bootstrap_docker` | `true` | Install Docker Engine and Compose plugin if absent. |
| `api_base_url` | `None` | Override `RUNCRATE_API_BASE_URL` / `https://www.runcrate.ai`. |

## Development

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/ty check --python .venv/bin/python src/harbor_runcrate
.venv/bin/pytest -q
```

## License

Apache-2.0. See [LICENSE](LICENSE).
