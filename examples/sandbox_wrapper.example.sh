#!/usr/bin/env bash
set -euo pipefail

# Narrow task-bound wrapper for compliant coding-agent execution.
# Copy and customize per task, chmod +x, and allowlist the absolute path in hook_policy.json.
exec /path/to/host_venv/bin/poliact-harness \
  sandbox-cli \
  --config /path/to/host_config/bridge_config_BinFill.json \
  --task BinFill \
  "$@"
