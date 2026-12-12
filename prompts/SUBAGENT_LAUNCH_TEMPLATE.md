# Subagent Launch Template (`PoliAct-CA1`)

Develop and deliver a policy for `<Task>` inside the following isolated workspace:

- **Assigned Workspace (sole read/write directory)**: `<WORKSPACE_PATH>`
- **Sandbox Wrapper CLI (sole allowed first token of every `run_command`)**: `<WRAPPER_PATH>`
- **Target Deliverable Directory**: `policies/<Task>/` (entrypoint `policies/<Task>/policy.py`)

Begin by reading `UNIVERSAL_PROMPT.md`, `FRAMEWORK_API.md`, and `TASK_GUIDE_<Task>.md` inside your workspace, and complete policy development, offline/simulation verification, and the final delivery report strictly following those documents.
