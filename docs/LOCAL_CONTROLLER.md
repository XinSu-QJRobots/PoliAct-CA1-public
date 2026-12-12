# 六路策略开发与独立盲审

本地控制器以 `a3be7ef` 的框架、任务指南及两份角色提示词为基线。运行时在原文后附加工具调用说明。控制器只调用原有的沙箱、账本和审查接口。主协调会话保持独立，用于查看状态和处理异常。

每个任务各有一条训练会话和一条盲审会话。一次模型调用只返回一个结构化操作。训练交给盲审后，控制器暂停训练，等审查结束再恢复原训练会话。最多六个任务同时运行，一个任务结束就从队列补位。并发上限只约束本次控制器，主会话与服务端的限流仍单独计算。

## 1. 准备控制端

在本工作树根目录操作。需要 Python 3.11 以上、项目依赖和支持 `exec --json --output-schema`、`exec resume` 的本地命令行客户端。当前协议用 CLI 0.177.1 验证。

```bash
export PYTHONPATH="$PWD/src"
PY="$PWD/.venv/bin/python"
"$PY" -m tools.orchestration --help
```

本地新环境可按 [环境配置](SETUP_AND_WORKFLOW.md) 安装项目依赖。使用项目外部的私有目录存放配置与实验输出。准备以下变量。

| 变量 | 用途 |
|---|---|
| `CLIENT_BIN` | 直接的 CLI 可执行文件绝对路径。避免使用会重设 `CODEX_HOME` 的启动脚本 |
| `MODEL` | 本次训练与盲审共用的模型标识，可通过 `--effort` 指定推理强度 |
| `BENCH` | 基准仓库路径。初始化仅读取公开的 README 和 PUBLIC_RULES |
| `BRIDGE` | 参照 [SSH 模板](../examples/bridge_config.ssh.example.json) 或 [本机模板](../examples/bridge_config.local.example.json) 填写的外部 JSON 文件 |
| `RUN` | 尚不存在的控制端目录，末级名称与 GPU 主机的 study 名称相同，使用不同的物理目录 |

控制器自行绑定任务、工作区、审计目录、独立 SSH 套接字和盲审开关。SSH 模式填写真实主机、用户、端口、远端解释器及新的 `remote_study_root`。可指定 `offline_workers`，六任务独占配置默认每任务 20。若套接字路径过长，设置 `socket_dir` 为已存在的短路径私有目录。SSH 使用非交互式认证。模板和日志中均不要保存口令。

在 GPU 主机上将 `REPO` 设为本次部署的仓库绝对路径。如果与仓库同级的 `runtime` 目录中有 `host_venv`，把桥接配置的 `remote_python` 填为下方 `HOST_PY` 展开后的绝对路径。该入口复用主机依赖，优先导入本工作树的 `src`，忽略工作目录和用户级 Python 包。准备 study 和启动 broker 时也使用同一入口，避免共享虚拟环境的 editable 安装指向旧仓库。先在 GPU 主机核对导入路径。

```bash
HOST_PY="$REPO/tools/orchestration/remote-python"
"$HOST_PY" -c 'import poliact_harness; print(poliact_harness.__file__)'
"$HOST_PY" -m poliact_harness.cli broker --help
```

## 2. 离线初始化

```bash
"$PY" -m tools.orchestration init --run "$RUN" --benchmark "$BENCH" \
  --bridge "$BRIDGE" --client "$CLIENT_BIN" --model "$MODEL"
"$PY" -m tools.orchestration verify --run "$RUN"
```

默认创建全部 16 个任务。单任务试验在初始化末尾加 `--tasks BinFill`，使用单独的试验名。初始化不调用模型、不连接服务器、不启动仿真。控制端验证框架、提示词和任务输入的哈希，拒绝覆盖已有运行目录。

每次实验使用独立的 `$RUN/client-home` 和空的角色工作目录。客户端采用只读模式，忽略日常用户配置，关闭 Shell、浏览器、搜索、应用、插件、图像工具、记忆及递归代理。使用已有的 `CODEX_API_KEY` 环境变量，或仅在要运行真实模型时用独立的客户端目录进行登录。

```bash
HOME="$RUN/client-home" CODEX_HOME="$RUN/client-home" "$CLIENT_BIN" login
```

客户端目录可能包含登录凭据。禁止把整个运行目录当作交付物。控制器只把必要的操作结果送入相应角色的模型上下文。使用在线模型时，提示词、策略源码和该角色获准查看的材料会交给所选模型服务处理。

## 3. 真实训练

先根据 [GPU 主机准备步骤](MULTI_AGENT_LAUNCH.md#step-2-prepare-study-verify-h5-demos-run-parallel-preflight-and-launch-warm-broker-gpu-host) 准备同版框架和全新 study，使用 Hybrid、每任务 10 次 Plus 启动，验证各任务的脱敏 H5、隔离环境和 broker 就绪状态。旧指南中的代理创建、全局钩子、会话派发部分由本控制器接管。

```bash
"$PY" -m tools.orchestration check --run "$RUN"
```

六任务独占 8 卡、128 逻辑 CPU 的配置使用每卡 12 个仿真槽，预热 48 个 Original 和 24 个 Plus 进程，最多同时启动 16 个进程，每个复用 80 集。在 GPU 主机完成 study 准备和预检、确认 8 张卡均可用后，用以下命令替换旧指南中的 broker 启动步骤。为每次运行指定独立且全新的 `IPC` 路径。保持服务运行并确认 `broker_ready.json` 和两个套接字就绪后再启动控制器。

```bash
mkdir -m 700 "$IPC"
"$HOST_PY" -m poliact_harness.cli broker --study-root "$STUDY" \
  --sim-python "$SIM_PY" --benchmark-src "$BENCH/src" --ipc-dir "$IPC" \
  --gpus 0,1,2,3,4,5,6,7 --slots-per-gpu 12 --prewarm-original 48 --prewarm-plus 24 \
  --max-concurrent-spawns 16 --max-episodes-per-worker 80
```

每任务 Original 最多同时运行 12 集。Plus 仅可使用账本中的训练集号，通常为 3 集，MoveCube 为 5 集。提交较少集数时按实际数量分配进程。单次沙箱命令超时为 900 秒。

`check` 会访问仿真主机并做沙箱预检和账本查询，零仿真启动。下面的 `run` 会实际调用模型及仿真，只在本次实验取得授权后执行。

```bash
"$PY" -m tools.orchestration run --run "$RUN" --slots 6
```

- `--slots` 接受 1 到 6。可选 `--max-turns N` 限制本次调用每个任务的代理回合数。仿真启动以主机 SQLite 账本为准。
- 控制器按会话 ID 恢复。每个会话只能绑定一个任务和一个角色。主机在操作执行前检查路径、角色和参数，再调用原始权限规则并记录审计事件。无需改动个人全局钩子。
- Trainer 可读本任务文档及源码，编辑策略与临时脚本。脚本通过原有 `sandbox-cli exec` 在隔离环境中运行。Original 和 Plus 分开记账，Plus 集号取自本任务账本。
- Auditor 只读本任务策略、AST 扫描和四份公共文档。训练端的说明、演示、回放和分数不转交给它。首次 Plus 前检查 `stage1_pre_plus`，交付前检查 `stage2_pre_freeze`。审查记录必须匹配任务、审查人及当前代码哈希。同一阶段连续 10 次拒审后，该任务进入 `blocked` 等待协调员检查。
- 主机的 SSH 传输仍沿用原始实现。若通信异常，先确认远端没有未结束的启动。恢复时重读账本并反馈给原会话，不自动重发中断的 Plus 请求。账本不一致或有未结束的启动时停止该任务。保留原始账本和全部失败记录。

## 4. 进度与恢复

```bash
"$PY" -m tools.orchestration status --run "$RUN"
"$PY" -m tools.orchestration usage --run "$RUN"
```

`status` 显示角色、回合、策略文件数、Original、Plus、盲审、耗时和错误。`usage` 对每条线程的累计计数取增量，分别记录缓存和推理明细，列出用量未知的回合。统计范围限控制器启动的会话，不含主协调员。原始 CLI 事件和操作结果在 `turns/<Task>/<turn>/`，工作区变更和盲审凭证在 `audit_local/`。

需要在回合边界暂停时，创建空文件 `$RUN/PAUSE`。任务结束当前操作后退出。清除暂停标记后，用相同参数重新执行 `run`。同一运行目录有独占锁，已交付任务自动跳过。

## 5. 交付与评测

```bash
"$PY" -m tools.orchestration export --run "$RUN"
```

只有所有指定任务都已交付、最终源码与最后一次终审记录一致时，才会生成带 `READY.json` 的交付目录。目录含 `final_policies/`、`code_audits/`、钩子事件、角色名单、进度和 token 用量。完整开发记录保留在运行目录。命令不执行冻结、TEST、远端上传或发布。

后续按 [冻结与评测步骤](MULTI_AGENT_LAUNCH.md#53-freeze-evaluate-and-package-audit-materials) 操作。将交付目录本身作为 `--code-audit-root`，其 `final_policies/` 作为 `--policies-dir`。开发上下文保持与既有策略、测试结果及审计归档隔离。

## 6. 离线回归

```bash
"$PY" -m pytest tests
POLIACT_TEST_CLI="$CLIENT_BIN" "$PY" -m pytest tests/orchestration
```

第二条命令会额外运行本机 CLI 协议测试，只监听回环地址并返回预先编写的响应，使用临时空目录及模拟仿真结果。该测试覆盖 17 轮训练、拒审、修改、复审和交付。它不能验证真实模型的训练质量、账户并发额度或 GPU 主机的可用性。
