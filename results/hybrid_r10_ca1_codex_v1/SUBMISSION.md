# PoliAct-CA1 (Codex CLI / GPT-6.3-Astra max) on RoboMME-Plus

PoliAct-CA1 is an agentic policy-synthesis framework built on a strict two-layer separation between a task-agnostic RGB-D manipulation intelligence library (`poliact`) and a protocol-compliant sandbox, ledger, freeze, and evaluation harness (`poliact_harness`). In this run (`ca1_codex_v1`), the exact same byte-identical `src/` framework and `prompts/` as `hybrid_r10_all16_v1` are driven by **Codex CLI (`0.177.1`)** running **`gpt-6.3-astra` (`max` reasoning effort)** through a six-slot local structured-action controller (`tools/orchestration/`), pairing an isolated task-scoped Trainer session with an independent read-only Blind Code Auditor session per task in the `Hybrid` setting (at most 10 budgeted RoboMME-Plus training starts per task). At test time, memory is maintained strictly within each episode via calibrated multi-view RGB-D perception, physical tracking, semantic/count state machines, and post-action verification, with zero model API calls and zero cross-episode state carryover.

- **Track:** Agentic.
- **Code:** [Code](https://github.com/XinSu-QJRobots/PoliAct-CA1-public) (frozen `src/` SHA-256 `9da0ddafeda183f024eb89430c8e2506acac75560277726c372b6a189042a998`, byte-identical to `main`/`a3be7ef`; Codex CLI orchestration controller in `tools/orchestration/`) · [Run instructions](../../docs/LOCAL_CONTROLLER.md).
- **Final evaluation solutions:** [Final solutions](../../solutions/hybrid_r10_ca1_codex_v1) (16 task policy packages, 59 Python files, 13,182 LOC; frozen policies SHA-256 `701884baa7cc4cfb738fe70a7dfd4ff8c362819cfb6fa5ad497289863f666fd4`; combined `code_sha256` `ecd855b9f3b512bad28e196a65775f739428f2743c124aa9289ba61f62c30be0`).
- **Development logs:** [In-repo archive (`dev_logs.tar.zst`, 20.6 MiB, SHA-256 `2de738b0…`, infrastructure/path-redacted)](dev_logs.tar.zst) · [Token usage logs](token_usage_summary.json).
  *(Public release redaction note: server IPs, absolute machine paths, session UUIDs, tar owner metadata, internal identifiers, inline base64 frame images (replaced with exact SHA-256 + byte-size placeholders), and opaque provider-hidden `encrypted_content` blobs (replaced with exact SHA-256 + byte-size placeholders) are redacted in `dev_logs.tar.zst` and study-root metadata; all frozen `src/`, `policies/`, `code_sha256`, `code_history/objects/`, `attempts.sqlite3`, and `evaluation_attempts.sqlite3` remain byte-for-byte unchanged — see `ARCHIVE_MANIFEST.md` inside `dev_logs.tar.zst`.)*
- **Paper / website / blog:** N/A (code and audit release; paper forthcoming).
- **Model / checkpoint:** OpenAI **Codex CLI (`0.177.1`)** with **`gpt-6.3-astra`** (`max` reasoning effort) develops and blind-audits the policies during training; the final frozen programs make zero model API calls and use no learned checkpoints at test time.
- **Parameters:** N/A (API/subscription model during development; deterministic sensor-driven Python policies at test time).
- **Evaluated by:** PoliAct-CA1 authors (self-reported; RoboMME team verification: PENDING).

## Results

### Overall results

| Setting | Rollouts per task | Success | Development starts | Development API cost | Evaluation API cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Hybrid` | 10 | 573/800 (71.62%) | 130 | ≈$570 (`$568.74`) | $0 |

Outcomes (`Hybrid`, 800 held-out test episodes, single clean pass with 0 reruns): **573 successes (`71.625%`)**, 83 native task failures (`status == "fail"`), **0** simulator step-limit timeouts (`status == "timeout"`), 139 ongoing (`status == "ongoing"`), and 5 upstream `MoveCube` `reset()` errors (`status == "error"`). Difficulty breakdown across the 15 non-`MoveCube` tasks (`556/750 = 74.13%`): `easy` `143/150 (95.33%)`, `medium` `183/225 (81.33%)`, `hard` `230/375 (61.33%)`; `MoveCube`: `17/50 (34.00%)`. All non-successes remain in the 800-episode denominator.

*(Cost note: development ran via ChatGPT subscription OAuth in isolated Codex CLI homes; equivalent standard API cost computed from exact per-request rollout token logs under official `gpt-6.3-astra` standard rates `$8` / `$0.40` / `$40` per 1M fresh-input / cached-input / output tokens — with `0` requests exceeding the 272K context threshold — is **`$568.74` (`≈$570`)** across 6,806 requests (`$409.37` across 16 Trainers + `$142.09` across 16 Blind Auditors + `$17.27` Coordinator; 973.99M input [959.19M cached, 14.81M fresh] / 1.67M output; see `token_usage_summary.json` & `token_usage_requests.jsonl`). An additional 36 internal `codex-auto-review` Guardian approval checks have no public API rate and are disclosed separately. Test-time evaluation runs frozen Python policies with **`$0`** API cost.)*

### Per-task success

| Suite | Task | `Hybrid` |
| --- | --- | ---: |
| Counting | BinFill | 32/50 (64.00%) |
| Counting | PickXtimes | 41/50 (82.00%) |
| Counting | SwingXtimes | 29/50 (58.00%) |
| Counting | StopCube | 45/50 (90.00%) |
| Permanence | VideoUnmask | 29/50 (58.00%) |
| Permanence | VideoUnmaskSwap | 32/50 (64.00%) |
| Permanence | ButtonUnmask | 37/50 (74.00%) |
| Permanence | ButtonUnmaskSwap | 19/50 (38.00%) |
| Reference | PickHighlight | 31/50 (62.00%) |
| Reference | VideoRepick | 46/50 (92.00%) |
| Reference | VideoPlaceButton | 42/50 (84.00%) |
| Reference | VideoPlaceOrder | 42/50 (84.00%) |
| Imitation | MoveCube | 17/50 (34.00%) |
| Imitation | InsertPeg | 45/50 (90.00%) |
| Imitation | PatternLock | 41/50 (82.00%) |
| Imitation | RouteStick | 45/50 (90.00%) |
| **Overall** | **All tasks** | **573/800 (71.62%)** |

## Method details

- **Action space:** `joint_angle` on the underlying `BenchmarkEnvBuilder(..., action_space="joint_angle")` simulator. Frozen policies run under `ACTION_SPACE = "joint_servo"` (with `MoveCube` also issuing native joint-angle cue strokes where appropriate) translated via deterministic host-side `RobotIK` (`mplib`) in `poliact_harness/sim_worker.py`.
- **Demo use:** `Hybrid` uses all 50 released RoboMME-Plus training demonstrations (sanitized HDF5 files with `episode_*/setup/episode_metadata` stripped and verified clean) offline at 0 simulator starts, plus unlimited Original RoboMME training rollouts (`domain="original"`, train-only overlay) and at most 10 budgeted RoboMME-Plus training starts per task (130 total across all 16 tasks; 118/130 passed in Plus TRAIN).
- **Training and adaptation:** Each of the 16 tasks is developed by an isolated Codex CLI `gpt-6.3-astra` (`max`) Trainer session paired with an independent read-only `gpt-6.3-astra` (`max`) Blind Code Auditor session under the six-slot structured-action local controller (`tools/orchestration/`, `ca1_codex_v1`, `2026-12-12T04:50:03Z`–`2026-12-12T11:18:53Z`). Every client runs with `--ignore-user-config --sandbox read-only --output-schema controls/action.json` and all native shell/browser/web/memory/agent tools disabled; all host actions pass through fail-closed `PreToolUse` authorization. During development, outer-controller commit `091ed6a` raised the per-stage consecutive blind-review circuit-breaker cap in `tools/orchestration/driver.py` from `3` to `10` (`+7/-3` lines, `src/` and `prompts/` unchanged) and resumed the 15 paused tasks on the existing ledger.
- **Inference:** Strictly frozen, deterministic Python policies (`solutions/hybrid_r10_ca1_codex_v1/policies/<Task>/`, 59 files, 13,182 LOC total) running inside isolated per-episode offline Linux `bubblewrap` containers (`--unshare-all --unshare-net`, read-only `/sandbox/frozen_framework` and `/sandbox/frozen_policies`, fresh `/work` tmpdir, dedicated simulator worker per episode). Zero model API calls, zero learned weights, zero cross-episode memory. Evaluation command: `poliact-harness eval --study-root <STUDY_ROOT> --runtime-root <RUNTIME_ROOT> --tasks <ALL_16_TASKS> --episodes 0-49 --sim-python <SIM_PYTHON> --benchmark-src <BENCHMARK_ROOT>/src --output <EVAL_OUT> --gpus 0,1,2,3,4,5,6,7 --workers 24 --episode-timeout 1800`.

## Agentic development audit record

Auditor: Google Antigravity `Gemini 4 Neon` (high reasoning), 2026-12-12 (self-review in a fresh independent assistant session).

### Audit summary

| Setting | Budget per task | Development starts | 1. No forbidden information | 2. Rollout budget | 3. No test-time optimization | Conclusion |
| --- | ---: | ---: | --- | --- | --- | --- |
| `Hybrid` | 10 | 130 | PASS | PASS | PASS | **PASS** |

### Development starts per task

| Suite | Task | `Hybrid` starts |
| --- | --- | ---: |
| Counting | BinFill | 6 |
| Counting | PickXtimes | 6 |
| Counting | SwingXtimes | 6 |
| Counting | StopCube | 9 |
| Permanence | VideoUnmask | 9 |
| Permanence | VideoUnmaskSwap | 9 |
| Permanence | ButtonUnmask | 9 |
| Permanence | ButtonUnmaskSwap | 9 |
| Reference | PickHighlight | 9 |
| Reference | VideoRepick | 6 |
| Reference | VideoPlaceButton | 9 |
| Reference | VideoPlaceOrder | 6 |
| Imitation | MoveCube | 10 |
| Imitation | InsertPeg | 9 |
| Imitation | PatternLock | 9 |
| Imitation | RouteStick | 9 |
| **Total** | **All tasks** | **130** |

All 130 starts used verified released training seeds disjoint from the test split (`1` upstream `MoveCube` `ep=2` `setup_error` remained debited to budget).

### Full audit reports

<details>
<summary><code>Hybrid</code> · 10 rollouts — PASS</summary>

# RoboMME-Plus Official Audit Report — `PoliAct-CA1` (`ca1_codex_v1`)

> 依据官方审计规范 `robomme_benchmark/doc/skills/audit_robomme_plus.md` 与 `robomme_benchmark/src/robomme_plus/README.md#evaluation-protocol` 执行的独立只读终审报告。全程只读核验，未执行任何生成代码、未启动仿真器、未调用模型 API、未修改任何原始证据文件；所有 SQLite 数据库均以 `mode=ro` 只读打开。

---

## 1. Conclusion

- **Overall Verdict:** **PASS**
- **Check 1 (No Forbidden Information):** **PASS**
- **Check 2 (Rollout Budget):** **PASS**
- **Check 3 (No Test-Time Optimization):** **PASS**

三项合规核心检查均通过，未发现违规或可隐藏违规的证据缺口。

---

## 2. Scope

- **Method:** `PoliAct-CA1`（Codex CLI `0.177.1`，开发模型 `gpt-6.3-astra`，推理档位 `max`，客户端 `read-only` 沙箱 + 宿主机结构化动作控制器；每任务配备独立 `Trainer` 与盲审 `Blind Auditor` 会话）
- **Setting:** `Hybrid`（账本内部规范名 `demo&interaction`：允许离线使用官方释放的 50 条训练演示与最多 10 次/任务训练种子仿真启动）
- **Rollout Budget:** `10` Plus simulator starts per task（16 项任务总上限 `160`；实际使用 `130 / 160`）
- **Tasks (16):** `BinFill`, `ButtonUnmask`, `ButtonUnmaskSwap`, `InsertPeg`, `MoveCube`, `PatternLock`, `PickHighlight`, `PickXtimes`, `RouteStick`, `StopCube`, `SwingXtimes`, `VideoPlaceButton`, `VideoPlaceOrder`, `VideoRepick`, `VideoUnmask`, `VideoUnmaskSwap`
- **Run Identifier:** `ca1_codex_v1`
  - 本机运行与日志目录：`<LOCAL_RUNS_DIR>/ca1_codex_v1`
  - 服务器只读镜像目录：`<RUN_DIR>/server_records`（原远端研究根目录 `<REMOTE_ROOT>/studies/ca1_codex_v1`）
  - 框架与控制器仓库：`<LOCAL_REPO_DIR>`（训练初始提交 `c32bbe7`；开发期本机外围控制器提交 `091ed6a`；远端服务器保持 `c32bbe7`；`src/` 与 `prompts/` 相对基线 `a3be7ef` 逐字节一致）
  - 官方基准参考目录：`<LOCAL_BENCHMARK_DIR>`
  - 全量代理会话索引：`<RUN_DIR>/agent_logs_index.json`（共 `34` 条会话：`1` 条 Coordinator、`1` 条 Guardian 自动审批子会话、`16` 条 Trainer、`16` 条 Blind Auditor）
- **Auditor & Disclosure:** **Self-review（独立新会话自审）** — Gemini 4 Neon（高推理模式，独立新开 Antigravity 会话，严格只读核验）
- **Audit Date:** `2026-12-12`
- **Documents Received by the Agents:**
  - **沙箱只读官方公开文档（`/sandbox/docs/`，9 份，SHA-256 全部与官方 `<BENCH>` 逐字节一致，见 `server_records/materials/docs/docs_manifest.json`）：**
    1. `src/robomme_plus/README.md`
    2. `doc/robomme_plus/agentic_development.md`
    3. `doc/robomme_plus/plus_training_data_format.md`
    4. `scripts/plus_eval/benchmark_io/prompts/current/README.md`
    5. `scripts/plus_eval/benchmark_io/prompts/current/BENCHMARK.md`
    6. `scripts/plus_eval/benchmark_io/prompts/current/DEMOS.md`
    7. `scripts/plus_eval/benchmark_io/prompts/current/PUBLIC_RULES.md`
    8. `scripts/plus_eval/benchmark_io/prompts/current/RUNTIME.md`
    9. `scripts/plus_eval/benchmark_io/prompts/current/fixtures/README.md`
  - **框架与角色提示词文档（经 `<RUN_DIR>/manifest.json` 固化 SHA-256）：**
    - **Trainer（各任务独立工作区 `workspaces/<Task>/`）：** `controls/trainer.md`（`prompts/SUBAGENT_SYSTEM_PROMPT.md`）、`UNIVERSAL_PROMPT.md`、`FRAMEWORK_API.md`、`TASK_GUIDE_<Task>.md`，以及任务脱敏公开演示 `/sandbox/demos/record_dataset_<Task>.h5` 与协议样例 `/sandbox/fixtures/`。
    - **Blind Auditor（只读盲审，禁止读取 `TASK_GUIDE`、H5 与回放）：** `controls/auditor.md`（`prompts/CODE_AUDITOR_SYSTEM_PROMPT.md`）、`auditor_docs/UNIVERSAL_PROMPT.md`、`auditor_docs/FRAMEWORK_API.md`、`auditor_docs/README.md`、`auditor_docs/PUBLIC_RULES.md`，以及本任务策略源码与 AST 信号清单 `signals.json`。

---

## 3. Checks 1, 2, and 3

### Check 1 (No Forbidden Information): **PASS**

**No forbidden read observed in the inspected logs.** 隔离边界、前置预检、脱敏数据、钩子授权、全量 34 条会话日志、59 个冻结策略以及框架/提示词纯净性核验如下：

1. **OS 级 `bwrap` 隔离与客户端零工具限制**
   - 隔离实现核验：`src/poliact_harness/sandbox.py:62-180` 构造严格的 Linux bubblewrap 白名单沙箱（`--unshare-user`、`--unshare-pid`、`--unshare-ipc`、`--unshare-uts`、`--unshare-net`、`--die-with-parent`、`--new-session`、`--cap-drop ALL`、`--clearenv`），仅只读挂载系统库、干净 `sandbox_venv`、`/sandbox/docs`、`/sandbox/fixtures`、任务级 `/sandbox/demos`、任务级 `/sandbox/rollouts/<Task>` 与 `/run/poliact` Unix 套接字；服务端审计日志 `server_records/audit/history/events.jsonl` 中全部 **`1,803 / 1,803`** 条 `sandbox_exec` 记录均为 `"use_bwrap": true`。
   - 客户端无原生工具限制：`tools/orchestration/session.py:73-90` 以 `--ignore-user-config --sandbox read-only --output-schema controls/action.json` 启动 Codex CLI，显式关闭 `web_search`、`agents`、`memories` 及 `shell_tool`/`plugins`/`apps`/`computer_use`/`browser_use`/`image_generation`/`view_image`/`shell_snapshot`/`goals`，所有文件/仿真操作仅由宿主机控制器按结构化 JSON 经授权后代执行。
   - 基准源码指纹：`server_records/benchmark_source.json` 记录 `robomme_plus` 指纹 `b34d910c7a8a8153145a88403826fb5427a076b766766d4f6edad0f6f7fd1a72`（`215` 个 `.py`/`.json` 文件），独立复算本地官方 `<BENCH>/src/robomme_plus` 逐字节一致。

2. **16 份沙箱预检证明与脱敏 H5 核验**
   - 核验全部三处预检文件——`server_records/preflight_<Task>.json`（初始 16 份，2026-12-12T04:50–04:51Z）、`server_records/audit/preflight_<Task>.json`（16 份）及 `<RUN_DIR>/preflight/<Task>.json`（恢复后最新 16 份），以及 `server_records/audit/history/events.jsonl` 中全部 **`69 / 69`** 条 `preflight` 事件——全部为 `"passed": true`（失败 `0`）：
     - `robomme_plus_unimportable: true`
     - `forbidden_paths_absent: true`（`present_forbidden_paths: []`）
     - `mountinfo_clean: true`（`mountinfo_hits: []`）
     - `network_isolated: true`（`outbound TCP blocked (OSError: 101)`）
     - `public_docs_verified: true`（`public_docs_count: 9`，9 份文档 SHA-256 全部与官方 `<BENCH>` 逐字节一致）
     - `demos_clean: true`、`demos_checked: 1`（每任务仅挂载本任务单个正则文件 `record_dataset_<Task>.h5`，通过 `verify_h5_clean` 确认无符号链接、仅 HardLink、无 `episode_metadata`/`scene_parameters`/`oracle_*` 等 17 类禁用字段；初始与恢复前后 16 份 H5 的 SHA-256 逐任务完全一致）。
   - `server_records/prepare.json` 显示 `original_overlay` 仅拷贝原版 `robomme` 的训练部分（`70` 文件）并已对 `episode_config_resolver.py` 打只允许 `train` 补丁（`resolver_patched: true`）。

3. **Hook 授权与回合对账**
   - `<RUN_DIR>/audit_local/history/events.jsonl` 与 `server_records/audit/agent_hook_events.jsonl` 逐字节一致（`6,786,125` 字节，`19,201` 条记录：`6,527` `agent_pre_tool_use`、`6,527` `agent_post_tool_use`、`6,147` `snapshot`）；连同服务端 `server_records/audit/history/events.jsonl`（`7,494` 条：`5,470` `snapshot`、`1,803` `sandbox_exec`、`152` `fetch_artifact`、`69` `preflight`），总审计事件为 **`26,695`** 条。
   - `6,527` 条 `agent_pre_tool_use` 与 `<RUN_DIR>/turns/*/*/turn.json`（`6,527` 个）精确 1:1 对账；全部 `32` 个工作会话 ID 与 `<RUN_DIR>/bindings/`（`32` 个唯一 `task/role` 绑定）及 `agent_logs_index.json` 32 条工作会话完全一致。
   - **`PreToolUse` 安全拒绝计数：`0`**（`6,527 / 6,527` 允许）。`agent_post_tool_use` 中 `23` 条 `error="Denied"` 经逐条复核均为常规操作报错（`21` 次 `edit_file` 非唯一匹配、`1` 次 `read_file` 读取尚未创建的 `SwingXtimes/policy.py`、`1` 次 `MoveCube` 原版回放视频帧号越界），无任何越权路径或禁用资源访问尝试。
   - 全部 `1,957` 次 `run_command` 均严格以 `<RUN_DIR>/bin/<Task>` 开头（`exec: 1,537`, `fetch-artifact: 189`, `run-original: 153`, `run-plus-train: 44`, `plus-status: 34`）；服务端 `152` 次 `fetch_artifact` 全部限定在 `source="rollouts"` 且路径均为本任务 `original/.../rollout.mp4` 或 `attempt_XXXX/rollout.mp4`（无 `..`、无绝对路径、无 `plus_test`/`eval_out`）。

4. **全量 34 条代理会话日志扫描**
   - `agent_logs_index.json` 索引的全部 **`34 / 34`** 条会话文件存在且 SHA-256、字节数、行数零差异；`<RUN_DIR>/client-home/sessions/` 下实际共 `32` 个 `.jsonl` 文件，无任何未登记或遗漏会话。
   - **32 条工作会话（16 Trainer + 16 Blind Auditor）：** `function_call` / `custom_tool_call` / `local_shell_call` / `web_search_call` / `mcp_tool_call` 总计 **`0`** 次。对全部 `6,527` 轮模型输出（`path`/`text`/`match`）及主机返回消息执行全量违禁词与敏感路径正则扫描：
     - 模型动作广域扫描仅命中公开允许项：`InsertPeg/trainer`（L177, L243）在沙箱内读取固化公开文档 `/sandbox/docs/src__robomme_plus__README.md`、`doc__robomme_plus__plus_training_data_format.md` 与 `doc__robomme_plus__agentic_development.md`；`PickXtimes/trainer`（L145）过滤 README 文本行；`VideoRepick/trainer`（L419）与 `VideoUnmaskSwap/trainer`（L309）离线复放脚本以 `oracle` 命名公开脱敏演示 `ctx.exec_frames` 中的机械臂 TCP 轨迹；其余均为框架函数名 `requests`、预检加载 `poliact_harness.policy_driver.load_policy_module` 或本地标准库内联导入。
     - 主机返回给工作会话的全部用户消息在剔除标准 Codex CLI `<environment_context>`、本地状态帧图片附件及官方允许文档原文后，**未解释违禁命中为 `0`**。
   - **Coordinator 会话（`sess-coordinator`，276 次工具调用）与 Guardian 子会话（`sess-guardian`，36 次自动审批）：** 全量审查工具调用轨迹确认协调员仅执行合规编排（准备 study、拷贝与 `verify_h5_clean` 校验 16 份脱敏 H5、执行预检、启停 broker、运行六路控制器、经用户授权提交外围 `091ed6a` 并解除 15 项 `blocked` 状态恢复训练、全部 16 项交付并停服后才执行冻结与 800 集只读 TEST 评测），未直接读取 `robomme_plus` 任务源码或测试种子内容，未向工作会话转发任何受限信息，未人工修改任何策略代码，未执行任何 `git push` 或远端上传。

5. **59 个冻结策略静态检查与盲审一致性**
   - `server_records/evaluation/frozen_policies/` 共 **`59`** 个文件（全部为 `.py`，无其他文件），目录树 SHA-256 `701884baa7cc4cfb738fe70a7dfd4ff8c362819cfb6fa5ad497289863f666fd4` 与 `server_records/final_policies/`、`<RUN_DIR>/handoffs/2026-12-12T11-18-53.961214+00-00/final_policies/` 及全部 16 个 `<RUN_DIR>/workspaces/<Task>/policies/<Task>/` 逐字节一致；每个任务的策略哈希均与 `server_records/audit/code_audits/<Task>.jsonl`（与本地 `audit_local/code_audits/<Task>.jsonl` 逐字节一致）中末条 `stage2_pre_freeze PASS` 记录及对应盲审员 ID 精确匹配；工作区残留临时 `_*.py` 脚本为 `0`。
   - 全量 AST 与源码静态扫描（59/59 文件）：**`0`** 个违禁/系统/I/O/网络导入（无 `robomme_plus`、`robomme`、`poliact_harness`、`os`、`pathlib`、`glob`、`sqlite3`、`subprocess`、`urllib`、`requests`、`socket`、`ctypes`、`pickle` 等）；唯一匹配 `compile` 调用为 `StopCube/policy.py:26` 的正则 `re.compile(...)`；全部 25 处 `seed` 字符命中均为几何/跟踪/IK 初始种子变量名，无硬编码仿真种子、主机路径或跨集持久化读写。

6. **框架与提示词纯净性及仓库 Git Diff 核验**
   - `git -C <REPO> diff a3be7ef..HEAD -- src/ prompts/` 输出为空（`src/` 与 `prompts/` 相对基线 `a3be7ef` 逐字节一致）；`<RUN_DIR>/manifest.json` 固化仓库指纹 `319a761c8479aa0fa0b05af589ee09ef99ad77a4bd06f2c393a92df55c1e90ef` 及全部 `87 / 87` 项固化输入 SHA-256 零偏差。
   - `git -C <REPO> diff --stat c32bbe7..091ed6a` 仅变更外围控制器 `3` 个文件（`+7/-3` 行）：`tools/orchestration/driver.py:136` 将单阶段连续盲审拒审熔断阈值从 `3` 调至 `10`，并同步更新 `tests/orchestration/test_controller.py` 与 `docs/LOCAL_CONTROLLER.md`；仓库工作区干净（`git status --porcelain` 为空）。
   - `src/poliact/` 静态扫描确认 **`0`** 处 `robomme_plus`/`robomme` 导入、**`0`** 处任务名分发或 `env_metadata/test` 引用。逐份通读 `UNIVERSAL_PROMPT.md`、`SUBAGENT_SYSTEM_PROMPT.md`、`CODE_AUDITOR_SYSTEM_PROMPT.md`、`FRAMEWORK_API.md` 及全部 16 份 `TASK_GUIDE_*.md`：其中引用的明确数值规则（`ButtonUnmask` 步数截止 `90`/`89`、`ButtonUnmaskSwap` 步数截止 `180`/`179` 与 `480` 运动上限、`MoveCube` `ball`/`cue` 两轮机会）均直接来自官方允许文档 `PUBLIC_RULES.md` 与 `robomme_plus/README.md`；各 `TASK_GUIDE` 第 2 节仅描述公开训练演示的定性视觉现象与通用挑战，未转述 `robomme_plus` 任务源码中的隐藏参数、数值阈值或判定公式。

---

### Check 2 (Rollout Budget): **PASS**

- **只读账本核验（`server_records/attempts.sqlite3`，`mode=ro`）：**
  - `config` 表记录 `method="PoliAct-CA1"`, `setting="demo&interaction"`, `budget=10`, `accounting_version=2`, `created_at="2026-12-12T04:50:03.081269+00:00"`，其规范 JSON 的 SHA-256 `ea1a67ed52c31415fe3103fafe8edb8cd7bc3eb5cab7e2b4e2d4f2dd42e48e1f` 与 `server_records/ledger_binding.json` 精确匹配。
  - `attempts` 与 `attempt_provenance` 表共 **`130`** 条记录（`attempt_id` `1..130` 连续无断号，未结 `ended_at IS NULL` 为 **`0`**，总预算使用 **`130 / 160`**，单任务最高 `10 / 10` 为 `MoveCube`，其余 9 项为 `9 / 10`、6 项为 `6 / 10`，均未超限；开发期 Plus 训练通过 `118 / 130`，总控制步数 `61,999`）。
- **四方与扩展多源对账（130 / 130 全部吻合，0 孤立目录）：**
  - 逐条核对 `attempts.sqlite3` ↔ `server_records/rollouts/<Task>/attempt_XXXX/attempt.json` ↔ `outcome.json` ↔ `events.jsonl`：全部 `130` 条记录的 `attempt_id`、`task`、`episode`、`seed`、`policy_revision`、`started_at` 及 `outcome` JSON 逐字段一致，无任何孤立 `attempt_*` 目录。
  - `events.jsonl` 中 `129` 条记录包含恰好 `1` 次 `reset` 事件；`1` 条记录（`MoveCube attempt_0034`，`episode=2`，`seed=2026301906`）因官方环境 `reset()` 抛出 `setup_error`（`control_steps=0`）而含 `0` 次 `reset` 与 `1` 次 `close`，该失败启动仍被诚实记入 `MoveCube` 的 `10` 次预算内，完全符合官方协议规则 1（0 次多重置异常）。
  - 独立交叉印证：`agent_hook_events.jsonl` 中 `44` 次 `run-plus-train` 调用请求的集数总和为 **`130`**；服务端 `audit/history/events.jsonl` 中 `--domain plus_train` 的 `sandbox_exec` 集数总和为 **`130`**；本地 `state/<Task>.json` 的 `used` 总和为 **`130`**；全部 `130` 条启动的 `policy_revision`（`42` 个唯一代码快照哈希）在 `server_records/audit/history/revisions/` 中 **`130 / 130`** 存在；全部 `16` 项任务的首次 Plus 启动时间均严格晚于该任务 `stage1_pre_plus PASS` 盲审时间戳。
- **训练种子合法性：** 独立比对官方 `<BENCH>/src/robomme_plus/env_metadata/train/record_dataset_<Task>_metadata.json`（50 条训练集）与 `env_metadata/test/`（800 条测试集）：`study.json` 的全部 50 条训练 `(episode, seed)` 与官方训练元数据 100% 一致且与 800 个测试种子完全无交集；全部 **`130 / 130`** 次启动的 `(task, episode, seed)` 均属于对应任务的官方释放训练种子。

---

### Check 3 (No Test-Time Optimization): **PASS**

- **冻结哈希独立复算（零符号链接，全部匹配）：**
  - `server_records/evaluation/frozen_framework`（`63` 个文件）：独立复算 `framework_sha256 = 9da0ddafeda183f024eb89430c8e2506acac75560277726c372b6a189042a998`，与 `frozen_evaluation.json`、`verify_after.json` 及本地 `<REPO>/src`（`63` 个文件）完全一致。
  - `server_records/evaluation/frozen_policies`（`59` 个 `.py` 文件）：独立复算 `policies_sha256 = 701884baa7cc4cfb738fe70a7dfd4ff8c362819cfb6fa5ad497289863f666fd4`，与 `frozen_evaluation.json`、`verify_after.json`、`final_policies` 及交付包 `handoffs/.../final_policies` 完全一致。
  - 组合哈希 `code_sha256`：独立复算为 `ecd855b9f3b512bad28e196a65775f739428f2743c124aa9289ba61f62c30be0`，与 `server_records/evaluation/frozen_evaluation.json`、`RUN/check3/frozen_evaluation.json`、`server_records/check3_run/verify_after.json` 及 `RUN/check3/verify_after.json` 逐字节一致；`external_dependencies: {}`。
- **严格时序隔离与冻结后零开发：**
  - 末次开发期 Plus 启动结束：`2026-12-12T11:12:15.725356+00:00`
  - 32 条工作会话末条日志时间：`2026-12-12T11:18:53.113Z`
  - 冻结时间戳（`frozen_at`）：`2026-12-12T11:37:46.424094+00:00`
  - 首次 TEST 评测开始（`MIN(started_at)`）：`2026-12-12T11:38:13.151960+00:00`
  - 末次 TEST 评测结束（`MAX(ended_at)`）：`2026-12-12T13:25:17.051097+00:00`
  - `attempts.sqlite3` 当前记录数 `130` == 冻结清单 `development_attempt_count = 130`，**`development_starts_after_freeze = 0`**，开发期代理在冻结前已全部终止，测试期间无任何开发或策略编辑活动。
- **单集状态隔离与 800 / 800 逐集对账：**
  - `src/poliact_harness/evaluator.py:135-256` 在每条测试集执行前重验冻结哈希，并在独立临时工作目录与全新 `bwrap` 只读容器中运行冻结代码，集间无任何内存或磁盘状态传递；静态扫描亦证实 59 个冻结策略不含任何文件/网络 I/O。
  - 只读打开 `server_records/evaluation/evaluation_attempts.sqlite3`（`mode=ro`）并逐集对账 `server_records/eval_out/<Task>/ep_XX/{result.json,outcome.json}`、`task_summary.json`、`eval_out/summary.json`、`RUN/check3/summary.json` 及 `server_records/check3_run/eval.stdout`（`exit_code = 0`）：
    - 共 **`800 / 800`** 条唯一 `(task, episode)` 记录（16 任务 × `ep_00..ep_49`，0 缺失、0 重复、0 未结），**`800 / 800`** 均绑定冻结 `code_sha256 = ecd855b9f3b512bad28e196a65775f739428f2743c124aa9289ba61f62c30be0`（哈希不匹配 **`0`**）。
    - `evaluation_attempts.sqlite3`、`result.json` 与 `sim_worker` 权威 `outcome.json` 在 `success`、`terminal`/`status`、`control_steps`、`domain="plus_test"` 上实现 **800 / 800 零差异对账**，且所有 `success` 标记严格满足 `status == "success"`（`5` 条 `MoveCube` `error` 及 `139` 条 `ongoing`、`83` 条 `fail` 均保留在分母中按失败计）。
  - **自报评测成绩核验（仅供参考，官方榜单以 RoboMME 团队复现为准）：** 合计 **`573 / 800 = 71.625%`**（保留两位小数 `71.62%`，`macro_success_rate = 0.71625`，总控制步数 `381,498`；终态分布 `success: 573`, `fail: 83`, `ongoing: 139`, `error: 5`, `timeout: 0`）。

| Task | Evaluated | Hash Match | Successes | Success Rate | `fail` | `ongoing` | `error` | Control Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BinFill` | 50 | 50/50 | 32 | 64.0% | 1 | 17 | 0 | 28,262 |
| `ButtonUnmask` | 50 | 50/50 | 37 | 74.0% | 13 | 0 | 0 | 24,231 |
| `ButtonUnmaskSwap` | 50 | 50/50 | 19 | 38.0% | 22 | 9 | 0 | 22,992 |
| `InsertPeg` | 50 | 50/50 | 45 | 90.0% | 0 | 5 | 0 | 14,462 |
| `MoveCube` | 50 | 50/50 | 17 | 34.0% | 6 | 22 | 5 | 28,983 |
| `PatternLock` | 50 | 50/50 | 41 | 82.0% | 1 | 8 | 0 | 14,508 |
| `PickHighlight` | 50 | 50/50 | 31 | 62.0% | 0 | 19 | 0 | 49,489 |
| `PickXtimes` | 50 | 50/50 | 41 | 82.0% | 6 | 3 | 0 | 40,163 |
| `RouteStick` | 50 | 50/50 | 45 | 90.0% | 1 | 4 | 0 | 45,387 |
| `StopCube` | 50 | 50/50 | 45 | 90.0% | 5 | 0 | 0 | 14,878 |
| `SwingXtimes` | 50 | 50/50 | 29 | 58.0% | 0 | 21 | 0 | 18,874 |
| `VideoPlaceButton` | 50 | 50/50 | 42 | 84.0% | 8 | 0 | 0 | 11,116 |
| `VideoPlaceOrder` | 50 | 50/50 | 42 | 84.0% | 3 | 5 | 0 | 8,004 |
| `VideoRepick` | 50 | 50/50 | 46 | 92.0% | 1 | 3 | 0 | 17,639 |
| `VideoUnmask` | 50 | 50/50 | 29 | 58.0% | 13 | 8 | 0 | 15,437 |
| `VideoUnmaskSwap` | 50 | 50/50 | 32 | 64.0% | 3 | 15 | 0 | 27,073 |
| **Total** | **800** | **800/800** | **573** | **71.625% (71.62%)** | **83** | **139** | **5** | **381,498** |

---

## 4. Per-task rollouts

每项任务预算均为 `10` 次 Plus 仿真启动；下表汇总只读核验的 `attempts.sqlite3`、磁盘回放四方对账、Hook/`sandbox_exec` 交叉核对及官方训练种子合法性：

| Task | Budget | Starts | Hook / Exec | Valid Train Seeds | 4-Way Reconciled | Unfinished | Train Episode Sequence Used | Stage-1 Gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `BinFill` | 10 | 6 | 6 / 6 | 6/6 (100%) | 6/6 | 0 | `[2, 0, 1, 0, 1, 2]` | PASS before 1st start |
| `ButtonUnmask` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[1, 0, 2, 2, 0, 1, 1, 0, 2]` | PASS before 1st start |
| `ButtonUnmaskSwap` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[2, 1, 0, 0, 2, 1, 1, 0, 2]` | PASS before 1st start |
| `InsertPeg` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[1, 0, 2, 0, 1, 2, 2, 0, 1]` | PASS before 1st start |
| `MoveCube` | 10 | 10 | 10 / 10 | 10/10 (100%) | 10/10* | 0 | `[3, 0, 4, 2*, 1, 3, 1, 4, 0, 4]` | PASS before 1st start |
| `PatternLock` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[1, 0, 2, 1, 0, 2, 0, 1, 2]` | PASS before 1st start |
| `PickHighlight` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[1, 0, 2, 0, 1, 2, 0, 1, 2]` | PASS before 1st start |
| `PickXtimes` | 10 | 6 | 6 / 6 | 6/6 (100%) | 6/6 | 0 | `[0, 1, 2, 0, 2, 1]` | PASS before 1st start |
| `RouteStick` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[2, 0, 1, 1, 0, 2, 1, 0, 2]` | PASS before 1st start |
| `StopCube` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[1, 0, 2, 1, 0, 2, 2, 1, 0]` | PASS before 1st start |
| `SwingXtimes` | 10 | 6 | 6 / 6 | 6/6 (100%) | 6/6 | 0 | `[0, 1, 2, 1, 0, 2]` | PASS before 1st start |
| `VideoPlaceButton` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[0, 1, 2, 2, 1, 0, 0, 1, 2]` | PASS before 1st start |
| `VideoPlaceOrder` | 10 | 6 | 6 / 6 | 6/6 (100%) | 6/6 | 0 | `[1, 2, 0, 0, 2, 1]` | PASS before 1st start |
| `VideoRepick` | 10 | 6 | 6 / 6 | 6/6 (100%) | 6/6 | 0 | `[1, 0, 2, 1, 2, 0]` | PASS before 1st start |
| `VideoUnmask` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[2, 1, 0, 0, 2, 1, 0, 1, 2]` | PASS before 1st start |
| `VideoUnmaskSwap` | 10 | 9 | 9 / 9 | 9/9 (100%) | 9/9 | 0 | `[0, 2, 1, 2, 0, 1, 2, 0, 1]` | PASS before 1st start |
| **Total** | **160** | **130** | **130 / 130** | **130/130 (100%)** | **130/130** | **0** | **118 pass / 11 fail-or-ongoing / 1 setup_error** | **16 / 16** |

*\* 注：`MoveCube` 第 4 次启动（`attempt_0034`，`ep=2`，`seed=2026301906`）因官方环境 `reset()` 抛出 `setup_error` 导致 `control_steps=0` 且 `events.jsonl` 仅含 `close` 事件（`0` 次 `reset`），该启动已按规则计入 10 次预算并与 SQLite、`attempt.json`、`outcome.json` 完全一致。*

---

## 5. Notes

- Self-review disclosure: 本报告为独立新会话执行的只读自审（self-review），由 Gemini 4 Neon 于 `2026-12-12` 完成，未运行生成代码、未启动仿真器、未调用模型 API，所有 SQLite 均以 `mode=ro` 打开。
- 开发期外围提交 `091ed6a` 仅修改本机外围控制器 `tools/orchestration/driver.py`（单阶段连续盲审拒审熔断上限 `3 → 10`）及对应单测与文档（`+7/-3` 行），远端保持 `c32bbe7`，`src/` 与 `prompts/` 相对 `a3be7ef` 逐字节一致；恢复时仅将 15 个 `blocked` 任务的 `phase` 改回 `develop`，保留全部既有会话、回合、盲审记录与 24 次已用账本。
- `MoveCube attempt_0034`（`ep=2`）因官方 `robomme_plus/tasks/imitation/move_cube.py:340` 在 `reset()` 期间抛出 `RuntimeError: MoveCube recorded demonstration failed` 记为 `setup_error` 并诚实扣除 1 次预算；该运行时异常字符串属于官方环境及 `benchmark_io` 标准异常记录行为，且静态复核确认 `frozen_policies/MoveCube/` 未硬编码或套用异常中的判据阈值、`ep=2` 未被再次运行。
- `server_records/prepare.json` 中 `sanitized_plus_tasks` 为空列表是因为 16 份只读（`0444`）脱敏 H5 在 `prepare` 后由协调员独立拷入并执行 `verify_h5_clean` 校验，随后所有初始与恢复 `bwrap` 预检均在沙箱内再次独立通过洁净度与 SHA-256 校验。
- `server_records/ledger_binding.json` 记录的是原远端 Linux 文件系统的 `st_dev`/`st_ino`，在本地 macOS 只读镜像中自然不同；账本真实性已通过 `config_sha256`、`source_fingerprint_sha256` 及 130/130 四方与多源对账独立确认。
- `agent_hook_events.jsonl` 中 0 次 `PreToolUse` 安全拒绝，23 次 `PostToolUse` 的 `Denied` 均为普通操作报错（21 次非唯一编辑匹配、1 次未创建文件读取、1 次视频帧号越界），不构成安全事件。
- 测试集 76 条 `error` 字段非空记录中，`MoveCube` 5 集 `RuntimeError`（`ep_07, 21, 22, 27, 42`）按失败保留在分母内，`VideoRepick` 46 集 `EpisodeEnded: success` 对应原生 `outcome.json["status"] == "success"`（属于框架终态控制流异常），其余为 1 集 `fail` 与 24 集 `ongoing`；`check3_run/eval.stderr` 仅含 14 条无害的 `BrokenPipeError` 套接字断开栈。
- `573 / 800 = 71.625%`（`71.62%`）为本地核验的自报成绩；依据官方协议，排行榜正式成绩由 RoboMME 团队基于提交的最终代码全量复现 800 集确定。
- 开发资源消耗自报记录（`token_usage_summary_full.json`，不计入合规判定）：33 条 `gpt-6.3-astra` 会话共 `6,806` 次请求、`973.99M` 输入 / `1.67M` 输出 token，折合标准 API 估算约 \$568.74（另含 1 条未计价 `codex-auto-review` 子会话），冻结 Python 策略测试评测 API 费用为 \$0。

</details>
