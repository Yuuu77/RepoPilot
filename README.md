# RepoPilot

RepoPilot 是一个面向本地代码仓库的命令行 AI 编程助手。你可以用自然语言提问，让它定位代码、解释实现、提出修复补丁，并在终端审阅变更。默认编辑模式下，批准后写入工作区，最近一次补丁可以通过 `/undo` 撤销。

## 主要功能

- **仓库检索** · 按 Python 语法结构和 Markdown 标题切分文件，支持 BM25 关键词检索和可选的向量混合检索。在对话里可以用 `@文件路径` 直接引用文件。
- **补丁审阅** · 查看文件列表、增删统计或完整 Diff，再决定是否应用。默认模式会在写入前保存检查点，供后续撤销。
- **并行子任务** · 主 Agent 可以把独立的调查和修改任务交给 Worker 并行处理，汇总发现与候选补丁，再提交正式补丁供用户审批。
- **会话与长期记忆** · SQLite 保存会话、任务进度和检查点。项目约定可通过 `/remember` 保存为 Markdown，供后续会话按相关性召回。

## 快速开始

推荐环境为 Windows、Python 3.11 和 Git。下面以 PowerShell 和 Conda 为例。已有 Python 3.11 虚拟环境时，激活后从安装依赖开始。

在包含 `pyproject.toml` 的 RepoPilot 根目录执行：

```powershell
conda create -n repopilot python=3.11 pip
conda activate repopilot
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

打开 `.env`，填入支持工具调用的 OpenAI 兼容服务配置：

```dotenv
REPOPILOT_API_KEY=你的_API_密钥
REPOPILOT_BASE_URL=https://api.openai.com/v1
REPOPILOT_MODEL=你的模型名称
```

RepoPilot 从启动命令所在目录读取 `.env`，同名环境变量优先。`--repo` 指定要操作的代码仓库。配置 `REPOPILOT_EMBEDDING_MODEL` 可启用向量混合检索。`.env` 已被 [`.gitignore`](.gitignore) 排除，公开仓库可保留 [`.env.example`](.env.example) 供他人配置。

```powershell
repopilot doctor
repopilot chat --repo . --permission read-only
```

在对话中输入 `请解释这个项目的 CLI 入口，并列出相关文件`。`doctor` 检查本地配置，发起对话任务时才会调用模型服务。

## 体验补丁审阅

项目附带一个带有负数除法缺陷的[计算器示例](examples/buggy_calculator)。从 RepoPilot 根目录启动：

```powershell
repopilot chat --repo ./examples/buggy_calculator --permission ask --no-allow-shell --trust-tests
```

1. 输入 `检查 @calculator.py 中的 divide 函数，修复负数除法的符号错误，保留除以零时的异常行为和现有测试。`
2. 提案出现后，输入 `/diff --full` 审阅变更。输入 `y` 应用补丁，或输入 `n` 拒绝。
3. 应用后输入 `/test` 运行示例的 pytest 用例。输入 `/undo` 可撤销补丁并恢复示例文件。

`--trust-tests` 允许运行目标项目的测试代码。需要在副本验证后再写回时，可以设置 `REPOPILOT_EDIT_MODE=verified` 并开启新会话。详见[补丁审阅与撤销](docs/editing_undo.md)。

## 常用命令

| 命令 | 用途 |
| --- | --- |
| `repopilot chat --repo <路径>` | 启动交互会话 |
| `repopilot run "任务" --repo <路径> --json` | 执行单次任务并输出 JSON |
| `repopilot chat --repo <路径> --resume <会话 ID>` | 恢复已保存的会话 |
| `/status`、`/todos` | 查看当前会话状态和任务进度 |
| `/diff --stat`、`/diff --file <路径>` | 查看补丁统计或指定文件的 Diff |
| `/remember <内容>`、`/memory list` | 保存项目约定或查看已保存的记忆 |
| `/help`、`/exit` | 查看交互帮助或保存并退出 |

## 开发与评测

```powershell
python -m pytest -q
```

| 目录 | 内容 |
| --- | --- |
| `src/repopilot/` | CLI、Agent Runtime、权限检查、补丁、检索和会话存储 |
| `tests/` | 单元测试与集成测试 |
| `examples/` | 体验示例与评测任务集 |
| `docs/` | 使用指南、架构说明与评测方法 |

更多细节见 [CLI 使用指南](docs/cli_usage.md)、[项目架构](docs/architecture.md)、[长期记忆](docs/memory_s09.md)和[可复现评测](docs/evaluation.md)。

## 许可证

本项目采用 [MIT 许可证](LICENSE)。
