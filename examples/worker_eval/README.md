# 并行 Worker 评测样例

每题是一个独立的 Python 小仓库。题目内的修复模块互不调用，可以在同一批次里分给不同 Worker。每个模块都要通过独立验收，漏修任意一个模块都会令该题失败。

| 题目 | 可并行的修复 | 验收范围 |
| --- | --- | --- |
| `w01_billing` | 优惠报价、运费报价 | 整数分取整、零优惠上限、免运费边界、超重计费 |
| `w02_inventory` | 批量预留、补货计划 | 汇总扣减、失败时保留原库存、可用量计算、补货优先级 |
| `w03_ingestion` | 时间标准化、窗口统计、事件去重 | 时区换算、窗口边界、来源隔离、版本选择 |
| `w04_catalog` | 搜索、排名、游标分页 | 词和标签匹配、准确转化率排序、分页末尾与边界 |

`repos/` 下的仓库包含待修复代码和可见测试。评测器为每次运行复制仓库，并只批准题目允许修改的文件。独立验收位于仓库之外的 `hidden_tests/`。两个 Worker 组使用同样的委派提示词。

在 RepoPilot 根目录启动 PowerShell，使用已安装的 `repopilot`。先跑包含计费和事件处理的两题 Pilot，三组各跑一轮，共 6 次任务运行。

```powershell
$root = (Get-Location).Path
$suite = Join-Path $root 'examples\worker_eval\suite_pilot_2.json'
$out = Join-Path $root "evaluation-results\worker-pilot-$(Get-Date -Format 'yyyyMMdd-HHmmssfff')"

repopilot check-worker-suite --suite $suite
repopilot evaluate-workers --suite $suite --output $out --strategies 'single,worker_sequential,worker_parallel' --runs 1 --approve-patches --trust-tests
```

`check-worker-suite` 在本地检查题库和文件路径。`evaluate-workers` 使用根目录 `.env` 或环境变量中的模型配置发出真实请求，并在副本上自动审批允许的补丁、执行验收测试。每次评测使用一个新输出目录。若 `repopilot` 尚未加入 PATH，先激活已安装 RepoPilot 的 Python 环境。

切换到 `suite.json` 可运行全部四题。三组各跑一轮共 12 次任务运行，`--runs 3` 共 36 次。输出中的 `report.md` 提供汇总，`records.json` 提供每题的验收、耗时、Token 和并发峰值。对照 `worker_sequential` 和 `worker_parallel` 时，用同题同轮的数据，并查看 `traces/` 中的 `WorkerPatchesProposed` 事件确认正式补丁实际采用了几份候选。
