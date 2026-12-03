# Worker V3 原始四题

本页的四道题对应使用原始 V3 清单运行的评测记录。新评测入口使用轻量题库。[V3 轻量评测](../worker_bench_v3_light/README.md)

每题有三个可独立推进的工作组。各组读代码、实现或核对行为后提交自己的成果文件，再由主 Agent 合并和验收。三组的目标文件互不重叠。单 Agent 和 Worker 组看到相同的业务需求、可修改路径和公开样例。

| 题目 | 可并行的工作 | 交付与验收 |
| --- | --- | --- |
| `v3_import_formats` 功能开发 | 电子表格 CSV、扫描器 NDJSON 和承运商 XML | 三种独立适配器接入同一库存数据契约，验收正常记录、边界值和错误信号 |
| `v3_processing_incidents` 故障修复 | 批次库存预留、消息重试和目录分页 | 根据问题复现修三条独立链路，验收复现和边界输入 |
| `v3_trace_report` 代码追踪 | 配送、退款和补货三条调用链 | 从源码核对调用链、配置和业务分支，提交三份可机器验收的 JSON 报告 |
| `v3_regression_tests` 编写测试 | 库存预留、补货计划和盘点流水 | 提交三个测试模块。每个模块在正确实现上通过，并检测对应的行为退化 |

在 RepoPilot 根目录使用原来的 Python 环境运行。单 Agent 和强制并行共八次任务运行，输出目录按时间戳命名。

```powershell
$suite = Join-Path (Get-Location) 'examples\suite_worker_parallel_v3_full.json'
$out = Join-Path (Get-Location) "evaluation-results\worker-v3-full-$(Get-Date -Format 'yyyyMMdd-HHmmssfff')"
repopilot check-worker-suite --suite $suite
repopilot evaluate-workers --suite $suite --output $out --strategies 'single,worker_parallel' --runs 1 --approve-patches --trust-tests
```

先比较 `Code success`，它要求流程结束、交付范围合规和隐藏验收通过。报告、测试代码和功能补丁用同一标准。强制并行的 `Task success` 再核对各工作组的候选是否在同一批并行完成，并在首份正式补丁中一起采纳。耗时记录区分整题和 Worker 批次。Token 比例按同题同轮配对。

`single` 对照衡量完整使用流程的差异。`worker_sequential` 与 `worker_parallel` 的委派要求相同，分别限制同时运行一名和三名 Worker。命令中的策略列表可加入串行组，以测量固定分工下的并发收益。`worker_auto` 可以单独衡量主 Agent 是否会选择委派。V2 评测清单继续对应此前成绩。
