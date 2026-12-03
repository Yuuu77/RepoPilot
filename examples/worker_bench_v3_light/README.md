# Worker V3 轻量并行评测

本套件保留四类任务。每题两个独立子任务，每个子任务有一份交付文件。题面直接给出入口、文件和验收要求。单 Agent 与并行组使用相同题面、公开样例及交付范围。强制并行组各派一名 Worker，主 Agent 汇总两份候选并提交验收。

| 题目 | 两个独立子任务 | 验收 |
| --- | --- | --- |
| `v3lite_import` 功能开发 | 写 CSV 和 JSON Lines 两个小解析函数 | 核对库存记录、顺序和无效输入 |
| `v3lite_bugfix` 故障修复 | 修复库存提醒的等于阈值和发货的等于截单时刻 | 公开测试复现两个边界，隐藏测试检查正常分支 |
| `v3lite_trace` 查代码 | 读配送报价与退款计算的两份入口源码，各写一份 JSON | 每份报告核对调用顺序和两个样例结果 |
| `v3lite_tests` 写测试 | 测包装费向上取整和待取订单去重 | 在正确实现上通过，在对应回归版本上出现失败 |

在 RepoPilot 根目录运行。两组每轮共八次任务，结果目录按时间戳命名。

```powershell
$suite = 'examples/suite_worker_parallel_v3.json'
$out = "evaluation-results/worker-v3-light-$(Get-Date -Format 'yyyyMMdd-HHmmssfff')"
repopilot check-worker-suite --suite $suite
repopilot evaluate-workers --suite $suite --output $out --strategies 'single,worker_parallel' --runs 1 --approve-patches --trust-tests
```

`Code success` 核对流程、交付范围和独立验收。强制并行的 `Task success` 还核对两个候选的实际并行与首份补丁的采纳。耗时和 Token 可以按同题同轮比较。上一轮 V3 评测对应原始清单。[原始四题](../worker_bench_v3/README.md)
