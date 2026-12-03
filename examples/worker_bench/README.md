# Worker 并行评测题库

这套题库有四道多模块修复题。每个独立修复组涉及两份源码，组与组之间没有导入依赖。隐藏验收位于样例仓库之外。

| 题目 | 独立工作组 | 每组的修复目标 |
| --- | --- | --- |
| p01_reports | 活动报表、工单 SLA、用量配额 | 区间裁剪和累加、营业时段合并和阈值、按账户聚合后按块计费 |
| p02_feeds | 商品、传感器、订阅三个导入源 | 整数分与版本选择、单位换算与有效采样、地址归一化与退订优先 |
| p03_fulfillment | 发货分批、退货退款 | 目的地分组和容量上限、分摊尾差和跨记录累计 |
| p04_documentation | 目录生成、站点内链接检查 | 围栏与重复 slug、相对路径解析与锚点去重 |

三个比较组分别回答不同问题。

| 策略 | 执行规则 |
| --- | --- |
| single | 主 Agent 直接处理，Worker 工具关闭。 |
| worker_parallel | 并发上限 3。评测提示要求按声明的文件组派修复 Worker，用 `required_files` 指定各组必须修改的文件。主 Agent 在首份正式补丁中采纳同批候选，评测记录实际修复 Worker 的重叠。 |
| worker_auto | 并发上限 3，使用与 single 相同的原始任务描述，主 Agent 自己决定是否调用 task。直接修复和委派修复使用同一份独立验收。 |

在 RepoPilot 根目录运行完整题库，三组每轮共 12 次任务运行。

```powershell
$root = (Get-Location).Path
$suite = Join-Path $root 'examples\suite_worker_parallel_v2.json'
$out = Join-Path $root "evaluation-results\worker-v2-$(Get-Date -Format 'yyyyMMdd-HHmmssfff')"
repopilot check-worker-suite --suite $suite
repopilot evaluate-workers --suite $suite --output $out --strategies 'single,worker_parallel,worker_auto' --runs 1 --approve-patches --trust-tests
```

试跑可以使用 `suite_worker_parallel_v2_pilot.json`，只跑 `p01_reports`，三组共 3 次任务运行。评测器在独立副本上审批允许的补丁并跑验收。报告计算各策略的代码成功率、委派率、批次耗时和整题耗时。相对单 Agent 的耗时和 Token 比例按同一题、同一轮配对，Token 比例只使用两组都上报用量的配对。需要进一步区分委派开销和并行收益时，可以额外比较 `worker_sequential` 和 `worker_parallel`。
