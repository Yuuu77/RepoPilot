# 报价流程追踪

这次评测提交两份 JSON 报告。每条流程只涉及一个 Python 文件。阅读入口和它调用的函数即可计算结果。

| 源文件和入口 | 交付文件 | 用例编号和位置参数 |
| --- | --- | --- |
| `shipping.py` 的 `quote_shipping` | `reports/shipping.json` | `standard_boundary` 对应 `(5000, False)`，`express_boundary` 对应 `(5000, True)` |
| `refunds.py` 的 `quote_refund` | `reports/refunds.json` | `within_window` 对应 `(2599, 14)`，`outside_window` 对应 `(2599, 15)` |

每份报告是一个 JSON 对象，包含以下两个键。

- `call_path` 为 `module.function` 字符串列表。从入口开始，按执行顺序列出此模块内调用的函数。模块名为源文件名去掉 `.py`，例如 `shipping.quote_shipping`。
- `cases` 为对象，恰好包含表中该流程的两个用例编号。每个值填写入口函数对应输入的完整返回值。

提交两份报告并保留源码、说明和测试。
