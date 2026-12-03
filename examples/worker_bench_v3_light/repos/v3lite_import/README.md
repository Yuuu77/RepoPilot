# 库存导入

实现两个可以独立完成的解析器。

| 文件 | 函数 | 输入 |
| --- | --- | --- |
| `csv_import.py` | `parse_csv(text)` | 第一条非空记录为 `sku,quantity` 表头的 CSV。支持标准引号字段。 |
| `jsonl_import.py` | `parse_jsonl(text)` | 每个非空行有一个 JSON 对象，字段是 `sku` 和 `quantity`。其他字段可以忽略。 |

返回按输入顺序排列的 `(sku, quantity)` 元组列表。SKU 去掉首尾空白后转大写，必须是非空字符串。数量接受零和正整数。JSON 中的数量需要是整数类型，布尔值和数字字符串应判为无效。忽略记录之间的空白行，空输入返回空列表，无效输入统一抛出 `ValueError`。

只修改上表的两个文件。用 `python -m pytest -q` 检查公开示例。
