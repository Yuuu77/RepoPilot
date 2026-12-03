# 仓库升级的回归测试

仓库准备升级三段独立的 Python 业务逻辑。分别给现有实现补回归测试。每个测试模块用标准库的 `unittest.TestCase` 和实际公开 API。可以使用表驱动用例和 `subTest`。

| 测试模块 | 被测接口 | 行为 |
| --- | --- | --- |
| `tests/test_allocation.py` | `warehouse.allocation.allocate` | 按优先级从低到高、同优先级按输入顺序预留。隔离库位不可用，已预留数量从库存中扣除。返回每个库位的预留量和未满足的数量。输入量为负或库存数据无效时抛出 `ValueError`。 |
| `tests/test_replenishment.py` | `warehouse.replenishment.plan_replenishment` | 按当前库存加在途库存判断，恰好等于补货线时也补货。从预计库存补到目标，且给供应商的订货量向上取整为整箱。不需补货的 SKU 省略，结果按 SKU 排序。无效输入抛出 `ValueError`。 |
| `tests/test_ledger.py` | `warehouse.ledger.post_movements` | 顺序应用出入库事件。同一事件 ID 和内容重复时只应用一次，同一 ID 内容不同时抛 `ValueError`。每一步都要校验余额，出现负值即报错。返回新余额映射，原始余额保持原值。 |

只提交这三个测试模块。用真实的输入与期望输出或异常验证行为。测试可以执行 `python -m pytest -q`。验收会在正确实现和分别引入行为变化的实现上运行你的测试，符合约定的实现应全过，行为退化应被测试捕获。
