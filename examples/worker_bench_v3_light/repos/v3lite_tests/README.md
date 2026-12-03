# 门店履约回归测试

给现有的包装费和待取订单新增两份测试。使用标准库 `unittest.TestCase`，同时支持用 pytest 运行。

- `tests/test_fees.py` 调用 `store.fees.packing_fee_cents`。每箱最多装四件、每箱收费 250 分，五件商品应产生两箱的费用。测试至少能发现把箱数向下取整的回归。
- `tests/test_pickups.py` 调用 `store.pickups.pickup_order_ids`。输入每项是订单编号和是否就绪，只保留就绪订单且去重，按首次就绪的输入顺序输出。测试至少能发现重复的就绪订单被重复输出的回归。

只改这两个测试文件。原实现上的测试应通过。验收还会为每个模块分别引入上述一种行为退化，检查测试是否能发现它。
