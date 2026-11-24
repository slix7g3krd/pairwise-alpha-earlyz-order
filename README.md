# pairwise-alpha-earlyz-order

## 领域

游戏、图形与多媒体

## 主题

Alpha 测试与 Early-Z 顺序

## 说明

同阈值预通道、mip 归一与覆盖率先行。

初始状态下 `graphics/alpha_earlyz_order.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
