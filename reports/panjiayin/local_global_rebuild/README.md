# local/global 对照的重建

`../local_global/` 的原始执行脚本没有找回（见该目录的 sources.json）。这里用
`scripts/panjiayin/reproduce_local_global.py`，按存档里记录的协议重写了一份脚本，并逐项对比：

```
python scripts/panjiayin/reproduce_local_global.py --out <新目录> --compare reports/panjiayin/local_global/summary.csv
```

结果：24 行、240 个数值，**全部一致**（compare.json 中 mismatches 为空）。几何量的容差为 1e-6 mm；
残差在 1e-11 到 5e-5 mm 之间，属于数值噪声，只检查两边是否都小于 1e-3 mm。
存档 CSV 的 `max_abs_residual` 一列是科学计数法（如 1.47e-09），所有被接受的结果都满足约束。

这份重建只是补全了缺失的执行脚本，**没有新增实验**。
