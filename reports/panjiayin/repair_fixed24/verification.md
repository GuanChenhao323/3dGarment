# 仿真汇总数据核对记录

## 工具
scripts/panjiayin/verify_simulation_summary.py

从仓库根目录运行：
    python scripts/panjiayin/verify_simulation_summary.py --root /原始实验目录 --summary reports/panjiayin/repair_fixed24/summary.csv

原始实验目录为：
~/sim_outputs/repair_fixed24_fUu1fX

工具仅依赖Python标准库，不启动仿真，不修改输入文件。
核对失败返回非零退出码。

## 核对范围
检查8个案例各3次重复，共24条记录，组合无缺失或重复。
每次运行实际帧数均为2400。
逐项比较以下7个字段，共168项：
- 实际帧数
- 首次静止帧，包括空值
- 平均缝线误差
- 最大缝线误差
- 自相交边数量
- 人体内部边中点数量
- 超出穿透容差的边中点数量

## 实际验证结果
1. 真实数据：24次运行、168项仿真数值全部匹配。
2. 错误数据检查：在临时CSV副本中，将第一行平均缝线误差改为999。
   工具返回退出码1，并指出seam_mean_mm不匹配。
3. 临时文件由测试程序清理，原始CSV未修改。

## 解释边界
这是CSV与原始JSON报告之间的一致性核对，
没有独立重算仿真指标，也不代表仿真质量合格。
solver_accepted、solver_reason及几何误差、移动量尚未由此工具核对。
本记录补充README中此前仅根据汇总表整理的验证状态。
