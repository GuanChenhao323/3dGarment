# 几何修复汇总字段核对

## 工具和使用方式
工具：scripts/panjiayin/verify_geometry_summary.py
依赖Python标准库及同目录下的verify_simulation_summary.py。

在仓库根目录执行：
    python scripts/panjiayin/verify_geometry_summary.py --root /原始几何诊断目录 --summary reports/panjiayin/repair_fixed24/summary.csv

原始几何诊断目录：
~/sim_outputs/solver_gpu_diagnostic_2hIB93

## 检查范围
检查8个案例各3次仿真对应的24行记录，组合完整且无重复。
每行核对5个字段，共120项：
- solver_accepted
- solver_reason
- geometry_error_mean_mm
- geometry_error_max_mm
- movement_max_mm

来源为8份solver.json。
各案例的三次仿真复用同一几何修复输出，
不能将24行记录解释为24次独立几何修复验证。

## 实际验证结果
真实数据：24行、120项字段全部与来源一致。
错误数据：将临时CSV副本中第一行movement_max_mm改为999，
工具返回退出码1，并指出对应字段不匹配。
原始CSV未修改。

## 解释边界
本工具检查记录一致性，没有从纸样坐标独立重算几何误差，
也没有独立复核求解器接受条件或约束残差。
solver_accepted不表示所有制造及可缝性检查都通过。
已查看的correct案例中仍有warn和skip项，不能写成全部检查通过。

仿真字段核对见verification.md。
