# 早期合成纸样求解器与 GPU 仿真诊断

## 目的
检查几何修复结果及其后续仿真表现。
仅使用 bodice、ease 两个合成基础案例，不代表真实服装统计。

## 实验设计
每个基础案例包含：
- 1 个 clean 基准。
- 缝 0、1 分别施加 2、5、10 mm 扰动。
- 每个扰动运行 raw、correct、wrong 三组。
共 2 × (1 + 2 × 3 × 3) = 38 个任务。

correct 使用原始约束图。
wrong 将第一条 seam_equal 改为比例 1.2 的 gather；
它不一定对应当前扰动缝。
被求解器拒绝的输出仍进行仿真，仅作诊断。

## 配置
- procedural 人体，15 mm 网格，auto 初始摆放。
- Warp 后端，cuda:0。
- 帧数上限 2400，仿真时间上限 300 秒。
- 子进程超时 600 秒，任务间检查队列 4 小时上限。
- 几何修复移动预算 5 mm，超限按失败处理。
- 其他仿真参数读取 configs/xpbd_default.yaml。
- 单任务独立子进程，顺序执行。

## 运行方法
在仓库根目录、已安装项目依赖和 Warp 的环境中执行：
    python -u scripts/solver_gpu_batch.py --out /绝对路径/新结果目录

运行前用 CUDA_VISIBLE_DEVICES 指定获准使用的 GPU；
将 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS 设置为 1。
输出目录放在仓库外。该命令会启动实验，归档时无需重新运行。
脚本要求 CUDA 可用，不回退到 CPU。

## 输出和完成判断
manifest.json 保存任务列表、部分配置和脚本哈希。
progress.md、progress.json 保存队列状态。
summary.csv 汇总已完成案例。
案例目录保存 solver.json、simulation.report.json、run.log、
纸样与约束、可视化文件、final.npz、done.json 或 failure.json。

必须同时检查队列状态、完成数量和错误数量。
completed 仅表示执行完成。
static/converged 表示达到静止判据，不代表持续稳定或可缝制。
solver_accepted 表示几何求解器接受，不代表仿真质量合格。

## 已发现的局限
1. auto 摆放在此前诊断中出现衣服初始位置偏低、持续下落。
   这些仿真结果用于定位问题；后续 heuristic 实验另行记录。
2. 队列遇到错误会停止，但主程序未显式返回非零退出码。
   不能仅凭退出码或 summary.csv 存在判断全部完成。
3. 几何误差基于顶点和曲线内部控制点。
   单点扰动可能使 p95 为零，应同时检查均值、最大值及残差。
4. manifest 未记录完整源码、依赖、输入和配置哈希。
   相等检查不能保证整个实验环境一致。
5. done.json 存在时跳过案例；复用目录前应检查产物完整性。
   更改代码或配置后应使用新目录。
6. 两个合成基础案例的扰动不构成独立真实服装样本。

## 验证记录
此前服务器队列记录为完成 38/38，程序错误数为 0；
该记录不代表仿真质量通过。
归档前已通过 Python AST 语法解析，本次不重新执行整批实验。

## 后续
单独整理 heuristic 摆放、固定时长重复实验、
修复对照与局部/全局对照，并补充独立约束复核。
