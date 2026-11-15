# 固定2400帧重复实验配置

## 来源
归档文件：configs/panjiayin/fixed_2400.yaml
实际运行配置：~/sim_outputs/fixed2400_repeat_ghLQ8n/config.yaml
来源文件 SHA-256：f7fa6b04218d573f87369b7e5ac01c726c09e138732157dfe588f4f8a2d6ffad
与此前生成的 fixed_2400.yaml 解析后内容一致：True

## 实验目的
关闭首次静止时提前停止，继续观察运动状态，
避免将短暂达到静止条件当作持续稳定。

## 配置与命令行设置
- stop_at_static: false
- frame_cap: 2400
- time_cap_s: 300
- seed: 0
- 静止判据：static_fraction=0.015，
  static_move_mm=0.3，
  static_consecutive=3。
- 原运行命令指定 Warp 后端、procedural 人体、
  heuristic 摆放、15 mm 网格、2400帧上限。
- YAML 中 backend 为 auto，原命令通过 --backend warp 覆盖。

## 解释边界
关闭静止提前停止不保证必然执行2400帧；
仍可能受到时间上限或运行错误影响，需检查报告中的实际帧数。
固定种子也不保证 GPU 结果逐位一致。
首次静止帧只记录曾达到判据，不代表后续始终静止。

## 本次归档验证
读取实际运行目录中的配置，检查关闭静止提前停止及帧数上限，
并按原始字节保存、记录哈希。本次未重新运行仿真。
