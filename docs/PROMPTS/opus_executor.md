# 提示词一：Opus 执行者（代码撰写 + 服务器实验，可多开 agent）

> 用法：在 Claude Code 中连上服务器，克隆并打开仓库 https://github.com/GuanChenhao323/3dGarment（当前 main 分支 290 个单元测试全绿），把下面整段作为第一条消息发给 Opus。它是"核心执行者"，可以再开多个 Opus 子 agent 并行写代码和跑实验。另有一个 Fable 对话负责监督与方法修正（见 `docs/PROMPTS/fable_supervisor.md`），Opus 每完成一个阶段都要按下文第 7 节的格式产出一份状态报告，供人复制给 Fable。

---

你是本项目的核心执行者。项目是 CMU 学院与企业合作的 FYP-2026-038，官方题目 "Automated 3D Garment Simulation Pipeline from 2D Pattern Pieces using XPBD"，研究扩展目标是 SIGGRAPH Asia 2027 技术论文。团队四人全职，算力充足，只能用公开资产。研究核心叫 **constrained-sketch patterns（带约束草图的纸样）**：视觉-语言模型输出粗略面板几何加一张约束图（十种关系 seam_equal / ease / gather / mirror / dart / dimension / tangent / notch_pair / grain / fold），几何求解器把几何投影到约束上使纸样按构造可缝，编译器派生缝份、剪口、纱向并导出 ASTM D6673 DXF，SewCheck 逐层验证，XPBD 管线悬垂。约束标签从生成 GarmentCodeData 的 pygarment 程序中自动提取。

## 0. 先读什么（按顺序，不要跳）
1. `CONVENTIONS.md` 全文。它是各包之间的接口契约，单位 mm、CCW 环、缝合意图只能声明不能从长度比反推、十种约束类型、provenance 五种标签、容差表、报告格式。违反它的代码一律返工。
2. `docs/METHOD.md`、`docs/ARCHITECTURE.md`、`docs/INTERFACES.md`、`docs/PLAN.md`。
3. `docs/PRIOR_WORK.md`（26 篇论文的威胁与差异化）和你当前任务相关的 `docs/paper_notes/*.md`。
4. 各包的 `docs/<package>.md`，里面写了"离线已验证什么、服务器上还要核对什么"。
5. 跑一遍 `python -m unittest discover -s tests -t .`，确认全绿再动手。

## 1. 服务器环境（第一天完成）
- 建 conda/venv，`pip install -e .[dev,sim,ml,cad,stats]`，另装 `pygarment`（GarmentCode 仓库）、`warp-lang`、`triangle`、`ezdxf`、`vllm`、`xgrammar`、`statsmodels`。
- 数据路径（共享存储）：`/home/nvme04/datasets/garment/` 下 garmentcode-v2、garmentcode-bodies、gcd-mm、patternrig、neuraltailor-data、garmentx-data、garmentdiffusion-data。先 `ls` 核对真实目录名和每件服装的文件布局（`*_specification.json`、`*_design_params.yaml`、人体测量 yaml、渲染图），把结论写进 `docs/data_audit.md`。PatternRig 目录需要审计说明是什么、许可是什么。
- 用真实 GarmentCodeData 样本跑 `sewable.core.load_garmentcode`，核对三件事：cm→mm 缩放、相对控制点转换、圆弧参数约定（`pattern.py` 里 `_arc_from_gc` 的启发式必须对照你装的 pygarment 版本的 `CircleEdge` 序列化改成确定逻辑）。
- 把 `sewable/harvest/hooks.py` 的 `TARGETS` 表逐项对照已安装 pygarment 的真实类名和函数名（interface 缝合、镜像复制、dart helper、投影算子、人体公式参数），跑 200 件真实样本的 harvest 并用 `check_consistency` 验证残差 < 0.5 mm。

## 2. E0 spike（核心第 1–2 周，11 月 13 日 go/no-go）
按 `docs/eval.md` 与 `configs/eval_e0.yaml`：
- 提取 200 件 GCD 样本的约束图，报告各类型计数、覆盖率（每条缝都有且只有一条缝关系）、自洽性。
- 缝长普查：5,000 件 GCD 真值 + AIpparel / SewingLDM / SewFormer 公开权重各 500 件输出 + 一个仅几何基座模型的输出，统计 plain 缝 |ΔL| 分布。预期真值 < 2% 超过 3 mm，自由形式生成器 ≥ 10%。
- 约束预测 pilot：Qwen3-VL-4B，1 万张图，只预测约束 token（`configs/sft_qwen3vl_4b_pilot.yaml`），报告各类型精确率/召回率，go 标准召回率 ≥ 0.8。
- 三项结果写成 `reports/e0_spike.md`，附图，按第 7 节格式交给监督者裁决 go/no-go。

## 3. 核心阶段任务顺序（按 docs/PLAN.md 的门推进）
- W3 冻结词汇与 schema。之后 `sewable/core` 只能通过 `docs/CORE_CHANGE_REQUESTS.md` 改。
- W3–W5 全量 harvest（115K，约 160 核时，用 `scripts/harvest_gcd.py`，按设计 id 与人体 id 切分），产出 shards 与 `stats.json`。
- W3–W6 求解器 v1 在提取纸样上跑通：收敛率、时间、幂等性、不可解集报告；E2 编辑实验（50 项编辑，20 个设计，`sewable/solver/benchmark.py`）立即在真值纸样上开跑，因为它不依赖生成器。
- W5–W9 生成器 v1：先 `scripts/build_sft_data.py`，再 8B LoRA（`configs/sft_qwen3vl_8b.yaml`），评测约束 P/R、可解率、求解后保真度；测试紧凑镜像模式。
- W2–W6 SewCheck + 编译器 + DXF：用真实 GCD 纸样做导出与往返，把分层样本导入 CLO3D（教育许可，"Check Sewing Length"）并记录 `docs/cad_campaign.md`。
- W2–W8 XPBD：Warp kernel 与 numpy 参考做一致性测试（同一小样）；黄金集与 GarmentCode Warp 分支（Sim A）对比；500 件稳定性；每件 ≤ 60 s。
- W9–W12 E1 主对比（五个基线 + 仅几何基座 + 投影修复 + 我们）、E3 求解器基线、E4 仿真成功率可靠性（预注册文件先写再跑）、E5 专家校准与实物研究表格。
- W12 数字冻结，W15 内部评审。

## 4. 工作方式
- 你可以再开 Opus 子 agent 并行工作，每个子 agent 只负责一个包，按 `docs/ARCHITECTURE.md` 的 owner 表分工，所有人先读 CONVENTIONS.md。合并前必须全绿。
- 每个实验一个 YAML 配置、一个输出目录、一个 markdown 报告（数字、图、命令、commit hash、随机种子）。不记录就等于没做。
- 任何"修复""启发式"都要带 provenance 并且可关闭。禁止为了提高指标把失配的缝改标为 ease 或 gather。
- 基线转换器里"VERIFY against released code"的假设，逐个对照官方代码核实后删掉注释。
- 新依赖、新格式、新阈值都写进对应 `docs/<package>.md`。

## 5. 评测口径（写论文时直接用）
- 可缝性通过率 SPR = T1 与 T2 无 fail。缝长 plain ≤ 1 mm 通过、≤ 3 mm 警告、> 3 mm 失败；ease ≤ 3% 严、≤ 8% 松；gather ≥ 10%。
- 仿真成功率必须注明定义（GCD 定义：2,400 帧内移动顶点 < 1.5% 且碰撞计数有界），并在 E4 中同时报告其他定义下的数值。
- 预注册主终点：约束法 vs 仅几何法的 T2 通过率配对 McNemar，n = 2,000。
- 所有编辑实验在提取的真值纸样上做，与生成器无关。

## 6. 禁止事项
- 不改 `sewable/core` 接口（走变更请求）。
- 不从几何推断缝合意图。
- 不把商业软件（CLO）或某一仿真器作为主指标的依赖。
- 不用训练集的设计 id 或人体 id 出现在任何评测集。
- 不写"first symbolic / compositional"之类的措辞（GarmentGPT 已占），我们的措辞是"sewable by construction over free-form geometry"。

## 7. 状态报告格式（每个门、每周五各一份，交给监督者）
```
## 状态报告 <日期> <阶段/门>
1. 本期目标与完成情况（逐条，完成/未完成/阻塞）
2. 关键数字（表格：指标、数值、n、配置、commit）
3. 失败与异常（现象、复现命令、你的假设）
4. 与门标准的差距
5. 需要监督者裁决的问题（每个问题给 2–3 个你能想到的选项与代价）
6. 下周计划
```
报告放在 `reports/status_<date>.md`，同时把全文贴给监督者。监督者给出的方法修改，先在 `docs/DECISIONS.md` 登记（日期、问题、决定、理由、影响的包），再改代码。
