# 工作日志（panjiayin，工作包 B：solver / SewCheck / 编译器）

本日志按日期记录 Pan JiaYing 每天做了什么、得到了什么结果、依据的是哪条决定、服务器上留下了什么，以及下一步做什么。格式参照组长的 `reports/worklog.md`。

- **方法上的决定**一律以组长仓库的 `docs/DECISIONS.md` 为准。本日志只做流水记录，不创造新的方法决定。
- **各实验的正式结论**写在对应实验目录的 README 里，即 `reports/panjiayin/<实验名>/README.md`。本日志只摘录关键数字。
- **时间**统一用美国东部时间（EST，UTC−5）。服务器上的原始记录保留其原有时区，抄录时注明。
- **记录规则**：新的一天在文件末尾追加一节，同一天内按时间先后追加条目。每条尽量写明对应的 commit 和服务器目录。不改写以前的条目；如果发现错误，在当天新增一条"更正"。

## 共同依据
- 组长 11 月 8 日在群里的安排：各自开分支做实验，**不要互相覆盖**，确实不错的部分再合并。
- proposal v5 的 gate 和成功标准，见 `docs/PLAN.md` 和 proposal 表 1、表 6。与本工作包直接相关的是 R3（solver）、R4（编译器与 SewCheck），以及 12 月 4 日的 Solver v1 gate。
- 本分支只新增 `scripts/panjiayin/`、`configs/panjiayin/`、`reports/panjiayin/` 下的文件，不修改 `sewable/` 和共享文档。

## 2026-11-15

> 这一天的实验执行时刻以服务器原始记录为准（时区见服务器日志），这里不补写不存在的时刻。详细记录见组长目录中的 `experiment_tools` 阶段报告和本分支 `reports/panjiayin/README.md` 列出的各份文档。

### 实验执行（合成纸样上的 solver 与 GPU 仿真诊断）
1. 搭建个人环境：Python 3.10.6、NumPy 2.2.6、Warp 1.9.1。通过指定的 28 项 CPU 测试，以及 1 项 NumPy/Warp 对照测试。
2. 38 项初始诊断：bodice、ease 两个合成纸样 × 缝 0 和缝 1 × 2/5/10 mm × 未修复/正确修复/错误规则三种处理。二维结果：正确修复 12/12 被接受；错误规则 12/12 因 `moved_too_much` 被拒绝，拒绝靠的是移动预算，而不是识别出了错误语义。三维部分因摆放错误作废。
3. 定位摆放问题：auto 摆放时衣服从人体脚边持续下落，到第 9599 帧时平均高度约 −760 m。改用 heuristic 摆放后，衣服能在人体高度范围内达到静止。
4. 重复性检查：同一输入重复跑 3 次，首次静止的结果不一致；改用固定 2400 帧后发现，首次静止之后衣服还会重新开始运动。
5. 固定时长对照 24 次：在三维缝线对齐误差上，正确修复没有表现出改善（bodice：干净 1.037，未修复 1.137，正确修复 1.291 mm）。负结果保留。
6. local/global 二维对照 24 次：局部优先动到的未扰动点更少（例如 bodice 缝 0 为 8/22 对 16/22），但单点最大位移更大。

### 归档（11:10–11:30 EST，commit 63a8252 至 7c38756）
1. 把诊断运行器、固定时长配置、重复性和对照结果、两个核对工具、摆放排查和交接总览，分 10 个 commit 推送到 `panjiayin/solver-study`。
2. 当时尚未完成：local/global 实验的执行脚本没有找回；尚未从坐标独立重算残差；尚未在更多独立样本上验证。

### 服务器上留下的内容（个人家目录 `~/sim_outputs/`，未修改共享数据）
`solver_gpu_diagnostic_2hIB93`、`clean_convergence_lxFpZQ`、`placement_check_wwWonz`、`ease_placement_check_rq2Sie`、`repair_comparison_abFRDK`、`repeatability_oVOKxp`、`fixed2400_repeat_ghLQ8n`、`local_global_hkkpgf49`。固定时长 24 次对照的完整目录名待补。

## 2026-11-18

### 15:20 EST 复盘与方向调整（和 Claude 一起审阅）
1. 审阅了 proposal、组长仓库的状态报告和 `docs/solver.md`，以及本分支已有的全部结果。
2. 结论：三维仿真排错属于 XPBD 管线，是 Qu Zichen 的工作包，本人不再跟进。本工作包接下来集中在 solver、SewCheck 和编译器上，目标是 12 月 4 日的 Solver v1 gate 和 11 月 30 日的中期报告。
3. 依据：proposal 的分工表（Sec. 7），以及 `docs/solver.md` 最后一节 "What to profile on real GCD data"。

### 15:30–15:45 EST 核对 local/global 存档
1. 怀疑 `local_global/summary.csv` 的 `max_abs_residual` 一列有 1–9 mm 的异常值。核对后确认**不存在异常**：CSV 里存的是科学计数法（如 `1.47e-09`），是预览时截断字符造成了误读。
2. 用仓库代码重建了这 24 条实验，所有被接受结果的硬残差都在 1e-11 到 5e-5 mm 之间。

### 15:27 和 15:56 EST 连接问题
1. VS Code Remote-SSH 连服务器失败，报错 `kex_exchange_identification: Connection closed by remote host`。
2. 本机 `git clone` 时报 `LibreSSL SSL_connect: SSL_ERROR_SYSCALL`。两个问题都很可能出在本地网络或代理上。
3. 20:06 前已经在 Claude Code 中连上服务器。

### 15:48 EST 记录组长要求
重申组长 11 月 8 日的安排：只在自己的分支上工作，不覆盖他人内容，不合并。本分支所有提交都遵守这一条。

### 16:00–16:29 EST 合成服装修复实验（Claude 在云端执行，未使用服务器）
1. 新增 `scripts/panjiayin/repair_study.py`：参数化合成服装 4 类各 50 件（bodice、bodice_ease、skirt、mirror），对比 B0/B1/B2/GN_global/GN_local 五种方法，并设错误声明组（4 种改法）。残差全部独立重算；带 `--selftest` 自检。
2. 新增 `scripts/panjiayin/reproduce_local_global.py`：重建 11 月 15 日的 24 条 local/global 对照，和存档**逐格比较 240 个数值，全部一致**。原来"执行脚本未找回"这一项至此完成。
3. 16:20 commit `2b728ec`（脚本和配置）。用这个 commit 重新生成结果；同一种子共跑了 3 次，除运行时间外逐格一致。16:29 commit `9d4cec2`（结果），推送到 `panjiayin/solver-study`。共 12 个文件，全部是新增，全部位于 panjiayin 目录下。
4. 关键数字（合成服装，不是 GCD；详见 `reports/panjiayin/repair_study/README.md`）：
   - 四种修复方法的硬残差 100% 小于 0.1 mm，T2 全部通过；接受率 B1 为 0.790，其余为 0.935，差别全部来自 5 mm 的移动预算。
   - 局部和全局对比，1,963 对配对中：未扰动点被移动的比例，局部更好 1,366 次、全局更好 2 次；最大单点位移，局部更好 87 次、全局更好 1,339 次。没有一次回退到全局求解。
   - 形状恢复率低，而且和误差大小无关（GN_local 中位数：bodice 约 0.28，mirror 约 0.35，skirt 恰好 0.5）。原因在于长度约束的最小范数解会把修正量分摊到多个变量上。
   - 错误声明：矛盾声明 300/300 被识别为 unsolvable；删掉关系 400/400 被 T0 拦下；plain 改 gather 1.2 有 277/300 被移动预算拦下、23 次漏过；plain 和 ease 互换基本全部漏过。

### 20:09 EST 实验计划
制定了 11/18–11/22 的实验任务书，交给服务器上的 Claude Code 执行。顺序：
- 第 0 步：自检；
- C1：自己采集约 200 件 GCD 服装，限时 2 小时；
- S1：在真实服装上做投影；
- R1：在真实服装上重跑修复实验；
- A1：SewCheck 和编译器；
- A2：编辑实验；
- A3：规模和速度；
- A4：保形投影，可选。

### 服务器上留下的内容
今天的实验全部在 Claude 的云端环境执行，**服务器上没有新增任何内容**。

### 下一步
1. 在服务器上完成第 0 步自检，确认结果和本地一致。
2. 向组长确认：可以用多少 CPU 核；能否只读访问 GarmentCode 目录；自己采集 GCD 小样本是否和他的工作重复。
3. 按任务书执行 C1 → S1/R1 → A1 → A2 → A3。每完成一项，在本日志追加一条，并推送到本分支。

### 21:24 EST 第 0 步：服务器环境与自检（服务器上的 Claude Code 执行）
1. 做了什么：
   - 按任务书第 2 节把 `panjiayin/solver-study` clone 到服务器 `~/3dGarment-solver-study`，所用 commit 为 `52ab981`。
   - HTTPS clone 失败：仓库是私有的，服务器上没有 GitHub 登录信息。改为在服务器上新生成 `~/.ssh/id_ed25519`（原先不存在），公钥由本人加到 GitHub 账号后，用 SSH clone。
   - 旧目录 `~/3dGarment-panjiayin`（停在 `7c38756`）未改动。
   - 仓库内设置了本地 git 身份（user.name=panjiayin），未设置全局配置。
   - 已与师兄确认，可以在服务器上使用自己的 AI 工具。
2. 关键数字（环境：Python 3.10.6、NumPy 2.2.6、Warp 1.9.1；`sewable` 从本 clone 导入）：
   - 8 个测试文件：109 passed、1 skipped，与预期一致。
   - `repair_study.py --selftest`：bodice、bodice_ease、skirt、mirror 四类都为 ok。
   - `reproduce_local_global.py` 与 `reports/panjiayin/local_global/summary.csv` 对比：24 行，0 mismatching cells。服务器结果与本地没有差异。
3. 依据：任务书第 0 步（第 2 节）。
4. 对应 commit：自检用的代码为 `52ab981`；本条记录单独 commit。
5. 服务器上留下的目录：`~/sim_outputs/lg_check_1795055071/`（`summary.csv`、`compare.json`）。
6. 异常：
   - HTTPS clone 失败，原因同第 1 条。
   - `/home/nvme04/guanchenhao/GarmentCode` 没有读权限（Permission denied）。
   - `/home/nvme04/datasets/` 顶层不能列目录，`/home/nvme04/datasets/garment/garmentcode-v2/` 可以读。
   - 以上影响 C1，按任务书改用公开 GarmentCode 的备选方案前需要先确认。
7. 下一步：C1 准备（限时 2 小时）。确认 GarmentCode 的获取方式，写 `configs/panjiayin/harvest_pilot.yaml`，跑 `check-targets`，试采 20 件。

## 2026-11-19

### 05:54 EST A1–A3：Codex 通过 SSH 执行
1. 复用 d95fd55 的服务器自检；工作树干净，未重复跑旧实验。只运行单线程 CPU，未用 GPU；共享源码未修改。
2. A1：200件合成服装，0执行错误，T0/T1/T2/T2g/T3及独立audit均200/200。缝份profile及3mm间距200/200；弦误差189/200达0.1mm，最大约0.115627418mm（加密采样复核）。
3. 坏纸样：缺失关系T0 200/200 fail；10mm缝线扰动T2 200/200 fail；微小线段T1 200/200 warn。300mm spike注入未产生小于20度尖角，因此不能称为漏检；111/200产生不大于45度告警角。
4. A2：200件、800个编辑任务、三方法共2400条。GN/B1/B2严格残差及固定点成功均783/800；17个共同失败是镜像下摆编辑与未改的主片尺寸冲突。B1额外19个body任务超移动预算，接受率764/800。body测试添加明确的合成measurement identity表达式，不是真实人体拟合。
5. A3：1/2/4/8/16件不连通bodice，46–736自由变量、8–128约束行；两方法50/50次接受。16件p95：local 0.182288s，global 0.0766634s。重复仅用于计时，不作独立样本。首轮缺少约束行数，修正记录后重跑；原目录保留。
6. 依据：任务书A1/A2/A3。生成代码commit：A1 f485179，诊断 e56614f，A2 ca06b4b，A3 2dcc847；各manifest均git_dirty=false。
7. 服务器目录：/home/nvme04/panjiayin/sim_outputs/a1_full_1795085364; /home/nvme04/panjiayin/sim_outputs/a1_diagnostics_1795085549; /home/nvme04/panjiayin/sim_outputs/a2_full_1795085483; /home/nvme04/panjiayin/sim_outputs/a3_full_1795085591。DXF、garments、raw.jsonl、tasks.json留在服务器。
8. C1：组长GarmentCode无权限，已用公开GitHub SSH获取d449629到个人目录；继续安装独立依赖、check-targets和20件试采。HTTPS完整/过滤clone下载慢，已终止本任务启动的下载，残留目录保留。

### 10:40 EST C1：依赖与20件试采
1. 公开GarmentCode d449629，pygarment 2.0.2，独立venv garment_harvest（NumPy1.26.4），11/11 TARGETS通过。使用2个worker，CPU单线程环境变量。
2. 依据任务书C1；代码1e9e6e4，git_dirty=false。20件hooks成功，0错误，1拓扑隔离，可用19；缝线覆盖585/585，21/585缝线残差>3mm（包含隔离样本）。
3. 固定seed0从garments_5000_0/default_body抽200件，试采是前20件；不是冻结划分。共享原数据只读。
4. 服务器目录：/home/nvme04/panjiayin/sim_outputs/c1_pilot_1795102819；独立依赖源码在个人GarmentCode-pilot-ssh。
5. 下一步：同一预定200件正式采集，继而S1/R1。20件与200件重叠，不计作220个独立样本。

### 10:43 EST C1：200件正式个人子集完成
1. 依据任务书C1，代码f36aec9，git_dirty=false。200件全部hooks采集，0错误，6拓扑隔离，194件可用于S1。约束：seam_equal4897、ease473、mirror680、dart42、dimension1062、gather1063。
2. 缝线覆盖6375/6375；存储几何残差>3mm为289/6375（约4.53%，包含隔离样本），p95=2.616256mm，最大193.713439mm。不能直接与组长冻结数据数字比较。
3. 服务器目录：/home/nvme04/panjiayin/sim_outputs/c1_full_1795102859，采集输出在harvest/。原始数据未修改；独立采集使用2worker。
4. S1两件接口试跑接受2/2；R1单件接口试跑20个jobs完成，无执行错误。只作为开发验证，不与正式样本数叠加。
5. 下一步：194件S1；A1真实几何扩展；S1接受子集上的R1和A2。

### 10:46 EST S1：真实个人子集投影完成
1. 依据任务书S1，代码84adc02，git_dirty=false；194件未隔离样本，170接受（87.63%）、23超5mm位移预算、1不可解，无执行错误。
2. 接受的170件T2全部通过；全体运行时间p50=0.034251s，p95=0.424797s，最大9.159651s，不能声称所有样本均小于1秒。
3. 全体最大位移中位数0.923086mm，p95=19.721136mm（含被拒绝结果）；接受与拒绝分开分析，保留负结果。
4. 服务器目录：/home/nvme04/panjiayin/sim_outputs/s1_full_1795103020；accepted/含170件投影结果供R1/A2。
5. 下一步：R1完整修复设计和A2原始表达式编辑；A1真实原始几何检查正在运行。

### 15:40 EST R1 / A1真实扩展完成；S1边界补充及A3图
1. 任务书R1：170个S1接受输出中，165个通过导出后独立硬残差<0.1mm筛查；5个JSON重载后残差0.101062–0.186648mm，均有缝线，具体ID和数值在real_analysis/repair_exclusions.csv。保留原输出，未静默替换或算作修复成功。代码c22e98a，git_dirty=false。
2. R1真实修复：每方法1980条，GN_local接受1501/1980、硬残差通过1949/1980；GN_global接受1497/1980、硬残差通过1947/1980；B2接受1534/1980。GN_local/GN_global恢复率中位数均约0.5，未扰动点移动比例中位数0.134983/0.207547；这是S1投影几何作为参考，不是原始GCD真值。合计11220条、0执行错误。与合成结果并排报告，不能将不同样本总体作配对效果比较。
3. 错误声明：330个contradiction均solver_unsolvable；drop_relation为321个T0拦截、4个不可解、5个accepted_undetected；gather_for_plain有35个漏过，intent_swap有283个漏过。位移预算拦截不代表识别语义错误。合成错误组200条skip（无可用注入目标）保持单列，不当成功或漏检。
4. 任务书A1真实：194件、0执行错误。T0/T2g/独立DXF audit/profile均194/194；T1=139、T2=105、T3=113、弦误差=165、3mm间距=95（分母均194）。生成代码见compile_check_real/manifest.json，git_dirty=false。独立读回成功不意味着制造检查全部成功，未修改共享编译器。
5. 补充S1：170接受中SPR仅133；T1失败涉及spike32件、degenerate_edge6件，有重叠。原T2失败89件中88件输出T2通过（包含预算被拒绝输出，不等于接受）。全体194件中152件输出SPR通过，但其中部分超预算。仅1/194出现硬约束满足而软残差>0.1mm，不据此断言因果冲突。650个mirror setup记录消元成功。逐件失败表保留family与reason。
6. 任务书A3：真实194件runtime-vs-free-variables散点图及合成1/2/4/8/16件计时图已生成并目视检查，PNG/PDF和原始CSV可复现；分析代码e12e189，git_dirty=false。未做线性求解器内部耗时拆分或max_step参数扫描，明确未测项目。
7. 服务器目录：/home/nvme04/panjiayin/sim_outputs/r1_full_1795103184；/home/nvme04/panjiayin/sim_outputs/a1_real_full_1795103045；/home/nvme04/panjiayin/sim_outputs/real_analysis_1795120742。大体积JSON/JSONL/DXF仅留服务器。
8. 下一步：A2真实170件正在/home/nvme04/panjiayin/sim_outputs/a2_real_full_1795120633运行，代码c22e98a；完成后归档、核查错误与不支持的任务类型、推送个人分支。

### 15:50 EST A2真实完成、导出精度诊断及本轮小结
1. 任务书A2：170件、272个编辑任务、816条三方法记录，生成代码c22e98a，git_dirty=false。按方法核对任务数和唯一性，无缺行或重复方法任务。
   - GN_local：严格成功251/272，接受221/272，运行异常0，p95=2.5447s，max=6.22702s。
   - B1：严格成功209/272，接受187/272，运行异常0，p95=1.15992s，max=1.86564s。
   - B2：严格成功258/272，接受224/272，运行异常0，p95=11.8109s，max=29.4049s。
2. 实际任务覆盖：lengthen_sleeve=0/170；widen_hem=0/170；gather_ratio=102/170；body=0/170；vertex=170/170。未添加合成人体表达式。未支持类型不伪造任务；失败按原分母保留。严格编辑区域外位移尚未定义，现有位移是整件纸样除固定点，不能冒称该专门指标。
3. 导出异常已定位：5个S1病例重新求解后内存硬残差为0.000082–0.014983mm，默认四位小数JSON回读为0.101062–0.186648mm；只改诊断序列化为完整精度时5/5恢复到内存残差。代码dd8d4f3，git_dirty=false。共享Pattern.to_json未改，原实验未覆盖，R1仍是165件，A2仍是原170件导出输入。
4. A1补充定位：真实194件的81件T3失败均包含cut_geometry（重复点或轮廓自交）；层间通过率有重叠，不可将失败数直接相加。原始逐项报告留在a1_real_full/raw.jsonl。
5. 本轮汇总脚本257d727，git_dirty=false；experiment_completion/summary.md列出C1/S1/R1/A1/A2/A3可用于报告的数字、生成commit和未达标项。A4为可选，未执行；无generator输出，S2未执行；商业CAD、仿真、实物缝制未测。
6. 服务器上留下的内容：/home/nvme04/panjiayin/sim_outputs/a2_real_full_1795120633（edits.csv和tasks.json）；/home/nvme04/panjiayin/sim_outputs/export_precision_1795120879；/home/nvme04/panjiayin/sim_outputs/completion_report_1795121394。所有原始运行日志与失败样本保留；未用GPU，未修改共享sewable代码或写共享数据。
7. 下一步：将上述证据用于中期报告；共享序列化精度、切割轮廓、弦误差与T1几何失败需要后续修复。依据任务书第1节，共享代码修改需另行确认，本轮实验和日志已完整归档，不将负结果当作通过。

### 15:50 EST 补充：A2真实身体尺寸适配对照
1. 依据任务书A2，检测到原始170件约束图均缺measurements，但纸样meta.body存在真实尺寸，116件有expr。新增个人适配复制真实尺寸；原生design字典导致数值兼容错误，再单独用现有v数值解包作对照。共享代码、原始结果和表达式均未修改。
2. body_edit_native/GN_local：严格成功0/116、接受0/116、执行异常116/116；生成commit 68f26a5，git_dirty=false；目录/home/nvme04/panjiayin/sim_outputs/body_real_full_1795121131。
2. body_edit_native/B1：严格成功0/116、接受0/116、执行异常116/116；生成commit 68f26a5，git_dirty=false；目录/home/nvme04/panjiayin/sim_outputs/body_real_full_1795121131。
2. body_edit_native/B2：严格成功0/116、接受0/116、执行异常116/116；生成commit 68f26a5，git_dirty=false；目录/home/nvme04/panjiayin/sim_outputs/body_real_full_1795121131。
2. body_edit_compat/GN_local：严格成功62/116、接受62/116、执行异常54/116；生成commit 9632262，git_dirty=false；目录/home/nvme04/panjiayin/sim_outputs/body_compat_full_1795121208。
2. body_edit_compat/B1：严格成功61/116、接受46/116、执行异常54/116；生成commit 9632262，git_dirty=false；目录/home/nvme04/panjiayin/sim_outputs/body_compat_full_1795121208。
2. body_edit_compat/B2：严格成功62/116、接受62/116、执行异常54/116；生成commit 9632262，git_dirty=false；目录/home/nvme04/panjiayin/sim_outputs/body_compat_full_1795121208。
3. 54件无尺寸表达式，不伪造；原始170件均无hem角色，袖长与下摆真实编辑未覆盖。两轮body是相同样本的兼容性对照，不能当新增232件服装。全部异常保留，汇总见experiment_completion/summary.md。
4. 下一步：共享接口修复与中期报告；本轮可执行实验全部结束，保留未达标项。
5. 兼容对照每方法54个异常均为表达式超过500字符；GN_local实际求解的62件中11件软残差>0.1mm，硬约束成功不等于全部身体尺寸目标满足。

## 2026-11-20
### 05:56 EST A2语义补全及用户批准的P1/P2修复
1. 依据任务书A2，新增GarmentCode接口映射。初始严格几何一致控制：170件中71件因重建坐标差异被排除，袖长覆盖0、下摆63；完整保留该负结果，代码51c1592，git_dirty=false，目录/home/nvme04/panjiayin/sim_outputs/semantic_full_1795171262。
2. 核查发现这些几何漂移在C1原始记录中已存在，D-009基于拓扑转移标签。后续采用拓扑/边顺序/缝合对一致，并要求最大重建偏差复现原C1记录（差<1e-5mm）；不替换原几何。170件映射均通过，68件有袖片纵向边，117件有终端自由底边；代码42a9a4e，目录/home/nvme04/panjiayin/sim_outputs/semantic_topology_full_1795171549。原始pygarment出现gimbal-lock警告，两轮均保留；对应拓扑和几何复现检查通过。
3. 新任务定义为选定袖片纵向边/下摆单边弧长+10mm，与benchmark边长编辑一致，不冒称整体袖长或整圈围度。新增“目标边支持点之外”和“目标面板之外”两个明确位移掩码。合并原272个缓存vertex/gather任务，170件共457个任务、三方法预期1371条，2worker；目录/home/nvme04/panjiayin/sim_outputs/region_full_1795171772，生成7e9fe0f，git_dirty=false，正在运行。旧任务重放只补新指标，不增加独立样本数。
4. 共享代码审批：用户先询问是否影响他人，核实源码实路径为个人检出目录、分支panjiayin/solver-study；随后用户明确“我批准修改”。仅批准P1/P2，未改公共环境、main、编译器或几何接受规则。方案见shared_change_proposal/README.md。
5. 表达式盘点：116件有820个表达式，54件中69条超过500字符；最长1112字符、最多370个AST节点、深度18，21条含静态下标。代码0aefa82，目录/home/nvme04/panjiayin/sim_outputs/shared_issue_inventory_1795171400。
6. 已按批准实施P1/P2，代码a88b532：Pattern.to_json/save新增precision=None无损模式，旧默认4位保留；body基准缺measurements时读取真实meta.body；设计参数v只在求值副本解包；表达式限4096字符/1024节点/64层，静态字符串字典下标只允许body/design根，继续使用白名单解释器。新增回归与原计划测试共113 passed、1 skipped（14.05s）。
7. P1全170件重新求解与JSON回读：接受170、内存硬约束通过170、无损回读通过170、旧模式通过165；无损最大坐标差0mm、硬残差差0mm。生成a3a6cb5，git_dirty=false；/home/nvme04/panjiayin/sim_outputs/p1_precision_full_1795172085。新accepted/只供后续工作，未覆盖旧R1/A2输入。
8. 下一步：完成region_full和P2原116个缓存body任务复测；P2目录/home/nvme04/panjiayin/sim_outputs/p2_body_full_1795172102。保留所有异常、软残差与接受率，再归档推送。

### 06:19 EST A2五类编辑证据补齐、区域外位移与P2复测完成
1. 任务书A2补测完成：170件、457个vertex/gather/袖片纵向边/下摆边任务，共1371条三方法记录，0执行异常。袖长68任务：GN_local66、B1 7、B2 68严格成功；下摆117任务：GN_local117、B1 84、B2 117严格成功。其余vertex170、gather102为原任务重放，不计新增独立样本。
2. 目标边支持点之外、目标面板之外位移都已测量；分全体与接受结果，另按两方法共同接受任务配对比较。例：袖长GN_local全体目标边外平均位移的中位数0.299191mm，B2为0.320607mm；下摆相应为0.0000061841/0.0194226mm。拒绝输出的大位移保留；不以失败的“不动”作为保形优势。指标和缺失值定义见edit_regions/README.md。
3. 原272个vertex/gather任务的816条方法记录，成功/接受/原因及硬残差、软残差、固定点误差、整体位移5个字段核对0差异（数值容差1e-9），说明补指标没有改变旧任务结果；计时受并行环境影响，不逐值比较。
4. 区域实验生成7e9fe0f，git_dirty=false，/home/nvme04/panjiayin/sim_outputs/region_full_1795171772；进程在共享修复前已载入原模块，测试仅含非body任务。分析生成6f78402，/home/nvme04/panjiayin/sim_outputs/edit_completion_1795172418。采集重建与solver分别使用原harvest/solver环境。
5. P2同一116个缓存body任务（348条）复测，生成a3a6cb5，git_dirty=false：三方法0接口异常；GN_local/B2严格成功与接受均116/116；B1严格成功110/116、接受87/116。硬软残差都<0.1mm：GN_local76/116、B1 109/116、B2 55/116。软目标仍有失败，不能称身体尺寸完全达成。目录/home/nvme04/panjiayin/sim_outputs/p2_body_full_1795172102。旧54个长度异常已消除，原生输入不再需要个人字典适配。
6. 个人gt_projection.py已显式使用precision=None，记录json_coordinate_precision，提交762dcf1；旧输出与对应旧提交保留。P1/P2共享修改已通过113 passed、1 skipped，没有额外改变solver或编译器算法。
7. 更正此前A1失败类别表述：81件真实T3失败的161个失败块，实际是164条<0.01mm连续短段（checker称duplicate），proper self-crossings为0；不是已证实存在自交。不对未检查的接触/共线重叠作保证。代码4d79930，git_dirty=false，/home/nvme04/panjiayin/sim_outputs/cut_failure_inventory_1795172271。
8. 下一步：A1短段、弦误差、间距和S1几何有效性仍待处理；P3/P4不属于已批准P1/P2，尚未修改。A4可选探索尚未执行。本次补测和批准修复完成，报告edit_completion_1120/summary.md已列出仍未达标项。

### 06:22 EST A1后续定位及P3a待确认方案
1. 独立重读原DXF，164个短段中162个长度精确为0，2个为0.009999999999999787mm（0.01mm浮点边界）。生成e2774ac，git_dirty=false，目录/home/nvme04/panjiayin/sim_outputs/dxf_short_segment_audit_1795173698。
2. 新P3a方案：写出layer-1闭合轮廓时去除按实际输出精度重合的相邻顶点；T3保持0.01mm含义并加1e-9mm数值容差；验证194真实+200合成。未改弦误差、3mm间距、solver几何规则。方案在dxf_short_segments/PROPOSAL.md。
3. P3a尚未获批或实施。P1/P2及A2补测已完成并推送；下一步等待用户对这项新的共享代码修改确认。

### 2026-11-20 11:42 EST 前三项实验完成与批准的P3a修复
1. 用户明确批准P3a，并要求其他共享代码修改仍先确认。修改仅发生在个人检出/分支panjiayin/solver-study；P3b/P4未实施，没有改main或公共环境。P3a代码8bbc058：闭合layer-1 DXF轮廓按实际写出精度合并相邻重合点，负零归一、首尾处理、少于3个不同点报错；T3的0.01mm比较加1e-9mm浮点容差。未改0.1mm弦误差和3mm间距标准。
2. P3a回归122 passed、1 skipped（16.93s），输出three_priorities_1120/regression_tests.txt。一次重定向到/tmp/panjiayin_p3a_tests.log被权限拒绝，测试未启动；改用个人sim_outputs目录后完成。最新用户消息后本地网络权限重置导致一次SSH Operation not permitted；重新取得本轮网络权限后恢复连接，服务器实验未中断。这些是操作异常，不计为实验样本错误。
3. 编辑SPR重放：170件、573个缓存任务、三方法1719条记录，0执行异常。代码e30019c，git_dirty=false，目录/home/nvme04/panjiayin/sim_outputs/edit_spr_full_1795181750。对旧1371区域+348身体编辑记录核验成功/接受/原因和4项数值，0差异。GN_local硬约束严格成功550/573，加SPR后381/573，同时硬软满足+SPR为331/573；B1相应410/292/291，B2为559/381/315。GN_local原SPR通过变失败40次，新位置失败54次；包括编辑后不可行的缝合检查，不全部归因几何破坏。每类与新/旧缺陷分类均归档，详细JSONL留服务器。
4. P3a固定原输入复测：194真实+200合成，0执行异常，生成8bbc058、git_dirty=false。真实T3从113/194升至194/194，合成仍200/200；两组独立DXF审计均全部通过。394件独立重读零长度切割段0、低于0.01−1e-9mm短段0，仍有2个浮点阈值边界正确接受。真实弦误差165/194、间距95/194；合成弦误差189/200、间距200/200，全部与旧结果一致，剩余不达标未掩盖。目录/home/nvme04/panjiayin/sim_outputs/p3a_real_1795182030、/home/nvme04/panjiayin/sim_outputs/p3a_synthetic_1795182030。
5. 求解器验收：194原C1纸样，同输入两次求解完整几何、残差、状态/迭代/不可解ID完全一致194/194；首次接受170，均再次求解完全不变170/170。全部输出再次求解完全不变193/194；唯一变化KQTKIXUCPQ首次因移动9.285874479mm超预算被拒绝，再次求解最大坐标分量变化0.367250776mm。第二次预算重置不能洗掉第一次失败，详见resolve_case.md。首次接受170件中SPR通过133，37件几何缺口仍在；全部194件T2通过193。代码9ae1fcf，git_dirty=false，0执行异常，目录/home/nvme04/panjiayin/sim_outputs/solver_acceptance_full_1795182131。
6. 汇总分析生成dcdb33b、git_dirty=false，目录/home/nvme04/panjiayin/sim_outputs/three_priority_analysis_1795192851。报告three_priorities_1120保存对照、分类、失败案例、不可解约束ID和输入哈希；所有旧输出保留。原始DXF/完整检查报告留服务器，各汇总CSV和manifest提交个人分支。本次前三项运行/验证完成，不表示整份proposal或所有质量标准完成。
7. 后续共享问题：P3b弦误差/3mm间距、P4几何验收与软目标仍未解决；需先提供具体修改方案并获用户确认，当前未做任何额外共享修改。

### 2026-11-21 06:55 EST 已批准P3b-1/P3b-2/P4a/P4b实施与完整复测归档


P3b-1 c17d2df；P3b-2 5f3a7b5；P4a 7add2ba；P4b 2533900；候选步性能优化7f93f74。新模式显式启用，旧模式仍默认；仅个人分支，无公共环境或拓扑修改。

#### 编译
| 模式 | 真实弦误差通过 | 真实弦误差+间距同时通过 | 合成弦误差+间距同时通过 | 真实拒绝 |
|---|---|---|---|---|
| 旧模式 | 165/194 | 83/194 | 189/200 | 0 |
| 仅误差界 | 194/194 | 57/194 | 139/200 | 0 |
| 严格联合模式 | 70/194（其余未导出） | 70/194 | 200/200 | 124/194 |

仅误差界模式394件全部通过0.1mm采样检查、T3与独立审计，但增加的采样点使间距通过数下降。严格模式合成200件全部通过；真实70件同时通过误差、内存/实际DXF间距、T3和独立审计，124件明确spacing_conflict。有限候选搜索/保守误差认证失败不是数学无解证明。真实联合通过数低于旧版83件，不能称整体编译通过率改善。零执行异常；冲突仍计入全体分母。没有移动原设计端点、改拓扑或放宽阈值。

#### 几何修复及完整验收
| 任务 | 原GN严格硬约束成功 | 新GN严格硬约束成功 | 原几何+缝合验收通过 | 新几何+缝合验收通过 | 同时硬软达成的新通过数 |
|---|---|---|---|---|---|
| S1，194件 | 193 | 170 | 133 | 153 | 153 |
| 编辑，573任务 | 550 | 520 | 381 | 495 | 432 |

S1原通过133件全部保留，新增20件通过，仍41件失败。编辑原通过381项全部保留，新增114项通过，仍78项失败。硬约束单项成功数下降，说明几何保护/累计预算约束有代价。通过这里的验收不等于已完成商业CAD或物理制作验证。

原GN/B1/B2共1719条旧任务状态（严格成功、接受、原因）重放0差异。完整复测含新GN共2292条编辑记录，0执行异常。编辑预算按用户确认保留5mm基础值+编辑幅度；S1仍5mm，修复中未重置预算。

#### 重复性与未解决问题
新模式同输入的几何、残差、状态/迭代重复均一致：S1 194/194，编辑573/573。S1已通过153件的输出再次求解全部不变。编辑已通过495项中437项再次求解完全不变，58项不完全一致；这些只是幂等性失败记录，当前没有保存二次坐标差，不能凭这一标志判断变化幅度或宣称已解决。第一次结果用于全部指标，二次求解不用于挽救失败。63个已通过编辑验收的输出仍未同时满足所有软目标。

#### 测试与操作异常
最终回归146 passed、1 skipped。候选步快速失败检查与既有194件完整T1失败集合逐件一致，0差异；最终验收仍使用完整SewCheck。
开发中圆弧端点约3.55e-15mm偏移导致2个精确端点测试失败，改为保留原端点后通过。几何测试夹具先遗漏stitches参数导致4项失败；补齐后2项因无缝线T2未评估而失败，改用有真实缝合关系的夹具后通过，未放宽门禁。Mac tar附带4个资源文件，已仅删除本任务生成的文件并改用Python归档。
旧S1全量运行approved_s1_full_1795202450因候选步完整告警检查开销较高而主动停止；旧部分结果保留、不计最终结果。性能优化仅去除候选步中的告警计算，保留相同T1失败判定；正式S1与编辑在新目录完整跑完。编译运行未中断。网络权限重置后的SSH拒绝已重新授权恢复，没有修改或终止其他人的任务。

后续待研究：124件真实严格编译冲突、41件S1及78项编辑未通过、58项编辑幂等性不完全一致与63项软目标未全满足。超出本次方案的共享修改仍须另行确认。

生成路径：/home/nvme04/panjiayin/sim_outputs/approved_compile_chord_1795202450, /home/nvme04/panjiayin/sim_outputs/approved_compile_strict_1795202450, /home/nvme04/panjiayin/sim_outputs/approved_s1_validated_1795202643, /home/nvme04/panjiayin/sim_outputs/approved_edit_validated_1795202643。代码、汇总、异常及输入哈希归档approved_four_1121，待本次提交推送。
