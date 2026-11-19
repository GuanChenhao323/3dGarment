"""Package actual completed A2 outcomes and remaining evidence limitations."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
ap=argparse.ArgumentParser();ap.add_argument('--edit',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
src=Path(a.edit);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
assert (src/'summary.md').exists(),'A2 not finished'
rows=list(csv.DictReader((src/'edits.csv').open()));tasks=json.loads((src/'tasks.json').read_text())
m=provenance(sys.argv);m['input_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [src/'edits.csv',src/'tasks.json',src/'manifest.json']}
assert not m['git_dirty'];(out/'manifest.json').write_text(json.dumps(m,indent=2))
summary=[]
for method in ['GN_local','B1','B2']:
 rr=[r for r in rows if r['method']==method];times=[float(r['runtime_s']) for r in rr]
 summary.append(dict(method=method,n=len(rr),strict_success=sum(r.get('success_strict')=='True' for r in rr),accepted=sum(r.get('accepted')=='True' for r in rr),errors=sum(bool(r.get('error')) for r in rr),runtime_p50_s=float(np.median(times)),runtime_p95_s=float(np.quantile(times,.95)),runtime_max_s=max(times)))
write_csv(out/'editing_overall.csv',summary)
coverage=Counter(t['family'] for g in tasks for t in g['tasks']);unsupported=Counter(f for g in tasks for f in g['unsupported'])
write_csv(out/'editing_coverage.csv',[dict(family=f,supported_garments=coverage[f],unsupported_garments=unsupported[f]) for f in ['lengthen_sleeve','widen_hem','gather_ratio','body','vertex']])
fails=[r for r in rows if r.get('success_strict')!='True'];write_csv(out/'editing_failures.csv',fails)
reasons=Counter((r['method'],r.get('reason') or r.get('error','unknown')) for r in fails)
write_csv(out/'editing_failure_counts.csv',[dict(method=m,reason=r,n=n) for (m,r),n in sorted(reasons.items())])
lines=['# 2026-11-19 实验汇总','', '本轮计划内C1、S1、R1、A1、A2、A3的可执行实验已运行并归档。运行完成不等于科学目标全部达标；不支持的编辑类型、负结果和未测指标单列。', '', '## 真实编辑 A2',f'{len(tasks)}件S1接受服装，{sum(coverage.values())}个独立编辑任务（任务不等于独立服装），{len(rows)}条方法–任务记录。保留原始采集图，不添加合成人体表达式。','', '| 方法 | 任务 | 严格成功 | 接受 | 运行异常 | p95秒 | 最大秒 |','|---|---|---|---|---|---|---|']
for r in summary:lines.append(f"| {r['method']} | {r['n']} | {r['strict_success']} | {r['accepted']} | {r['errors']} | {r['runtime_p95_s']:.6g} | {r['runtime_max_s']:.6g} |")
lines += ['',f'任务覆盖（件数）：{dict(coverage)}。不支持（件数）：{dict(unsupported)}。',f'严格失败原因：{dict(reasons)}。','严格成功要求独立硬残差<0.1mm且固定顶点精确不变；接受率还受移动预算等策略影响。R3“20件50次全通过”不能从较大样本的平均成功率推出；本次全部失败留存，不挑选成功子集作为达标证据。','位移采用整个编辑前纸样除固定点外的变化，尚未定义并验证严格的“编辑区域之外”掩码，不能把它当作该区域的专门指标。','', '## 已完成结果与证据','- C1：200件采集、6隔离、194进入S1；不是冻结划分。报告harvest_pilot200，生成f36aec9，结果84adc02。','- S1：170/194接受、133/170接受且SPR通过；23超预算、1不可解。p95 0.424797秒、最大9.159651秒。报告gt_projection，生成84adc02，结果c22e98a。','- R1真实：165件，11220条含错误声明组，0运行异常。GN_local接受1501/1980，GN_global1497/1980。报告repair_real，生成c22e98a，结果48f1633。','- A1合成：200件audit/T3通过，但11件弦误差超标。真实194件audit全通过，T3仅113、弦误差165、间距95通过。报告compile_check_study和compile_check_real，真实生成84adc02，结果48f1633。','- A2合成：200件800任务，三方法严格成功均783/800；17个共同失败是目标冲突。报告edit_study，生成ca06b4b，结果4278c3d。','- A3：合成46–736自由变量，两方法50/50次接受；真实194件散点图已完成，2次投影超过1秒。报告scaling_study和real_analysis，分析e12e189，结果48f1633。','- 导出精度诊断：5个S1输出在四位小数JSON重载后越过0.1mm阈值，完整精度对照全部通过；诊断代码dd8d4f3。原结果未覆盖，R1仍使用预先筛定的165件。','', '## 仍需修复或补证','1. 共享序列化、编译器弦误差/切割几何，以及投影后T1失败已具备具体失败样本。本轮不修改共享sewable代码；修复是后续单独工作，不把失败包装成达标。','2. 真实身体尺寸编辑、袖长/下摆编辑的证据范围以coverage.csv为准；缺失角色或表达式时不能用合成替代宣称真实全覆盖。','3. 未做商业CAD导入、布料仿真或实物缝制；没有冻结评测集或generator输出，不能声称S2完成。','4. A4为可选探索，本轮未执行。内部耗时拆分、max_step扫描和严格编辑外区域位移仍未测；本轮没有扩大为新的参数搜索。']
(out/'summary.md').write_text('\n'.join(lines)+'\n')
(out/'README.md').write_text('Completed-run evidence index and A2 failure/coverage analysis. Counts derive from original edits.csv and tasks.json with hashes in manifest. Five export exclusions are kept in R1; A2 uses the original 170 exported accepted garments and records all resulting failures. No input correction, cherry-picked pass subset, new independent samples, or shared-code modifications.\n')
print('\n'.join(lines[:16]))
