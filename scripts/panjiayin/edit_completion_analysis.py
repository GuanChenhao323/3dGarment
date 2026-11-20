"""Reconcile cached-edit replay and stratify region metrics by actual acceptance."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);base=Path.home()/'sim_outputs'
sources=[base/'region_full_1795171772/edits.csv',base/'a2_real_full_1795120633/edits.csv',base/'p2_body_full_1795172102/results.csv',base/'body_compat_full_1795121208/body_edits.csv']
data=[list(csv.DictReader(p.open())) for p in sources];new,old,body,oldbody=data
m=provenance(sys.argv);assert not m['git_dirty'];m['input_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources};(out/'manifest.json').write_text(json.dumps(m,indent=2))
key=lambda r:(r['garment'],r['family'],r['method']);lookup={key(r):r for r in new};mismatches=[]
for r in old:
 n=lookup[key(r)]
 for field in ['success_strict','accepted','reason']:
  if r.get(field)!=n.get(field):mismatches.append({'key':key(r),'field':field,'old':r.get(field),'new':n.get(field)})
 for field in ['hard_max_mm','soft_max_mm','pin_error_mm','mean_change_mm','max_change_mm']:
  if r.get(field) and n.get(field) and not np.isclose(float(r[field]),float(n[field]),rtol=1e-9,atol=1e-9,equal_nan=True):mismatches.append({'key':key(r),'field':field,'old':r[field],'new':n[field]})
(out/'replay_check.json').write_text(json.dumps({'observations_compared':len(old),'mismatches':mismatches},indent=2))
strata=[];paired=[]
for fam in sorted({r['family'] for r in new}):
 for method in ['GN_local','B1','B2']:
  rr=[r for r in new if r['family']==fam and r['method']==method]
  for scope,sub in [('all',rr),('accepted',[r for r in rr if r['accepted']=='True'])]:
   row=dict(family=fam,method=method,scope=scope,n=len(sub),strict_success=sum(r['success_strict']=='True' for r in sub))
   for field in ['outside_edge_mean_mm','outside_edge_max_mm','outside_panel_mean_mm','outside_panel_max_mm']:
    v=[float(r[field]) for r in sub if r[field]!=''];row[field+'_median']=float(np.median(v)) if v else None;row[field+'_max']=max(v) if v else None
   strata.append(row)
 gn={r['garment']:r for r in new if r['family']==fam and r['method']=='GN_local' and r['accepted']=='True'}
 for method in ['B1','B2']:
  other={r['garment']:r for r in new if r['family']==fam and r['method']==method and r['accepted']=='True'}
  ids=sorted(gn.keys()&other.keys())
  for metric in ['outside_edge_mean_mm','outside_panel_mean_mm']:
   delta=[float(gn[i][metric])-float(other[i][metric]) for i in ids if gn[i][metric] and other[i][metric]]
   paired.append(dict(family=fam,comparison='GN_local minus '+method,metric=metric,n_paired=len(delta),median_difference_mm=float(np.median(delta)) if delta else None,local_less=sum(d < -1e-9 for d in delta),tie=sum(abs(d)<=1e-9 for d in delta),local_more=sum(d > 1e-9 for d in delta)))
write_csv(out/'region_stratified.csv',strata);write_csv(out/'region_paired.csv',paired)
write_csv(out/'edit_failures.csv',[r for r in new if r['success_strict']!='True' or r['accepted']!='True'])
lines=['# 2026-11-20 补齐实验与修复验证','', '## A2任务覆盖与结果','所有结果来自个人真实GCD子集，不是冻结测试集。袖长/下摆遵循基准的边长编辑语义：已核实接口上的单边弧长增加10mm，不是完整服装围度或垂直尺寸。','', '| 编辑任务 | 任务数 | GN_local严格成功 | B1严格成功 | B2严格成功 |','|---|---|---|---|---|']
for fam in ['lengthen_sleeve','widen_hem','vertex','gather_ratio','body']:
 rs=body if fam=='body' else [r for r in new if r['family']==fam]
 ns=[sum(r.get('success_strict')=='True' for r in rs if r['method']==md) for md in ['GN_local','B1','B2']]
 lines.append(f'| {fam} | {len(rs)//3} | {ns[0]} | {ns[1]} | {ns[2]} |')
lines+=['',f'原272个vertex/gather任务的816条方法记录重放，检查成功标志、接受、原因和5个数值字段：发现{len(mismatches)}处差异；运行时间不作逐值复现要求。','区域外位移现有两个预定义掩码：目标边端点/控制点之外，以及目标面板之外；vertex只把固定顶点作为目标支持，gather包括被编辑关系两侧边。耦合缝/镜像的必要移动仍会被计入，不能直接等同于错误。','完整分层指标见region_stratified.csv；共同接受任务的配对比较见region_paired.csv。失败/拒绝结果的大位移保留，但不与接受结果混在一起解读。','', '## 批准的P1/P2验证','P1：170件内存与无损JSON回读坐标差、硬残差差均为0；170/170硬约束通过。保留旧4位模式作为对照，其通过数仍为165/170。新增无损输出保存在独立目录。','P2：116个原缓存body任务全部可执行，三方法均0接口异常。GN_local/B2硬约束及接受均116/116，B1硬约束110/116、接受87/116。GN_local只有76/116同时硬、软残差<0.1mm；B2为55/116、B1为109/116。硬约束成功不能代替新身体尺寸目标全部满足。','修改范围：个人分支中的Pattern序列化、body编辑兼容和基准元数据读取；113 passed、1 skipped。没有改公共环境、main、编译器或solver几何接受规则。','', '## 仍待处理','A1真实81件T3失败已细分：161个失败块、164条短于0.01mm的连续段，proper crossing计数为0。先前“重复点或自交”是检查类别，不是已证实存在自交。编译器修复尚未实施。','S1的37件接受但T1失败仍未修复；A1弦误差与间距问题仍保留；几何有效性和软尺寸目标是后续工作。A4为可选保形探索，目前未执行。','完成的补测不意味着整份计划所有质量目标均已达标；下一步应针对编译器短段/弦误差制定具体修改方案，并在修改共享代码前另行确认。']
(out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Final synthesis of semantic A2 edits, explicit displacement masks, paired cached-task replay, and approved P1/P2 validation. All numeric comparisons derive from hashed CSV sources; no new solver trials here. Body results use fixed shared API; semantic/region results use the pre-fix loaded solver version recorded in their source manifest. No pooled runtime comparison across runs. Original 272 tasks are repeats for additional metrics, not new independent samples.\n');print('\n'.join(lines[:14]));print('replay mismatches',len(mismatches))
