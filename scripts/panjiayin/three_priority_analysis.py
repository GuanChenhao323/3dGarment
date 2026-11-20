"""Reconcile fixed-input results for the three approved priority experiments."""
import argparse,csv,json,sys,hashlib,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
from sewable.check.audit import reparse_dxf
BASE=Path.home()/'sim_outputs'
def read(p):return list(csv.DictReader(p.open()))
def truth(r,k):return r.get(k)=='True'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 spr=BASE/'edit_spr_full_1795181750';sv=BASE/'solver_acceptance_full_1795182131';rows=read(spr/'results.csv');assert len(rows)==1719
 source=[spr/'results.csv',spr/'defects.jsonl',sv/'results.csv',sv/'raw.jsonl'];m=provenance(sys.argv);assert not m['git_dirty'];m['input_sha256']={};mismatches=[]
 key=lambda r:(r['garment'],r['family'],r['method']);lookup={key(r):r for r in rows};assert len(lookup)==1719
 for p in [BASE/'region_full_1795171772/edits.csv',BASE/'p2_body_full_1795172102/results.csv']:
  source.append(p)
  for r in read(p):
   n=lookup[key(r)]
   for f in ['success_strict','accepted','reason']:
    if r.get(f)!=n.get(f):mismatches.append(dict(key=key(r),field=f,before=r.get(f),after=n.get(f)))
   for f in ['hard_max_mm','soft_max_mm','mean_change_mm','max_change_mm']:
    if r.get(f) and n.get(f) and not np.isclose(float(r[f]),float(n[f]),rtol=1e-9,atol=1e-9,equal_nan=True):mismatches.append(dict(key=key(r),field=f,before=r[f],after=n[f]))
 (out/'replay_check.json').write_text(json.dumps(dict(observations=1719,mismatches=mismatches),indent=2))
 transitions=[]
 for method in ['GN_local','B1','B2']:
  rr=[r for r in rows if r['method']==method];transitions.append(dict(method=method,n=len(rr),before_SPR=sum(truth(r,'before_SPR') for r in rr),strict=sum(truth(r,'success_strict') for r in rr),strict_SPR=sum(truth(r,'strict_and_SPR') for r in rr),accepted_SPR=sum(truth(r,'accepted_and_SPR') for r in rr),hard_soft_SPR=sum(truth(r,'hard_soft_and_SPR') for r in rr),pass_to_fail=sum(truth(r,'before_SPR') and not truth(r,'after_SPR') for r in rr),fail_to_pass=sum(not truth(r,'before_SPR') and truth(r,'after_SPR') for r in rr),new_defect_runs=sum(int(r.get('new_failures') or 0)>0 for r in rr)))
 write_csv(out/'edit_transitions.csv',transitions)
 defects=collections.Counter()
 for d in map(json.loads,(spr/'defects.jsonl').read_text().splitlines()):
  for state in ['new','resolved','persistent']:
   for f in d[state]:defects[(d['method'],state,f['level'],f['check'])]+=1
 write_csv(out/'defect_categories.csv',[dict(method=k[0],transition=k[1],level=k[2],check=k[3],count=v) for k,v in sorted(defects.items())])
 comparisons=[];cut_audits=[]
 for kind,n,oldname in [('real',194,'a1_real_full_1795103045'),('synthetic',200,'a1_full_1795085364')]:
  newdir=BASE/f'p3a_{kind}_1795182030';old=BASE/oldname;oldp=old/'clean.csv';newp=newdir/'clean.csv';source.extend([oldp,newp]);oldrows={r['id']:r for r in read(oldp)};newrows=read(newp);assert len(newrows)==n and set(oldrows)=={r['id'] for r in newrows}
  for metric in ['T0_pass','T1_pass','T2_pass','T2g_pass','T3_pass','audit_pass','chord_ok','spacing_ok','profile_ok']:
   comparisons.append(dict(kind=kind,metric=metric,n=n,before=sum(truth(r,metric) for r in oldrows.values()),after=sum(truth(r,metric) for r in newrows),changed=sum(r.get(metric)!=oldrows[r['id']].get(metric) for r in newrows)))
  for r in newrows:
   path=newdir/'dxf'/(r['id']+'.dxf');source.append(path);parsed=reparse_dxf(path);zero=short=boundary=0
   for pc in parsed['pieces'].values():
    for poly in pc['cut']:
     q=np.asarray(poly);q=q[:-1] if np.linalg.norm(q[0]-q[-1])<1e-6 else q
     ls=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1);zero+=int(np.sum(ls==0));short+=int(np.sum(ls<.01-1e-9));boundary+=int(np.sum((ls<.01)&(ls>=.01-1e-9)))
   cut_audits.append(dict(kind=kind,id=r['id'],zero_segments=zero,short_beyond_tolerance=short,boundary_roundoff=boundary))
 write_csv(out/'a1_comparison.csv',comparisons);write_csv(out/'written_cut_audit.csv',cut_audits)
 sr=read(sv/'results.csv');assert len(sr)==194;failrows=[r for r in sr if not truth(r,'first_accepted') or not truth(r,'first_SPR') or not truth(r,'resolve_pattern_exact')];write_csv(out/'solver_failures.csv',failrows)
 uns=[]
 for d in map(json.loads,(sv/'raw.jsonl').read_text().splitlines()):
  for phase in ['first','repeat','resolve']:
   for cid in d.get(phase,{}).get('summary',{}).get('unsolvable',[]):uns.append(dict(id=d['id'],phase=phase,constraint=cid,residual=d[phase]['residuals'].get(cid)))
 write_csv(out/'unsolvable_constraints.csv',uns)
 m['input_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source};(out/'manifest.json').write_text(json.dumps(m,indent=2))
 lines=['# 前三项实验完成记录','',f'固定任务重放核验：1719条记录，{len(mismatches)}处差异（成功/接受/原因及4项数值，1e-9容差）。','', '| 方法 | 编辑数 | 原硬约束严格成功 | 严格成功+SPR | 接受+SPR | 硬软均满足+SPR | 原SPR通过→失败 | 新缺陷任务 |','|---|---|---|---|---|---|---|---|']
 for r in transitions:lines.append('| '+' | '.join(str(r[k]) for k in ['method','n','strict','strict_SPR','accepted_SPR','hard_soft_SPR','pass_to_fail','new_defect_runs'])+' |')
 lines+=['','SPR为T1/T2通过；T0单独保留。新缺陷是同一检查/符号位置从未失败变为失败，包含编辑目标不可行产生的T2失败，不能一概归因于求解器引入几何缺陷。身体尺寸软目标仍须单独满足。','', '## P3a复测','| 数据 | 指标 | 修改前 | 修改后 |','|---|---|---|---|']
 for r in comparisons:
  if r['metric'] in ['T3_pass','audit_pass','chord_ok','spacing_ok']:lines.append(f'| {r["kind"]} | {r["metric"]} | {r["before"]}/{r["n"]} | {r["after"]}/{r["n"]} |')
 lines.append(f'\n394件独立重读DXF：零长度切割段{sum(r["zero_segments"] for r in cut_audits)}；短于0.01−1e-9mm的切割段{sum(r["short_beyond_tolerance"] for r in cut_audits)}；浮点阈值边界{sum(r["boundary_roundoff"] for r in cut_audits)}。')
 lines+=['','## 求解器验收',f'194件同输入重复求解：完整纸样完全一致{sum(truth(r,"repeat_pattern_exact") for r in sr)}/194，残差完全一致{sum(truth(r,"repeat_residual_exact") for r in sr)}/194，状态/迭代/不可解标识一致{sum(truth(r,"repeat_outcome_exact") for r in sr)}/194。',f'第一次输出再次求解：完全不变{sum(truth(r,"resolve_pattern_exact") for r in sr)}/194，最大坐标分量变化{max(float(r["resolve_coordinate_max_mm"]) for r in sr)}mm。',f'第一次求解接受{sum(truth(r,"first_accepted") for r in sr)}/194；其中SPR通过{sum(truth(r,"first_accepted") and truth(r,"first_SPR") for r in sr)}。全部输出T2通过{sum(truth(r,"first_T2") for r in sr)}/194。', '再次求解时5mm移动预算相对新输入重新计算；第二次接受不能抵消第一次超预算。未修改solver算法、接受规则或几何校验。不可解约束ID和原始诊断均保留，不宣称最小冲突集合已证明。','', '## 尚需批准的共享修改','P3b：弦误差和3mm间距仍未解决；需另拟几何离散化方案。P4：接受但SPR不通过以及新增几何缺陷仍需研究；需另拟几何验收/约束方案。均未实施。本次仅完成前三项证据补齐与已批准P3a，不代表整份proposal完成。']
 (out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Analysis of three fixed-input experiment families. No additional trials counted. CSV inputs and written DXFs hashed. Both all-selected and accepted denominators preserved; see source manifests for commits and execution environment.\n');print('\n'.join(lines))
if __name__=='__main__':main()
