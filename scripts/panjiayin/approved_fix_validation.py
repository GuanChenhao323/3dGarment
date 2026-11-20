"""Validate approved P1/P2 against original input populations and cached edits."""
import argparse,json,hashlib,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,residual_metrics
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted
from sewable.solver.baselines import solve_independent_rules,solve_global_lsq
from sewable.solver.benchmark import run_benchmark
from sewable.solver.variables import VarIndex
BASE=Path.home()/'sim_outputs';SRC=BASE/'s1_full_1795103020/accepted'

def body_job(item):
 gid=item['garment'];d=json.loads((SRC/(gid+'.json')).read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph']);rows=[]
 for method,fn in [('GN_local',solve),('B1',solve_independent_rules),('B2',solve_global_lsq)]:
  captured=[]
  def wrapped(pp,gg,cfg=None,**kw):
   res=fn(pp,gg,cfg,**kw);captured.append(res);return res
  r=run_benchmark([(p,g)],solver_fn=wrapped,benchmark=[item['task']],cfg=SolverConfig())['items'][0];r.update(garment=gid,method=method)
  if captured:
   res=captured[-1];r.update(residual_metrics(res.pattern,res.graph));r['accepted']=accepted(res);r['success_strict']=r['hard_ok']
  rows.append(r)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--mode',choices=['precision','body'],required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 files=sorted(SRC.glob('*.json'));m=provenance(sys.argv);assert not m['git_dirty'];m.update(mode=a.mode,solver_config=SolverConfig().to_json(),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files});rows=[]
 if a.mode=='precision':
  (out/'accepted').mkdir();harvest=BASE/'c1_full_1795102859/harvest'
  for k,file in enumerate(files):
   gid=file.stem;p=Pattern.load(harvest/(gid+'.pattern.json'));g=ConstraintGraph.load(harvest/(gid+'.constraints.json'));res=solve(p,g,SolverConfig(move_budget='fail',max_move_mm=5))
   r={'id':gid,'accepted':accepted(res)};full=res.pattern.to_json(precision=None);q=Pattern.from_json(json.loads(json.dumps(full)));rounded=Pattern.from_json(res.pattern.to_json())
   for name,pat in [('memory',res.pattern),('lossless',q),('rounded',rounded)]:
    rm=residual_metrics(pat,g);r[name+'_hard_max_mm']=rm['hard_max_mm'];r[name+'_hard_ok']=rm['hard_ok']
   x=VarIndex(res.pattern).read_full(res.pattern);y=VarIndex(q).read_full(q);r['max_coordinate_delta_mm']=float(np.max(np.abs(x-y)));r['residual_delta_mm']=abs(r['memory_hard_max_mm']-r['lossless_hard_max_mm']);rows.append(r)
   if accepted(res):(out/'accepted'/file.name).write_text(json.dumps({'id':gid,'pattern':full,'graph':g.to_json(),'source_id':gid}))
   if (k+1)%20==0:print(f'precision {k+1}/{len(files)}',flush=True)
  lines=['# P1 full accepted-subset round-trip verification','',f'{len(rows)} original S1-accepted inputs re-solved with unchanged configuration.',f"Solver accepted: {sum(r['accepted'] for r in rows)}; memory hard_ok: {sum(r['memory_hard_ok'] for r in rows)}; lossless hard_ok: {sum(r['lossless_hard_ok'] for r in rows)}; legacy rounded hard_ok: {sum(r['rounded_hard_ok'] for r in rows)}.",f"Maximum coordinate delta: {max(r['max_coordinate_delta_mm'] for r in rows)} mm; maximum hard-residual delta: {max(r['residual_delta_mm'] for r in rows)} mm."]
 else:
  tf=BASE/'body_compat_full_1795121208/tasks.json';tasks=json.loads(tf.read_text());m['source_hashes'][str(tf)]=hashlib.sha256(tf.read_bytes()).hexdigest()
  old={(r['garment'],r['method']):r for r in csv.DictReader((BASE/'body_compat_full_1795121208/body_edits.csv').open())}
  with ProcessPoolExecutor(2) as ex,(out/'runs.jsonl').open('w') as f:
   futures=[ex.submit(body_job,t) for t in tasks]
   for i,ft in enumerate(as_completed(futures)):
    rr=ft.result()
    for r in rr:
     prev=old[(r['garment'],r['method'])];r['previous_error']=prev.get('error','');r['previous_success_strict']=prev.get('success_strict')=='True';f.write(json.dumps(r)+'\n')
    rows+=rr;f.flush();print(f'body {i+1}/{len(tasks)}',flush=True)
  lines=['# P2 cached real body edits after approved fixes','',f'{len(tasks)} original tasks replayed on unchanged original exported S1 inputs; no personal metadata adapter applied.','| method | n | strict success | accepted | errors | hard and soft <0.1mm | p95 seconds |','|---|---|---|---|---|---|---|']
  for method in ['GN_local','B1','B2']:
   rr=[r for r in rows if r['method']==method];lines.append(f"| {method} | {len(rr)} | {sum(r.get('success_strict',False) for r in rr)} | {sum(r.get('accepted',False) for r in rr)} | {sum(bool(r.get('error')) for r in rr)} | {sum(r.get('hard_ok',False) and r.get('soft_max_mm',float('inf'))<.1 for r in rr)} | {np.quantile([r['runtime_s'] for r in rr],.95):.6g} |")
 rows.sort(key=lambda r:(r.get('garment',r.get('id')),r.get('method','')));write_csv(out/'results.csv',rows);(out/'manifest.json').write_text(json.dumps(m,indent=2));(out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('User-approved shared-code fixes P1/P2 only. P1 re-solves the original 170 accepted source cases and checks exact geometry plus independent hard residuals after JSON encoding/decoding; legacy four-decimal mode remains a control. New lossless outputs do not replace earlier studies. P2 replays the exact 116 cached body tasks against their original rounded inputs, preserving design/measurements without personal adaptation; the shared API now handles native metadata. Repeats are paired validation, not new independent garments. Report hard, soft, acceptance, and errors separately. No compiler or geometric acceptance rule changed.\n');print('\n'.join(lines))
if __name__=='__main__':main()
