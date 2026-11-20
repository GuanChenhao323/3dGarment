"""Fixed-input legacy/geometry comparison with common manufacturing gate and repeat checks."""
import argparse,json,hashlib,sys,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,residual_metrics
from edit_spr_validation import failures
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted,validate_manufacturable
from sewable.solver.baselines import solve_independent_rules,solve_global_lsq
from sewable.solver.edit import prepare_edit
from sewable.check import check_pattern
BASE=Path.home()/'sim_outputs'
def job(item):
 arm,gid,tasks,out=item
 if arm=='s1':
  src=BASE/'c1_full_1795102859/harvest';p=Pattern.load(src/(gid+'.pattern.json'));g=ConstraintGraph.load(src/(gid+'.constraints.json'));tasks=[None]
 else:
  d=json.loads((BASE/'s1_full_1795103020/accepted'/(gid+'.json')).read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph'])
 before=check_pattern(p,g);bf=failures(before);rows=[];details=[]
 for task in tasks:
  methods=[('GN_local',solve,'legacy'),('GN_geometry',solve,'repair')]
  if arm=='edit':methods += [('B1',solve_independent_rules,'legacy'),('B2',solve_global_lsq,'legacy')]
  for method,fn,mode in methods:
   row=dict(arm=arm,garment=gid,family=task['family'] if task else 'projection',method=method,before_SPR=before.spr());raw=dict(row);t=time.perf_counter()
   try:
    cfg=SolverConfig(geometry_mode=mode)
    if task:q,gg,cfg2,info=prepare_edit(p,g,task['edit'],cfg)
    else:q,gg,cfg2,info=p,g,cfg,{}
    r=fn(q,gg,cfg2);r.graph=gg;run_time=time.perf_counter()-t
    gate=validate_manufacturable(r,gg);after=check_pattern(r.pattern,gg);af=failures(after);rm=residual_metrics(r.pattern,gg)
    pin=0.
    if task and task['edit']['kind']=='vertex':
     ed=task['edit'];pin=float(np.linalg.norm(r.pattern.panels[ed['panel']].vertices[ed['index']]-np.asarray(ed['xy'])))
    row.update(rm);row.update(accepted=accepted(r),manufacturable=gate['manufacturable'] and pin==0.,after_SPR=after.spr(),hard_soft_manufacturable=gate['manufacturable'] and gate['hard_soft_ok'] and pin==0.,success_strict=rm['hard_ok'] and pin==0.,pin_error_mm=pin,reason=r.reason,iterations=r.iterations,new_defects=len(af-bf),resolved_defects=len(bf-af),persistent_defects=len(af&bf),runtime_s=run_time,budget_mm=cfg2.max_move_mm,solve_move_max_mm=max(r.moved_mm.values(),default=0.))
    raw.update(summary=r.summary(),gate=gate,diagnostics=r.diagnostics,log=r.log,new=[json.loads(x) for x in sorted(af-bf)],resolved=[json.loads(x) for x in sorted(bf-af)],persistent=[json.loads(x) for x in sorted(bf&af)],edit_info=info)
    if method=='GN_geometry':
     again=fn(q,gg,cfg2);row['repeat_pattern_exact']=r.pattern.to_json(precision=None)==again.pattern.to_json(precision=None);row['repeat_residual_exact']=r.residuals==again.residuals;row['repeat_outcome_exact']=(r.reason,accepted(r),r.iterations)==(again.reason,accepted(again),again.iterations)
     if row['manufacturable']:
      fixed=fn(r.pattern,gg,cfg2);row['accepted_fixed_point_exact']=r.pattern.to_json(precision=None)==fixed.pattern.to_json(precision=None);row['accepted_fixed_point_hard_ok']=residual_metrics(fixed.pattern,gg)['hard_ok'];raw['fixed_summary']=fixed.summary()
     if arm=='s1':
      (Path(out)/'outputs'/(gid+'.json')).write_text(json.dumps(dict(pattern=r.pattern.to_json(precision=None),graph=gg.to_json(),manufacturable=row['manufacturable'])))
   except Exception:row['error']=traceback.format_exc();raw['error']=row['error']
   rows.append(row);details.append(raw)
 return rows,details

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--arm',choices=['s1','edit'],required=True);ap.add_argument('--limit',type=int);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'outputs').mkdir()
 files=[]
 if a.arm=='s1':
  src=BASE/'c1_full_1795102859/harvest';ix=src/'harvest_index.jsonl';files.append(ix);items=[(a.arm,d['id'],None,str(out)) for d in map(json.loads,ix.read_text().splitlines()) if not d.get('error') and not d.get('quarantined')]
  for _,gid,_,_ in items:files += [src/(gid+'.pattern.json'),src/(gid+'.constraints.json')]
 else:
  region=BASE/'region_full_1795171772/tasks.json';body=BASE/'body_compat_full_1795121208/tasks.json';files.extend([region,body]);jobs={r['garment']:r['tasks'] for r in json.loads(region.read_text())}
  for r in json.loads(body.read_text()):jobs[r['garment']].append(r['task'])
  items=[(a.arm,gid,tasks,str(out)) for gid,tasks in sorted(jobs.items())];files.extend(BASE/'s1_full_1795103020/accepted'/(gid+'.json') for gid in jobs)
 if a.limit:items=items[:a.limit]
 m=provenance(sys.argv);assert not m['git_dirty'];m.update(arm=a.arm,n_garments=len(items),n_tasks=sum(len(i[2]) if i[2] else 1 for i in items),solver_config=SolverConfig(geometry_mode='repair').to_json(),edit_budget='existing 5mm plus requested edit amplitude, user confirmed; no reset within solve',input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files});(out/'manifest.json').write_text(json.dumps(m,indent=2));rows=[]
 with ProcessPoolExecutor(2) as ex,(out/'raw.jsonl').open('w') as raw:
  fs=[ex.submit(job,item) for item in items]
  for k,ft in enumerate(as_completed(fs)):
   rr,ds=ft.result();rows+=rr
   for d in ds:raw.write(json.dumps(d)+'\n')
   raw.flush();write_csv(out/'results.csv',rows);print(f'{k+1}/{len(items)} garments, {len(rows)} rows',flush=True)
 summaries=[]
 for family in sorted({r['family'] for r in rows}):
  for method in sorted({r['method'] for r in rows}):
   rr=[r for r in rows if r['family']==family and r['method']==method]
   summaries.append(dict(family=family,method=method,n=len(rr),strict=sum(bool(r.get('success_strict')) for r in rr),accepted=sum(bool(r.get('accepted')) for r in rr),manufacturable=sum(bool(r.get('manufacturable')) for r in rr),hard_soft_manufacturable=sum(bool(r.get('hard_soft_manufacturable')) for r in rr),new_defect_runs=sum(r.get('new_defects',0)>0 for r in rr),errors=sum(bool(r.get('error')) for r in rr)))
 write_csv(out/'summary.csv',summaries);lines=['# Approved solver '+a.arm+' validation','| family | method | n | strict | accepted | manufacturable | hard+soft+manufacturable | new-defect runs | errors |','|---|---|---|---|---|---|---|---|---|']
 for r in summaries:lines.append('| '+' | '.join(map(str,r.values()))+' |')
 (out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Fixed original inputs and cached tasks; legacy algorithms unchanged. All methods receive the same independent manufacturing gate and exact vertex pin check. GN_geometry adds internal geometry rows, candidate-step T1 guard and final gate; numerical/geometry failures and all raw diagnostics retained. Movement budget is cumulative within one solve: S1=5mm, edits use original 5mm+requested amplitude (user confirmed). Repeatability means two solves on same input; fixed-point check only for accepted manufacturing outputs and is diagnostic, never used to salvage rejected originals. New defect locations compared against unedited source, including edit-induced infeasibility. Raw outputs use precision=None.\n');print('\n'.join(lines))
if __name__=='__main__':main()
