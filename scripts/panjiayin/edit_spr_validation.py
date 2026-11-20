"""Replay fixed edits to measure SPR and newly introduced located defects."""
import argparse,csv,hashlib,json,sys,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,residual_metrics
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted
from sewable.solver.baselines import solve_independent_rules,solve_global_lsq
from sewable.solver.benchmark import run_benchmark
from sewable.check import check_pattern
import numpy as np
BASE=Path.home()/'sim_outputs';SRC=BASE/'s1_full_1795103020/accepted'
LOC={'panel','panels','edge','edges','vertex','stitch','constraint','block'}
def failures(rep):
 return {json.dumps({'level':i.level,'check':i.check,'location':{k:v for k,v in i.ids.items() if k in LOC}},sort_keys=True) for i in rep.items if i.level in ('T0','T1','T2') and i.status=='fail'}
def job(item):
 gid,tasks=item;d=json.loads((SRC/(gid+'.json')).read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph']);before=check_pattern(p,g);bf=failures(before);rows=[];details=[]
 for task in tasks:
  for method,fn in [('GN_local',solve),('B1',solve_independent_rules),('B2',solve_global_lsq)]:
   captured=[]
   def wrapped(pp,gg,cfg=None,**kw):
    res=fn(pp,gg,cfg,**kw);captured.append(res);return res
   r=run_benchmark([(p,g)],solver_fn=wrapped,benchmark=[task],cfg=SolverConfig())['items'][0];r.update(garment=gid,method=method,before_SPR=before.spr(),before_failures=len(bf))
   for lv in ('T0','T1','T2'):r['before_'+lv]=before.passed(lv)
   if captured:
    res=captured[-1];rm=residual_metrics(res.pattern,res.graph);r.update(rm);after=check_pattern(res.pattern,res.graph);af=failures(after)
    ed=task['edit'];pin=float(np.linalg.norm(res.pattern.panels[ed['panel']].vertices[ed['index']]-np.asarray(ed['xy']))) if ed['kind']=='vertex' else 0.
    r.update(pin_error_mm=pin,success_strict=rm['hard_ok'] and pin==0.,accepted=accepted(res),after_SPR=after.spr(),after_failures=len(af),new_failures=len(af-bf),resolved_failures=len(bf-af),persistent_failures=len(bf&af))
    r['strict_and_SPR']=r['success_strict'] and r['after_SPR'];r['accepted_and_SPR']=r['accepted'] and r['after_SPR'];r['hard_soft_and_SPR']=r['strict_and_SPR'] and rm['soft_max_mm']<.1
    for lv in ('T0','T1','T2'):r['after_'+lv]=after.passed(lv)
    details.append({'garment':gid,'family':task['family'],'method':method,'new':[json.loads(x) for x in sorted(af-bf)],'resolved':[json.loads(x) for x in sorted(bf-af)],'persistent':[json.loads(x) for x in sorted(bf&af)]})
   rows.append(r)
 return rows,details
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 region=BASE/'region_full_1795171772/tasks.json';body=BASE/'body_compat_full_1795121208/tasks.json';jobs={r['garment']:r['tasks'] for r in json.loads(region.read_text())}
 for r in json.loads(body.read_text()):jobs[r['garment']].append(r['task'])
 jobs=sorted(jobs.items());jobs=jobs[:a.limit] if a.limit else jobs
 m=provenance(sys.argv);assert not m['git_dirty'];m.update(n_garments=len(jobs),n_tasks=sum(len(t) for _,t in jobs),solver_config=SolverConfig().to_json(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [region,body]+[SRC/(gid+'.json') for gid,_ in jobs]});(out/'manifest.json').write_text(json.dumps(m,indent=2))
 rows=[]
 with ProcessPoolExecutor(2) as ex,(out/'runs.jsonl').open('w') as raw,(out/'defects.jsonl').open('w') as df:
  futs=[ex.submit(job,j) for j in jobs]
  for k,ft in enumerate(as_completed(futs)):
   rr,ds=ft.result();rows+=rr
   for r in rr:raw.write(json.dumps(r)+'\n')
   for d in ds:df.write(json.dumps(d)+'\n')
   raw.flush();df.flush();print(f'{k+1}/{len(jobs)} garments, {len(rows)} rows',flush=True)
 rows.sort(key=lambda r:(r['garment'],r['family'],r['method']));write_csv(out/'results.csv',rows)
 summary=[]
 for fam in sorted({r['family'] for r in rows}):
  for method in ['GN_local','B1','B2']:
   rr=[r for r in rows if r['family']==fam and r['method']==method];summary.append(dict(family=fam,method=method,n=len(rr),before_SPR=sum(r['before_SPR'] for r in rr),strict_success=sum(r.get('success_strict',False) for r in rr),strict_and_SPR=sum(r.get('strict_and_SPR',False) for r in rr),accepted_and_SPR=sum(r.get('accepted_and_SPR',False) for r in rr),new_defect_runs=sum(r.get('new_failures',0)>0 for r in rr),errors=sum(bool(r.get('error')) for r in rr)))
 write_csv(out/'summary.csv',summary)
 lines=['# Editing SPR and defect transition validation','',f'{len(jobs)} garments, {m["n_tasks"]} cached tasks, {len(rows)} observations.','| family | method | n | input SPR | strict success | strict + SPR | accepted + SPR | new-defect runs | exceptions |','|---|---|---|---|---|---|---|---|---|']
 for r in summary:lines.append('| '+' | '.join(str(v) for v in r.values())+' |')
 (out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Exact cached semantic/vertex/gather/body tasks on the original 170 rounded S1 exports; no input selection by resulting SPR. Check before editing and after solving on the edited graph. Strict+SPR is hard residual<0.1mm, exact fixed vertex and SewCheck T1/T2 pass; report accepted+SPR separately. Soft goals remain separate. New/resolved/persistent failures compare (level, check, symbolic location) excluding measured numeric values; multiple failures at the same check/location count once. A newly failing check may be an intended but infeasible requested edit, not necessarily a solver-introduced geometry defect; details retain the level/check. Defect JSONL retained server-side. Replays add metrics, not independent samples.\n');print('\n'.join(lines))
if __name__=='__main__':main()
