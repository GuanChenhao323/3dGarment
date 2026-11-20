"""Semantic dimension edits and explicit outside-target displacement, unchanged solvers."""
import argparse,csv,hashlib,json,sys,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,residual_metrics
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted
from sewable.solver.baselines import solve_independent_rules,solve_global_lsq
from sewable.solver.benchmark import run_benchmark
from sewable.solver.variables import VarIndex
SRC=Path.home()/'sim_outputs/s1_full_1795103020/accepted'

def run_job(job):
 gid,tasks=job;d=json.loads((SRC/(gid+'.json')).read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph']);vi=VarIndex(p);before=vi.read_full(p);rows=[]
 for task in tasks:
  ed=task['edit'];refs=task.get('target_refs',[])
  if ed['kind']=='constraint':refs=[list(r) for r in next(c for c in g.constraints if c.id==ed['id']).edge_refs()]
  if ed['kind']=='vertex':inside={vi.slot_of[(ed['panel'],'v',ed['index'])]};panels={ed['panel']}
  else:
   inside=set();panels={r[0] for r in refs}
   for pn,ei in refs:
    for v in p.panels[pn].endpoints[ei]:inside.add(vi.slot_of[(pn,'v',v)])
    inside.update(i for i,k in enumerate(vi.slots) if len(k)==4 and k[0]==pn and k[1]=='c' and k[2]==ei)
  assert inside,'Undefined edit region'
  edgeout=[i for i in range(vi.n_slots) if i not in inside];panelout=[i for i,k in enumerate(vi.slots) if k[0] not in panels]
  for method,fn in [('GN_local',solve),('B1',solve_independent_rules),('B2',solve_global_lsq)]:
   captured=[]
   def wrapped(pp,gg,cfg=None,**kw):
    res=fn(pp,gg,cfg,**kw);captured.append(res);return res
   r=run_benchmark([(p,g)],solver_fn=wrapped,benchmark=[task],cfg=SolverConfig())['items'][0]
   r.update(garment=gid,method=method,target_refs=json.dumps(refs),source=task.get('source','original cached task'),n_target_slots=len(inside),n_outside_edge=len(edgeout),n_outside_panel=len(panelout))
   if captured:
    res=captured[-1];r.update(residual_metrics(res.pattern,res.graph));r['accepted']=accepted(res)
    pin=float(np.linalg.norm(res.pattern.panels[ed['panel']].vertices[ed['index']]-ed['xy'])) if ed['kind']=='vertex' else 0.
    r['pin_error_mm']=pin;r['success_strict']=r['hard_ok'] and pin==0
    delta=np.linalg.norm(VarIndex(res.pattern).read_full(res.pattern)-before,axis=1)
    for label,inds in [('outside_edge',edgeout),('outside_panel',panelout)]:
     vals=delta[inds];r[label+'_mean_mm']=float(np.mean(vals)) if len(vals) else None;r[label+'_max_mm']=float(np.max(vals)) if len(vals) else None;r[label+'_moved_fraction']=float(np.mean(vals>1e-3)) if len(vals) else None
   rows.append(r)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--targets',required=True);ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);ap.add_argument('--workers',type=int,default=2);a=ap.parse_args();assert 1<=a.workers<=8
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 orig=Path.home()/'sim_outputs/a2_real_full_1795120633/tasks.json';old={d['garment']:d['tasks'] for d in json.loads(orig.read_text())};semantic={d['id']:d['targets'] for d in json.loads(Path(a.targets).read_text())}
 files=sorted(SRC.glob('*.json'));files=files[:a.limit] if a.limit else files
 jobs=[];taskrows=[]
 for path in files:
  d=json.loads(path.read_text());gid=d['id'];p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph']);tasks=list(old[gid])
  for fam in ['lengthen_sleeve','widen_hem']:
   candidates=[r for r in semantic.get(gid,[]) if r['family']==fam]
   if not candidates:continue
   target=candidates[0];ref=tuple(target['ref']);existing=[q for q,Q in g.quantities.items() if Q.kind=='edge_length' and tuple(Q.refs[0])==ref]
   name=existing[0] if existing else f'semantic_{fam}_{ref[0]}_{ref[1]}'
   edit={'kind':'dimension','quantity':name,'value':p.edge(ref).length()+10.}
   if not existing:edit['define']={'kind':'edge_length','refs':[list(ref)]}
   tasks.append({'id':fam,'pattern':0,'family':fam,'edit':edit,'target_refs':[list(ref)],'source':target['source']})
  jobs.append((gid,tasks));taskrows.append({'garment':gid,'tasks':tasks})
 m=provenance(sys.argv);assert not m['git_dirty'];m.update(workers=a.workers,solver_config=SolverConfig().to_json(),n_garments=len(files),n_tasks=sum(len(t) for _,t in jobs),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [orig,Path(a.targets)]+files});(out/'manifest.json').write_text(json.dumps(m,indent=2));(out/'tasks.json').write_text(json.dumps(taskrows))
 rows=[]
 with (out/'runs.jsonl').open('w') as f,ProcessPoolExecutor(a.workers) as ex:
  futures={ex.submit(run_job,j):j[0] for j in jobs}
  for i,ft in enumerate(as_completed(futures)):
   rr=ft.result();rows+=rr
   for r in rr:f.write(json.dumps(r)+'\n')
   f.flush()
   print(f'{i+1}/{len(jobs)} garments; {len(rows)} observations',flush=True)
 rows.sort(key=lambda r:(r['garment'],r['family'],r['method']));write_csv(out/'edits.csv',rows)
 lines=['# Semantic edits and outside-target displacement','',f'{len(files)} garments; {m["n_tasks"]} tasks; {len(rows)} observations.','', '| family | method | n | strict success | accepted | errors | median outside-edge mean mm | max outside-edge mm | median outside-panel mean mm | max outside-panel mm | p95 seconds |','|---|---|---|---|---|---|---|---|---|---|---|']
 def vals(rr,k):return [float(r[k]) for r in rr if r.get(k) is not None]
 for fam in sorted({r['family'] for r in rows}):
  for method in ['GN_local','B1','B2']:
   rr=[r for r in rows if r['family']==fam and r['method']==method]
   stats=[(np.median(vals(rr,k)) if vals(rr,k) else float('nan')) if 'mean' in k else max(vals(rr,k),default=float('nan')) for k in ['outside_edge_mean_mm','outside_edge_max_mm','outside_panel_mean_mm','outside_panel_max_mm']]
   lines.append(f"| {fam} | {method} | {len(rr)} | {sum(r.get('success_strict',False) for r in rr)} | {sum(r.get('accepted',False) for r in rr)} | {sum(bool(r.get('error')) for r in rr)} | "+' | '.join(f'{x:.6g}' for x in stats)+f" | {np.quantile(vals(rr,'runtime_s'),.95):.6g} |")
 (out/'summary.md').write_text('\n'.join(lines)+'\n')
 (out/'README.md').write_text('Replay identical cached vertex/gather edits to measure new displacement outcomes; repeats are not new samples. Add one deterministic first-sorted source-verified sleeve side-seam edge and terminal free hem edge per eligible garment, +10mm edge arc length. These follow benchmark edge-length semantics, not total sleeve extent/circumference. All methods use identical tasks and original default SolverConfig. Target support: edited edge endpoints/control points; gather uses all referenced relation edges; vertex uses the pinned vertex. Outside-edge excludes precisely this support; outside-panel excludes all points on its panels. Coupled partner/mirror motion is included outside the support and is not automatically an error. Report both masks, no post-hoc mask choice. Empty outside-panel sets are missing values, not zero. Displacement is relative to original pre-edit geometry. Eligibility/mapping exclusions are in semantic target report. Raw tasks and per-run records stay on server.\n');print('\n'.join(lines))
if __name__=='__main__':main()
