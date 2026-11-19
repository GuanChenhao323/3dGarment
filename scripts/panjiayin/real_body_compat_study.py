"""Native body compatibility adapter: unwrap harvested design parameter values."""
import argparse,json,sys,hashlib,traceback
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,residual_metrics
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted
from sewable.solver.baselines import solve_independent_rules,solve_global_lsq
from sewable.solver.benchmark import make_edit_benchmark,run_benchmark
ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
src=Path.home()/'sim_outputs/s1_full_1795103020/accepted';files=sorted(src.glob('*.json'));files=files[:a.limit] if a.limit else files
m=provenance(sys.argv);m.update(n_input=len(files),source=str(src),solver_config=SolverConfig().to_json(),input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
assert not m['git_dirty'];(out/'manifest.json').write_text(json.dumps(m,indent=2))
rows=[];tasks=[];unsupported=[]
for k,path in enumerate(files):
 d=json.loads(path.read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph']);body=p.meta.get('body',{})
 if not body or not any('expr' in c.args for c in g.by_type('dimension')):
  unsupported.append({'id':d['id'],'reason':'missing original body metadata or dimension expression'});continue
 g.meta['measurements']={key:float(val) for key,val in body.items() if isinstance(val,(int,float))}
 def values(x):
  if isinstance(x,dict):
   if 'v' in x:return values(x['v'])
   return {key:values(val) for key,val in x.items()}
  if isinstance(x,list):return [values(v) for v in x]
  return x
 p.meta['design']=values(p.meta.get('design',{}))
 bench=[t for t in make_edit_benchmark([(p,g)],n=5,seed=k) if t['family']=='body'][:1]
 if not bench:raise RuntimeError('Body metadata adapter generated no body edit')
 tasks.append({'garment':d['id'],'body_source':'pattern.meta.body (cm; original harvested expressions handle units)','original_measurements':g.meta['measurements'],'task':bench[0]})
 for method,fn in [('GN_local',solve),('B1',solve_independent_rules),('B2',solve_global_lsq)]:
  captured=[]
  def wrapped(pp,gg,cfg=None,**kw):
   result=fn(pp,gg,cfg,**kw);captured.append(result);return result
  r=run_benchmark([(p,g)],solver_fn=wrapped,benchmark=bench,cfg=SolverConfig())['items'][0];r.update(garment=d['id'],method=method)
  if captured:
   res=captured[-1];r.update(residual_metrics(res.pattern,res.graph));r['accepted']=accepted(res);r['success_strict']=r['hard_ok']
  rows.append(r)
 write_csv(out/'body_edits.csv',rows)
 if (k+1)%20==0:print(f'body {k+1}/{len(files)}',flush=True)
(out/'tasks.json').write_text(json.dumps(tasks));(out/'unsupported.json').write_text(json.dumps(unsupported))
lines=['# A2 native body and design-value metadata adapter','',f'{len(files)} input garments; {len(tasks)} body tasks; {len(unsupported)} unsupported garments; {len(rows)} method-task records.','', '| method | n | strict success | accepted | execution errors | p95 seconds |','|---|---|---|---|---|---|']
for method in ['GN_local','B1','B2']:
 rr=[r for r in rows if r['method']==method];lines.append(f"| {method} | {len(rr)} | {sum(r.get('success_strict',False) for r in rr)} | {sum(r.get('accepted',False) for r in rr)} | {sum(bool(r.get('error')) for r in rr)} | {np.quantile([r['runtime_s'] for r in rr],.95):.6g} |")
errors=Counter(r['error'] for r in rows if r.get('error'));write_csv(out/'errors.csv',[{'error':e,'n':n} for e,n in errors.items()])
lines+=['',f'Error messages/counts: {dict(errors)}.','All errors remain failed tasks. The adapter copies existing pattern.meta.body into graph.meta.measurements; design parameter dictionaries are unwrapped to their existing v values; body expressions, units, geometry and shared evaluator remain unchanged. The benchmark scales each measurement independently by its documented 0.97–1.05 factor, including derived fields; this is an API exercise, not a physiologically consistent body-shape change. No frozen-set or all-edit-family claim.']
(out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Separate compatibility follow-up after the native body adapter exposed design dictionaries being passed as numbers. Recursively unwrap existing design parameter v fields; do not alter expressions or the shared evaluator. Uses original harvested body values and expressions, not synthetic identity expressions. Task generation seed is sorted garment index, matching the original real study convention. Same body edit for GN_local/B1/B2. Unsupported expressions and API exceptions are reported, not rewritten or silently skipped. Raw task definitions retained on server; errors.csv retains exact exception text.\n');print('\n'.join(lines[:10]))
