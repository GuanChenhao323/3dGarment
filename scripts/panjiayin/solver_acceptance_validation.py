"""Separate same-input determinism from re-solving output (fixed-point check)."""
import argparse,hashlib,json,sys,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,residual_metrics
from edit_spr_validation import failures
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted
from sewable.solver.engine import Problem
from sewable.check import check_pattern
SRC=Path.home()/'sim_outputs/c1_full_1795102859/harvest'
def job(d):
 gid=d['id'];row=dict(id=gid,family=d.get('family'));raw=dict(id=gid)
 try:
  p=Pattern.load(SRC/(gid+'.pattern.json'));g=ConstraintGraph.load(SRC/(gid+'.constraints.json'));cfg=SolverConfig(move_budget='fail',max_move_mm=5)
  before=check_pattern(p,g);bf=failures(before)
  a=solve(p,g,cfg);b=solve(p,g,cfg);c=solve(a.pattern,g,cfg)
  idx=Problem(p,g,cfg).vidx
  xa,xb,xc=[idx.read_full(v.pattern) for v in (a,b,c)]
  row.update(repeat_coordinate_max_mm=float(np.abs(xa-xb).max(initial=0)),repeat_pattern_exact=a.pattern.to_json(precision=None)==b.pattern.to_json(precision=None),repeat_residual_exact=a.residuals==b.residuals,repeat_outcome_exact=(a.reason,a.iterations,accepted(a),a.unsolvable)==(b.reason,b.iterations,accepted(b),b.unsolvable),resolve_coordinate_max_mm=float(np.abs(xa-xc).max(initial=0)),resolve_pattern_exact=a.pattern.to_json(precision=None)==c.pattern.to_json(precision=None),before_SPR=before.spr(),before_T2=before.passed('T2'))
  row['repeat_within_1e9']=row['repeat_coordinate_max_mm']<=1e-9;row['resolve_within_1e9']=row['resolve_coordinate_max_mm']<=1e-9
  for tag,r in [('first',a),('repeat',b),('resolve',c)]:
   rep=check_pattern(r.pattern,g);ff=failures(rep);rm=residual_metrics(r.pattern,g)
   row.update({tag+'_'+k:v for k,v in rm.items()});row.update({tag+'_accepted':accepted(r),tag+'_reason':r.reason,tag+'_SPR':rep.spr(),tag+'_T0':rep.passed('T0'),tag+'_T1':rep.passed('T1'),tag+'_T2':rep.passed('T2'),tag+'_T2_failures':len(rep.failures('T2')),tag+'_new_defects':len(ff-bf),tag+'_unsolvable_count':len(r.unsolvable)})
   raw[tag]=dict(summary=r.summary(),residuals=r.residuals,diagnostics=r.diagnostics,check=rep.to_json(),new_defects=[json.loads(x) for x in sorted(ff-bf)])
  raw['before']=before.to_json()
 except Exception:row['error']=traceback.format_exc();raw['error']=row['error']
 return row,raw
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 selected=[d for d in map(json.loads,(SRC/'harvest_index.jsonl').read_text().splitlines()) if not d.get('error') and not d.get('quarantined')];selected=selected[:a.limit] if a.limit else selected
 m=provenance(sys.argv);assert not m['git_dirty'];m.update(n=len(selected),solver_config=SolverConfig(move_budget='fail',max_move_mm=5).to_json(),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for d in selected for p in [SRC/(d['id']+'.pattern.json'),SRC/(d['id']+'.constraints.json')]});(out/'manifest.json').write_text(json.dumps(m,indent=2));rows=[]
 with ProcessPoolExecutor(2) as ex,(out/'raw.jsonl').open('w') as raw:
  for k,(r,rr) in enumerate(ex.map(job,selected)):
   rows.append(r);raw.write(json.dumps(rr)+'\n');raw.flush();write_csv(out/'results.csv',rows);print(f'{k+1}/{len(selected)} {r["id"]} '+str(r.get('first_reason',r.get('error'))),flush=True)
 lines=['# Solver acceptance evidence','',f'Selected {len(rows)}; execution exceptions {sum(bool(r.get("error")) for r in rows)}.','| metric | count |','|---|---|']
 for key in ['repeat_pattern_exact','repeat_residual_exact','repeat_outcome_exact','repeat_within_1e9','resolve_pattern_exact','resolve_within_1e9','before_SPR','before_T2']+[t+'_'+k for t in ['first','repeat','resolve'] for k in ['accepted','hard_ok','SPR','T2']]:lines.append(f'| {key} | {sum(bool(r.get(key)) for r in rows)}/{len(rows)} |')
 for key in ['repeat_coordinate_max_mm','resolve_coordinate_max_mm']:lines.append(f'\n{key}: maximum {max((r[key] for r in rows if key in r),default=None)}')
 (out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('All 194 non-quarantined original C1 stored patterns, no selection by acceptance. Same-input determinism runs two solves on the same original input/config; exact full pattern JSON, all solver point slots, residual dictionary and outcome/iteration/unsolvable checks are separate. Re-solving the first output in memory, without JSON rounding, tests fixed-point/idempotence, a stronger and different condition. Threshold 1e-9mm reported alongside exact equality. Default 5mm movement budget resets relative to each call input; a rejected first output can pass the second call and is NOT thereby a valid projection from the original. Independent hard/soft residuals and T0/T1/T2/SPR computed for every output. Raw residuals, diagnostics and unresolved constraint identifiers retained; no claim of minimal unsatisfiable proof or successful physical fabrication. No shared solver changes.\n');print('\n'.join(lines))
if __name__=='__main__':main()
