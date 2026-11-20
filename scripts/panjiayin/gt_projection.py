#!/usr/bin/env python3
"""S1 projection of non-quarantined personally harvested GCD; original graphs retained."""
import argparse,csv,hashlib,json,sys,time,traceback,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,residual_metrics,geometry_metrics,ring_metrics
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted
from sewable.solver.engine import Problem
from sewable.check import check_pattern

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--harvest',required=True);ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args()
 src=Path(a.harvest);out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'accepted').mkdir();(out/'outputs').mkdir()
 cfg=SolverConfig(move_budget='fail',max_move_mm=5)
 m=provenance(sys.argv);m.update(study='S1 personal GCD pilot',json_coordinate_precision=None,source=str(src.resolve()),solver_config=cfg.to_json(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (out/'manifest.json').write_text(json.dumps(m,indent=2))
 index=[json.loads(x) for x in (src/'harvest_index.jsonl').read_text().splitlines() if x.strip()]
 selected=[d for d in index if (src/(d['id']+'.pattern.json')).exists() and not d.get('quarantined')]
 if a.limit:selected=selected[:a.limit]
 rows=[]
 with (out/'raw.jsonl').open('w') as raw:
  for k,d in enumerate(selected):
   gid=d['id'];row={'id':gid,'family':d.get('family','unknown')}
   try:
    p=Pattern.load(src/(gid+'.pattern.json'));g=ConstraintGraph.load(src/(gid+'.constraints.json'))
    b=check_pattern(p,g);before=residual_metrics(p,g);t=time.perf_counter();r=solve(p,g,cfg);dt=time.perf_counter()-t
    aft=check_pattern(r.pattern,g);after=residual_metrics(r.pattern,g);row.update(accepted=accepted(r),reason=r.reason,iterations=r.iterations,runtime_s=dt)
    row.update({'before_'+key:v for key,v in before.items()});row.update({'after_'+key:v for key,v in after.items()})
    row.update(geometry_metrics(p,p,r.pattern));row.update(ring_metrics(r))
    problem=Problem(p,g,cfg);row['n_free']=problem.vidx.n_free;row['n_rows']=len(problem.rows())
    for lv in ('T0','T1','T2'):
     row['before_'+lv]=b.passed(lv);row['after_'+lv]=aft.passed(lv)
    row['before_SPR']=b.spr();row['after_SPR']=aft.spr()
    row['before_T2_failures']=len(b.failures('T2'));row['after_T2_failures']=len(aft.failures('T2'))
    row['soft_unmet_with_hard_met']=after['hard_ok'] and after['soft_max_mm']>=.1
    result={'id':gid,'family':row['family'],'pattern':r.pattern.to_json(precision=None),'graph':g.to_json(),'source_id':gid}
    (out/'outputs'/(gid+'.json')).write_text(json.dumps(result))
    if row['accepted']:(out/'accepted'/(gid+'.json')).write_text(json.dumps(result))
    raw.write(json.dumps({'id':gid,'solver_log':r.log,'before':b.to_json(),'after':aft.to_json()})+'\n')
   except Exception:row['error']=traceback.format_exc();row['accepted']=False;row['reason']='execution_error'
   rows.append(row);write_csv(out/'projection.csv',rows)
   print(f'{k+1}/{len(selected)} {gid}: {row["reason"]}',flush=True)
 acc=[r for r in rows if r['accepted']];reason=collections.Counter(r['reason'] for r in rows if not r['accepted'])
 lines=['# S1 personal GCD pilot projection','',f'Harvest index entries: {len(index)}; selected non-quarantined: {len(rows)}; accepted: {len(acc)}.',f'Rejection reasons: {dict(reason)}.']
 for key in ('runtime_s','move_max_mm','move_mean_mm','after_hard_max_mm','after_soft_max_mm'):
  vals=[r[key] for r in rows if key in r];lines.append(f'{key}: p50={np.median(vals) if vals else "NA"}; p95={np.quantile(vals,.95) if vals else "NA"}; max={max(vals) if vals else "NA"}')
 lines.append(f'Accepted with after T2 pass: {sum(r.get("after_T2",False) for r in acc)}/{len(acc)}.')
 (out/'summary.md').write_text('\n'.join(lines)+'\n')
 (out/'README.md').write_text('S1 uses the personal C1 pilot, not the team frozen evaluation split. Topology-quarantined and failed harvest records are excluded and counted. Full graphs are used without dropping constraints. Default local-first GN, move_budget=fail and max_move_mm=5. Hard and soft residuals recomputed independently. T0/T1/T2 and SPR evaluated before/after. Soft-unmet with hard-met is a diagnostic, not proof of causal conflict. Accepted outputs feed R1; rejected and execution-error cases remain in the denominator and raw outputs. No claim of physical manufacturability or commercial CAD compatibility.\n')
 print('\n'.join(lines))
if __name__=='__main__':main()
