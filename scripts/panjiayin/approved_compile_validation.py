"""Full fixed-input compiler validation; conflicts count as failures, not omitted rows."""
import sys,argparse,json,csv,time,hashlib,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
from compile_check_study import clean_metrics,LEVELS
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.compile import CompileProfile,compile_pattern
from sewable.compile.quality import QualityConflict
from sewable.check.audit import reparse_dxf
BASE=Path.home()/'sim_outputs'
def job(item):
 kind,gid,paths,mode,out=item;r=dict(kind=kind,id=gid,mode=mode);t=time.perf_counter();raw=dict(kind=kind,id=gid)
 try:
  if len(paths)==2:p=Pattern.load(paths[0]);g=ConstraintGraph.load(paths[1])
  else:d=json.loads(paths[0].read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph'])
  prof=CompileProfile.from_yaml(ROOT/'configs/compile_default.yaml');prof.quality_mode=mode;prof.creation_datetime='2026-11-19 00:00:00'
  cp=compile_pattern(p,g,prof);path=Path(out)/'dxf'/f'{kind}_{gid}.dxf'
  rr,rep,audit=clean_metrics(p,g,path,prof,compiled=cp);r.update(rr);r['compiled']=True
  r['n_cut_points']=sum(len(pc.cutline.value) for pc in cp.pieces.values());r['n_sew_points']=sum(len(pc.sewline.value) for pc in cp.pieces.values())
  written=reparse_dxf(path);sp=[]
  for pc in written['pieces'].values():
   for key in ('cut','sew'):
    for poly in pc.get(key,[]):
     q=np.asarray(poly);q=q[:-1] if np.linalg.norm(q[0]-q[-1])<1e-8 else q
     sp.extend(np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1).tolist())
  r['written_spacing_min_mm']=min(sp,default=float('nan'));r['written_spacing_ok']=bool(sp) and min(sp)>=3-1e-9
  raw.update(report=rep,audit=audit,compile_meta={name:pc.meta for name,pc in cp.pieces.items()})
 except QualityConflict as exc:
  r.update(compiled=False,conflict=exc.code,conflict_details=json.dumps(exc.details));raw['conflict']=dict(code=exc.code,details=exc.details)
 except Exception:r.update(compiled=False,error=traceback.format_exc());raw['error']=r['error']
 r['runtime_s']=time.perf_counter()-t;return r,raw

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--mode',required=True,choices=['chord','strict']);ap.add_argument('--limit',type=int);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'dxf').mkdir()
 src=BASE/'c1_full_1795102859/harvest';items=[('real',d['id'],[src/(d['id']+'.pattern.json'),src/(d['id']+'.constraints.json')]) for d in map(json.loads,(src/'harvest_index.jsonl').read_text().splitlines()) if not d.get('error') and not d.get('quarantined')]
 items += [('synthetic',p.stem,[p]) for p in sorted((BASE/'a1_full_1795085364/garments').glob('*.json'))]
 if a.limit:items=items[:a.limit]+items[194:194+a.limit]
 m=provenance(sys.argv);assert not m['git_dirty'];m.update(mode=a.mode,n=len(items),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for _,_,ps in items for p in ps});(out/'manifest.json').write_text(json.dumps(m,indent=2));rows=[]
 with ProcessPoolExecutor(2) as ex,(out/'raw.jsonl').open('w') as raw:
  fs=[ex.submit(job,(*x,a.mode,str(out))) for x in items]
  for k,ft in enumerate(as_completed(fs)):
   r,d=ft.result();rows.append(r);raw.write(json.dumps(d)+'\n');raw.flush();write_csv(out/'results.csv',rows);print(f'{k+1}/{len(items)} {r["kind"]} {r["id"]} '+r.get('conflict',r.get('error','ok')),flush=True)
 lines=['# Approved compiler '+a.mode+' validation','| kind | n | compiled | conflicts | errors | chord | memory spacing | written spacing | T3 | audit |','|---|---|---|---|---|---|---|---|---|---|']
 for kind in ['real','synthetic']:
  rr=[r for r in rows if r['kind']==kind];vals=[kind,len(rr),sum(bool(r.get('compiled')) for r in rr),sum(bool(r.get('conflict')) for r in rr),sum(bool(r.get('error')) for r in rr)]+[sum(bool(r.get(k)) for r in rr) for k in ['chord_ok','spacing_ok','written_spacing_ok','T3_pass','audit_pass']];lines.append('| '+' | '.join(map(str,vals))+' |')
 (out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Same cached 194 C1 and 200 synthetic inputs as original A1. All-selected denominator includes compilation conflicts and exceptions. chord mode isolates bounded approximation; strict additionally enforces spacing. Strict conflict is rejection, not repaired geometry, and finite search failure is not proof of infeasibility. Full DXFs/reports retained on server. Unchanged 0.1mm/3mm thresholds. No alteration of design endpoints or topology.\n');print('\n'.join(lines))
if __name__=='__main__':main()
