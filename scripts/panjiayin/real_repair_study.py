#!/usr/bin/env python3
"""R1 data adapter; reuse the unchanged synthetic repair engine and methods."""
import argparse,json,sys,time,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import repair_study as rs

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--garments-dir',required=True);ap.add_argument('--out',required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--limit',type=int);a=ap.parse_args()
 if not 1<=a.workers<=8:ap.error('workers must be between 1 and 8')
 src=Path(a.garments_dir);out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'garments').mkdir()
 cfg=json.loads(json.dumps(rs.DEFAULT_CONFIG));cfg['repair']['draws_per_cell']=2;cfg['wrong']['draws_per_kind']=2
 files=sorted(src.glob('*.json'));files=files[:a.limit] if a.limit else files
 garments=[];excluded=[]
 for path in files:
  d=json.loads(path.read_text());p=rs.Pattern.from_json(d['pattern']);g=rs.ConstraintGraph.from_json(d['graph'])
  if not p.stitches or not rs.residual_metrics(p,g)['hard_ok']:
   excluded.append({'id':d['id'],'reason':'no stitches or serialized accepted output not hard-feasible'});continue
  (out/'garments'/path.name).write_text(json.dumps(d))
  garments.append({'id':d['id'],'family':d.get('family','unknown'),'n_stitches':len(p.stitches)})
 cfg['families']=sorted({d['family'] for d in garments})
 m=rs.provenance(sys.argv);m.update(study='R1 personal real GCD accepted projection subset',config=cfg,source=str(src.resolve()),workers=a.workers,n_input=len(files),n_selected=len(garments),excluded=excluded,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),repair_engine_sha256=hashlib.sha256(Path(rs.__file__).read_bytes()).hexdigest())
 (out/'manifest.json').write_text(json.dumps(m,indent=2))
 if not garments:raise RuntimeError('No eligible S1-accepted garments; do not substitute synthetic results')
 jobs=rs.make_jobs(cfg,garments);rows=[]
 with (out/'runs.jsonl').open('w') as fh,ProcessPoolExecutor(a.workers) as ex:
  for i,rr in enumerate(ex.map(rs.run_job,jobs,[cfg]*len(jobs),[str(out/'garments')]*len(jobs),chunksize=1)):
   for r in rr:fh.write(json.dumps(r,default=str)+'\n')
   fh.flush();rows.extend(rr)
   if (i+1)%20==0:print(f'{i+1}/{len(jobs)} jobs',flush=True)
 rs.write_csv(out/'repair.csv',[r for r in rows if r['arm']=='repair']);rs.write_csv(out/'wrong.csv',[r for r in rows if r['arm']=='wrong'])
 summary=rs.summarise(rows,cfg,len(garments)).splitlines()
 summary[0]='# R1 personal GCD pilot repair study'
 summary[2]=f'{len(garments)} garments accepted by S1 from the personal C1 harvest. Not the frozen team split. No simulation or physical sewing; repeated defects are not independent garments.'
 (out/'summary.md').write_text('\n'.join(summary)+'\n')
 m.update(n_rows=len(rows),n_errors=sum(r.get('status')=='error' for r in rows),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));(out/'manifest.json').write_text(json.dumps(m,indent=2))
 (out/'README.md').write_text('R1 reuses repair_study.make_jobs/run_job unchanged: 2/5/10 mm, 1/2 defects, two draws; B0/B1/B2/GN_global/GN_local; four wrong-declaration kinds with two draws. Input is the S1 accepted projected subset and the shape reference is its projected geometry, not untouched original GCD. Selection and serialized feasibility exclusions are recorded; failures remain in raw records. Methods use the same 5mm move budget. The adapter does not modify synthetic generation or shared sewable code. No generalization claim beyond the personal subset. Compare summary with synthetic repair_study under these selection differences.\n')
 print('\n'.join(summary),flush=True)
 return 1 if m['n_errors'] else 0
if __name__=='__main__':sys.exit(main())
