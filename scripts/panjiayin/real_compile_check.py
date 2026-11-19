#!/usr/bin/env python3
"""A1 extension on non-quarantined C1 stored patterns (before S1 projection)."""
import argparse,json,sys,time,traceback,hashlib,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
from compile_check_study import clean_metrics,LEVELS
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.compile import CompileProfile

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--harvest',required=True);ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args()
 src=Path(a.harvest);out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'dxf').mkdir()
 selected=[d for d in map(json.loads,(src/'harvest_index.jsonl').read_text().splitlines()) if not d.get('error') and not d.get('quarantined')]
 if a.limit:selected=selected[:a.limit]
 m=provenance(sys.argv);m.update(study='A1 C1 stored GCD extension',n_selected=len(selected),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());(out/'manifest.json').write_text(json.dumps(m,indent=2))
 if m['git_dirty']:raise RuntimeError('Dirty code')
 prof=CompileProfile.from_yaml(ROOT/'configs/compile_default.yaml');prof.creation_datetime='2026-11-19 00:00:00'
 rows=[]
 with (out/'raw.jsonl').open('w') as raw:
  for k,d in enumerate(selected):
   row={'id':d['id'],'family':d.get('family')};t=time.perf_counter()
   try:
    p=Pattern.load(src/(d['id']+'.pattern.json'));g=ConstraintGraph.load(src/(d['id']+'.constraints.json'))
    r,rep,audit=clean_metrics(p,g,out/'dxf'/(d['id']+'.dxf'),prof);row.update(r);raw.write(json.dumps({'id':d['id'],'report':rep,'audit':audit})+'\n')
   except Exception:row['error']=traceback.format_exc()
   row['runtime_s']=time.perf_counter()-t;rows.append(row);write_csv(out/'clean.csv',rows)
   print(f'{k+1}/{len(selected)} {d["id"]}: {row.get("error","ok").splitlines()[-1]}',flush=True)
 lines=['# A1 C1 stored-pattern compiler extension','',f'Non-quarantined stored patterns: {len(rows)}; execution errors: {sum(bool(r.get("error")) for r in rows)}.','| metric | pass / selected |','|---|---|']
 for key in [lv+'_pass' for lv in LEVELS]+['audit_pass','chord_ok','spacing_ok','profile_ok']:lines.append(f'| {key} | {sum(bool(r.get(key)) for r in rows)}/{len(rows)} |')
 (out/'summary.md').write_text('\n'.join(lines)+'\n')
 (out/'README.md').write_text('A1 real-data extension uses C1 non-quarantined stored geometry BEFORE S1, including patterns whose geometric or seam checks fail. This is not an S1-accepted sample. Same compile_default profile and metric code as synthetic A1; no shared code changes. Exceptions retained and counted as failures in selected-sample denominator. T3/audit success is separate from chord/spacing/profile success. Chord errors are sampled estimates. No added defect injection here; synthetic A1 supplied controlled defects. Raw DXF and full reports stay on server. No commercial CAD claim.\n')
 print('\n'.join(lines))
if __name__=='__main__':main()
