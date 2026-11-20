"""Recompile unchanged cached A1 real and synthetic inputs after approved P3a."""
import sys,json,hashlib,time,traceback,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
from compile_check_study import clean_metrics,LEVELS
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.compile import CompileProfile
BASE=Path.home()/'sim_outputs'
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--kind',choices=['real','synthetic'],required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'dxf').mkdir()
 src=BASE/('c1_full_1795102859/harvest' if a.kind=='real' else 'a1_full_1795085364/garments')
 if a.kind=='real':items=[(d['id'],d.get('family'),[src/(d['id']+'.pattern.json'),src/(d['id']+'.constraints.json')]) for d in map(json.loads,(src/'harvest_index.jsonl').read_text().splitlines()) if not d.get('error') and not d.get('quarantined')]
 else:items=[(p.stem,json.loads(p.read_text()).get('family'),[p]) for p in sorted(src.glob('*.json'))]
 m=provenance(sys.argv);assert not m['git_dirty'];m.update(kind=a.kind,n=len(items),input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for _,_,paths in items for p in paths});(out/'manifest.json').write_text(json.dumps(m,indent=2))
 prof=CompileProfile.from_yaml(ROOT/'configs/compile_default.yaml');prof.creation_datetime='2026-11-19 00:00:00';rows=[]
 with (out/'raw.jsonl').open('w') as raw:
  for k,(gid,fam,paths) in enumerate(items):
   r=dict(id=gid,family=fam);t=time.perf_counter()
   try:
    if len(paths)==2:p=Pattern.load(paths[0]);g=ConstraintGraph.load(paths[1])
    else:d=json.loads(paths[0].read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph'])
    rr,rep,audit=clean_metrics(p,g,out/'dxf'/(gid+'.dxf'),prof);r.update(rr);raw.write(json.dumps(dict(id=gid,report=rep,audit=audit))+'\n');raw.flush()
   except Exception:r['error']=traceback.format_exc()
   r['runtime_s']=time.perf_counter()-t;rows.append(r);write_csv(out/'clean.csv',rows);print(f'{k+1}/{len(items)} {gid}: '+('error' if r.get('error') else 'ok'),flush=True)
 lines=['# P3a cached A1 '+a.kind+' validation','',f'Selected {len(rows)}; exceptions {sum(bool(r.get("error")) for r in rows)}.','| metric | pass |','|---|---|']
 for key in [lv+'_pass' for lv in LEVELS]+['audit_pass','chord_ok','spacing_ok','profile_ok']:lines.append(f'| {key} | {sum(bool(r.get(key)) for r in rows)}/{len(rows)} |')
 (out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Recompile fixed cached A1 inputs, real C1 before S1 (194) or original synthetic seed0 four families (200). Only approved P3a shared DXF/T3 changes; unchanged compile profile, chord, spacing and acceptance rules. No new defect injection, no commercial CAD import. Exceptions count against all-selected denominator. Input hashes in manifest. Raw DXF and reports remain server-side.\n');print('\n'.join(lines))
if __name__=='__main__':main()
