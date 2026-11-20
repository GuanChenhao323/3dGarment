"""Independently classify the recorded cut failures by actual written DXF distances."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from sewable.check.audit import reparse_dxf
from repair_study import provenance,write_csv
ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
base=Path.home()/'sim_outputs';source=base/'cut_failure_inventory_1795172271/cut_failures.csv';items=list(csv.DictReader(source.open()));cache={};rows=[];hashes={str(source):hashlib.sha256(source.read_bytes()).hexdigest()}
for r in items:
 gid=r['garment'];path=base/'a1_real_full_1795103045/dxf'/(gid+'.dxf')
 if gid not in cache:cache[gid]=reparse_dxf(path);hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
 q=np.asarray(cache[gid]['pieces'][r['block']]['cut'][0]);q=q[:-1] if np.linalg.norm(q[0]-q[-1])<1e-6 else q;lengths=np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1)
 for i,v in enumerate(lengths):
  if v<.01:rows.append(dict(garment=gid,block=r['block'],segment=i,length_mm=float(v),exact_zero=bool(v==0),threshold_roundoff=bool(v>0 and abs(v-.01)<1e-9)))
m=provenance(sys.argv);assert not m['git_dirty'];m['input_sha256']=hashes;(out/'manifest.json').write_text(json.dumps(m,indent=2));write_csv(out/'short_segments.csv',rows)
summary=f"# Written DXF short-segment audit\n\n{len(rows)} segments flagged by strict <0.01mm comparison: {sum(r['exact_zero'] for r in rows)} exactly zero; {sum(r['threshold_roundoff'] for r in rows)} within 1e-9mm of 0.01mm.\n"
(out/'summary.md').write_text(summary);(out/'README.md').write_text('Independent reparse of original A1 real DXF files for the previously failing blocks. No compiler/checker change. Exactly zero is distinct from floating-point boundary comparison. Source file hashes retained.\n');print(summary)
