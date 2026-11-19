#!/usr/bin/env python3
"""A2 on S1 accepted real-data subset; preserve harvested measurement expressions."""
import argparse,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance
from edit_scale_study import edits
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import SolverConfig
ap=argparse.ArgumentParser();ap.add_argument('--garments-dir',required=True);ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args()
src=Path(a.garments_dir);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
files=sorted(src.glob('*.json'));files=files[:a.limit] if a.limit else files
items=[]
for p in files:
 d=json.loads(p.read_text());items.append((d['id'],Pattern.from_json(d['pattern']),ConstraintGraph.from_json(d['graph'])))
m=provenance(sys.argv);m.update(study='A2 personal GCD S1 accepted subset',n_garments=len(items),source=str(src.resolve()),solver_config=SolverConfig().to_json(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(out/'manifest.json').write_text(json.dumps(m,indent=2))
if m['git_dirty']:raise RuntimeError('Dirty code')
if not items:raise RuntimeError('No accepted garments')
lines=edits(items,out,preserve_body=True);lines[0]='# A2 personal GCD editing'
(out/'summary.md').write_text('\n'.join(lines)+'\n')
(out/'README.md').write_text('Personal C1 subset, selected by S1 acceptance; original harvested measurement expressions and dimensions preserved. No synthetic body expressions added. make_edit_benchmark generates one retained task per supported family per garment; unsupported families recorded in tasks.json. Same tasks for GN_local/B1/B2. Strict success requires independently computed hard residual <0.1mm and exact pinned-vertex equality, separately report benchmark pin tolerance and solver acceptance. Displacement uses pre-edit geometry excluding the pinned vertex, not a defined unaffected region. Errors are retained in denominator. No claim about the team frozen split.\n')
print('\n'.join(lines))
