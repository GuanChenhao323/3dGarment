"""Reproduce five S1 export failures; diagnostic only, never replace study inputs."""
import argparse,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,residual_metrics,write_csv
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.solver import solve,SolverConfig,accepted
ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
base=Path.home()/'sim_outputs';harvest=base/'c1_full_1795102859/harvest'
excluded=json.loads((base/'r1_full_1795103184/manifest.json').read_text())['excluded']
m=provenance(sys.argv);m['input_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for d in excluded for p in [harvest/(d['id']+'.pattern.json'),harvest/(d['id']+'.constraints.json')]}
if m['git_dirty']:raise RuntimeError('Dirty code')
(out/'manifest.json').write_text(json.dumps(m,indent=2));rows=[]
for d in excluded:
 gid=d['id'];p=Pattern.load(harvest/(gid+'.pattern.json'));g=ConstraintGraph.load(harvest/(gid+'.constraints.json'));res=solve(p,g,SolverConfig(move_budget='fail',max_move_mm=5))
 rounded=res.pattern.to_json();full=json.loads(json.dumps(rounded))
 for name,panel in res.pattern.panels.items():
  full['panels'][name]['vertices']=panel.vertices.tolist()
  for edge,ej in zip(panel.edges,full['panels'][name]['edges']):
   if edge.kind in ('quadratic','cubic'):ej['ctrl']=[c.tolist() for c in edge.pts[1:-1]]
 r={'id':gid,'accepted':accepted(res)}
 for label,pattern in [('memory',res.pattern),('default_export',Pattern.from_json(rounded)),('full_precision_export',Pattern.from_json(full))]:
  metrics=residual_metrics(pattern,g);r[label+'_hard_max_mm']=metrics['hard_max_mm'];r[label+'_hard_ok']=metrics['hard_ok']
 rows.append(r)
write_csv(out/'precision.csv',rows)
lines=['# S1 export precision diagnostic','','Five cases excluded by the independent R1 <0.1 mm eligibility check. Re-solve original C1 inputs using the unchanged S1 solver configuration; compare memory, default four-decimal JSON, and a diagnostic full-float coordinate/control-point JSON round-trip. No production serializer changes or replacement of original experiments.','', '| id | memory mm | default JSON mm | full precision JSON mm |','|---|---|---|---|']
for r in rows:lines.append(f"| {r['id']} | {r['memory_hard_max_mm']:.9g} | {r['default_export_hard_max_mm']:.9g} | {r['full_precision_export_hard_max_mm']:.9g} |")
(out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Diagnostic of an observed export failure, not five new independent study samples. Full precision is an experimental serialization control in this personal script, not a shared-code patch. Sources are hashed in manifest. The R1/A2 population and previously reported results remain unchanged.\n');print('\n'.join(lines))
