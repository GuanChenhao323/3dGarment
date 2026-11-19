#!/usr/bin/env python3
"""C1: reproducible personal default-body subset, program-backed harvesting only."""
import argparse,collections,csv,hashlib,json,random,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.check.seamline import seam_line_residual

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--n',type=int,default=20);ap.add_argument('--out',required=True);a=ap.parse_args()
 out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 src=Path('/home/nvme04/datasets/garment/garmentcode-v2/data/garments_5000_0/default_body')
 ids=sorted(p for p in src.iterdir() if p.is_dir() and p.name.startswith('rand_'))
 selected=random.Random(0).sample(ids,min(200,len(ids)))[:a.n]
 subset=out/'subset/default_body';subset.mkdir(parents=True)
 for p in selected:(subset/p.name).symlink_to(p,target_is_directory=True)
 m=provenance(sys.argv);m.update(study='C1 personal GCD default-body pilot',n_selected=len(selected),selected=[str(p) for p in selected],workers=2,seed=0,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),garmentcode_commit=subprocess.check_output(['git','-C',str(Path.home()/'GarmentCode-pilot-ssh'),'rev-parse','HEAD'],text=True).strip(),dependencies=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
 (out/'manifest.json').write_text(json.dumps(m,indent=2))
 if m['git_dirty']:raise RuntimeError('Refuse dirty-code scientific run')
 cmd=[sys.executable,'scripts/harvest_gcd.py','harvest','--config','configs/panjiayin/harvest_pilot.yaml','--backend','pygarment','--workers','2','--limit-dir',str(out/'subset'),'--out',str(out/'harvest'),'--selected-subset']
 m['command']=cmd;(out/'manifest.json').write_text(json.dumps(m,indent=2))
 print(f'Start {len(selected)} selected garments in {out}',flush=True)
 with (out/'harvest.log').open('w') as f:rc=subprocess.call(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
 rows=[json.loads(x) for x in (out/'harvest/harvest_index.jsonl').read_text().splitlines() if x.strip()]
 table=[];seams=[];counts=collections.Counter()
 for d in rows:
  row={'id':d['id'],'family':d.get('family'),'error':d.get('error'),'quarantined':d.get('quarantined'),'mode':d.get('mode'),'coverage':d.get('coverage'),'max_residual_mm':d.get('max_residual_mm')};table.append(row)
  if d.get('error'):continue
  p=Pattern.load(out/'harvest'/(d['id']+'.pattern.json'));g=ConstraintGraph.load(out/'harvest'/(d['id']+'.constraints.json'))
  counts.update(c.type for c in g.constraints)
  for st in p.stitches:
   rel=g.seam_relation_for_stitch(st.a,st.b)
   if rel is None:seams.append({'id':d['id'],'covered':False});continue
   la=p.edge(rel.args['a']).length();lb=p.edge(rel.args['b']).length();r=rel.args.get('r',rel.args.get('r_max',1.))
   val=seam_line_residual(rel.type,la,lb,r)
   seams.append({'id':d['id'],'covered':True,'type':rel.type,'residual_mm':float(val),'quarantined':bool(d.get('quarantined'))})
 write_csv(out/'garments.csv',table);write_csv(out/'seams.csv',seams)
 values=[d['residual_mm'] for d in seams if d.get('covered')];good=[d for d in rows if not d.get('error') and not d.get('quarantined')]
 lines=['# C1 personal GCD pilot','',f'Selected: {len(selected)}; index records: {len(rows)}; errors: {sum(bool(d.get("error")) for d in rows)}; quarantined: {sum(bool(d.get("quarantined")) for d in rows)}; usable: {len(good)}.',f'Backend modes: {dict(collections.Counter(d.get("mode") for d in rows))}.',f'Constraint counts (all successfully harvested, including quarantined): {dict(counts)}.',f'Seam coverage: {sum(bool(d.get("covered")) for d in seams)}/{len(seams)}.',f'Stored-geometry seam residual >3mm: {sum(v>3 for v in values)}/{len(values)}; p50={np.median(values) if values else "NA"}; p95={np.quantile(values,.95) if values else "NA"}; max={max(values) if values else "NA"}.',f'Harvest command exit: {rc}.']
 (out/'summary.md').write_text('\n'.join(lines)+'\n')
 (out/'README.md').write_text('Personal pilot, not the frozen team split. Seed 0 draws 200 from sorted garments_5000_0/default_body directories; a 20-item development pilot uses the first 20 of this same sample. Full-run 200 includes these 20, not 220 independent samples. Shared data is read-only, selected through personal symlinks. GarmentCode d449629 with pygarment 2.0.2 source; only harvesting imports installed in dedicated venv. Backend explicitly pygarment, no geometry-only fallback. The repository selected-subset flag reports the full-batch unit check as skipped; batch values still recorded in harvest_summary.json. Report quarantine and errors before solver selection. Seam residual uses declared plain/ease/gather factors on stored geometry, all successful harvests including quarantine; the filtered S1 cohort is separate.\n')
 m['harvest_exit']=rc;m['usable']=len(good);m['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());(out/'manifest.json').write_text(json.dumps(m,indent=2))
 print('\n'.join(lines),flush=True)
 return rc or (1 if len(good)<len(selected)/2 else 0)
if __name__=='__main__':sys.exit(main())
