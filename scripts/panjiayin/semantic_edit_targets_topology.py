"""Map GarmentCode semantic interfaces to stored CCW edge references."""
import argparse,copy,hashlib,json,sys,traceback,contextlib,io
from pathlib import Path
import numpy as np,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));GC=Path.home()/'GarmentCode-pilot-ssh';sys.path.insert(0,str(GC))
from assets.garment_programs.meta_garment import MetaGarment
from assets.bodies.body_params import BodyParameters
from sewable.core.pattern import Pattern,load_garmentcode
from sewable.harvest.hooks import tree_panels,EdgeResolver
from repair_study import provenance,write_csv

def components(root):
 seen=set();todo=[root]
 while todo:
  o=todo.pop()
  if id(o) in seen:continue
  seen.add(id(o));yield o
  todo.extend(v for v in vars(o).values() if hasattr(v,'assembly') and not isinstance(v,type))
  todo.extend(getattr(o,'subs',[]) or [])

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--limit',type=int);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 src=Path.home()/'sim_outputs/s1_full_1795103020/accepted';files=sorted(src.glob('*.json'));files=files[:a.limit] if a.limit else files
 m=provenance(sys.argv);assert not m['git_dirty'];m['inputs_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files};(out/'manifest.json').write_text(json.dumps(m,indent=2))
 rows=[];targets=[]
 for k,p in enumerate(files):
  d=json.loads(p.read_text());gid=d['id'];designid=gid.split('__')[-1];raw=Path('/home/nvme04/datasets/garment/garmentcode-v2/data/garments_5000_0/default_body')/designid
  row={'id':gid,'sleeve_targets':0,'hem_targets':0,'error':''}
  try:
   design=yaml.safe_load((raw/(designid+'_design_params.yaml')).read_text())['design']
   body=BodyParameters(str(raw/(designid+'_body_measurements.yaml')))
   with contextlib.redirect_stdout(io.StringIO()):
    garment=MetaGarment(designid,body,copy.deepcopy(design));spec=garment.assembly().spec
   generated=load_garmentcode(spec);stored=load_garmentcode(raw/(designid+'_specification.json'))
   assert set(stored.panels)==set(generated.panels),'panel topology mismatch'
   for n,pan in stored.panels.items():
    q=generated.panels[n];assert pan.endpoints==q.endpoints and [e.kind for e in pan.edges]==[e.kind for e in q.edges],'edge topology mismatch'
   delta=max(float(np.max(np.linalg.norm(stored.panels[n].vertices-generated.panels[n].vertices,axis=1))) for n in stored.panels);row['max_vertex_deviation_mm']=delta
   recorded=d['pattern']['meta']['reinstantiation']
   assert recorded['topology_equal'],'C1 topology mismatch'
   row['c1_recorded_deviation_mm']=recorded['max_vertex_dev_mm']
   assert abs(delta-recorded['max_vertex_dev_mm'])<1e-5,'reconstruction drift differs from original C1 record'
   seamset=lambda pat:{frozenset((tuple(s.a),tuple(s.b))) for s in pat.stitches}
   assert seamset(stored)==seamset(generated),'stitch correspondence mismatch'
   resolver=EdgeResolver(tree_panels(garment),spec,stored);assert not resolver.problems,str(resolver.problems)
   stitched={tuple(x) for s in stored.stitches for x in (s.a,s.b)};refs=[]
   for obj in components(garment):
    # Explicit SleevePanel longitudinal bottom interface, not geometric/name guessing.
    if type(obj).__name__=='SleevePanel':
     for e in obj.interfaces['bottom'].edges:
      r=resolver.resolve(e)
      if r is not None:refs.append({'family':'lengthen_sleeve','ref':list(r),'source':f'{obj.name}.interfaces.bottom','definition':'sleeve longitudinal side-seam edge length +10mm'})
   terminal=garment.subs[-1]
   bottom=getattr(terminal,'interfaces',{}).get('bottom')
   if bottom is not None:
    for e in bottom.edges:
     r=resolver.resolve(e)
     if r is not None and r not in stitched:refs.append({'family':'widen_hem','ref':list(r),'source':f'{terminal.name}.interfaces.bottom','definition':'one free terminal bottom-edge arc length +10mm; not total circumference'})
   refs=list({(r['family'],tuple(r['ref'])):r for r in refs}.values())
   for fam in ['lengthen_sleeve','widen_hem']:row[{'lengthen_sleeve':'sleeve_targets','widen_hem':'hem_targets'}[fam]]=sum(r['family']==fam for r in refs)
   targets.append({'id':gid,'targets':sorted(refs,key=lambda r:(r['family'],r['ref']))})
  except Exception:row['error']=traceback.format_exc()
  rows.append(row);write_csv(out/'coverage.csv',rows);(out/'targets.json').write_text(json.dumps(targets))
  if (k+1)%20==0:print(f'{k+1}/{len(files)}',flush=True)
 summary=f"# Topology-validated semantic target recovery\n\n{len(rows)} garments; {sum(bool(r['error']) for r in rows)} mapping errors; sleeve eligible {sum(r['sleeve_targets']>0 for r in rows)}; hem eligible {sum(r['hem_targets']>0 for r in rows)}.\n"
 (out/'summary.md').write_text(summary);(out/'README.md').write_text('Regenerate original GarmentCode d449629 program from raw body/design. Require identical panel/edge topology and seam-pair correspondence; reconstructed maximum vertex deviation must reproduce the original C1 recorded deviation within 1e-5mm. Following existing C1 D-009 semantics, geometry drift is recorded, not used to replace the stored pattern. Use EdgeResolver to map program interfaces onto stored CCW edge indices. SleevePanel.bottom is the longitudinal side seam; final garment component.bottom supplies terminal lower opening edges, filtered to unstitched edges. These are edge-length benchmark tasks, not full parametric sleeve-length or circumference edits. Missing interfaces and mapping exceptions remain recorded. No shared labels/code/geometry modified.\n');print(summary)
if __name__=='__main__':main()
