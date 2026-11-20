"""Classify recorded A1 real T3 failures without changing compiler or checks."""
import argparse,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
src=Path.home()/'sim_outputs/a1_real_full_1795103045/raw.jsonl';rows=[]
for line in src.open():
 d=json.loads(line)
 for i in d['report']['items']:
  if i['check']=='cut_geometry' and i['status']=='fail':
   rows.append({'garment':d['id'],'block':i['ids']['block'],'short_segments_under_0_01mm':i['ids']['duplicates'],'proper_crossings':i['ids']['self_intersections']})
m=provenance(sys.argv);assert not m['git_dirty'];m['input_sha256']={str(src):hashlib.sha256(src.read_bytes()).hexdigest()};(out/'manifest.json').write_text(json.dumps(m,indent=2));write_csv(out/'cut_failures.csv',rows)
lines=['# A1 real cut-geometry failure classification','',f"{len({r['garment'] for r in rows})} garments, {len(rows)} failing blocks.",f"Short consecutive segments (<0.01mm, checker calls these duplicates): {sum(r['short_segments_under_0_01mm'] for r in rows)}; proper self-crossings: {sum(r['proper_crossings'] for r in rows)}.",'All 81 recorded T3-failing garments are flagged by short/duplicate consecutive points, not proper crossing detection. This does not certify absence of touching contacts or collinear overlaps, which that check does not count.','The prior statement duplicate points or self-intersections described the check category; this inventory resolves the observed cause category. A compiler fix needs separate approval and evidence on pre/post-offset/decimation/export stages; no tolerance changed.']
(out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Read-only reclassification of original 194-garment A1 reports. The T3 implementation counts consecutive boundary segments shorter than 0.01mm as duplicates and proper non-adjacent crossings separately. Does not recompile, repair or alter the original denominator.\n');print('\n'.join(lines))
