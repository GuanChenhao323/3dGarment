#!/usr/bin/env python3
import argparse,json,csv,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv
from sewable.core.pattern import Pattern
from sewable.core.geometry import douglas_peucker,decimate_min_spacing
from sewable.core.synth import inject_spike
from sewable.compile import geom
from sewable.check.t1_cut import vertex_angle

a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--out',required=True);a=a.parse_args()
src=Path(a.source);out=Path(a.out);out.mkdir(exist_ok=False,parents=True)
m=provenance(sys.argv);m['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();(out/'manifest.json').write_text(json.dumps(m,indent=2))
clean=list(csv.DictReader((src/'clean.csv').open()));bad={r['id'] for r in clean if r['chord_ok']=='False'}
rows=[];spikes=[]
for path in sorted((src/'garments').glob('*.json')):
 d=json.loads(path.read_text());p=Pattern.from_json(d['pattern'])
 q=inject_spike(p,next(iter(p.panels)),0,300)
 angle=min(vertex_angle(pan.edges[k-1],pan.edges[k]) for pan in q.panels.values() for k in range(pan.n_edges()))
 spikes.append({'id':d['id'],'min_tangent_angle_deg':angle,'below_fail_threshold':angle<20,'below_warn_threshold':angle<=45})
 if d['id'] not in bad:continue
 for name,pan in p.panels.items():
  for ei,e in enumerate(pan.edges):
   raw=e.flatten(.1);dp=douglas_peucker(raw,.1);dec=decimate_min_spacing(dp,3.)
   pts=np.array([e.point(float(t)) for t in np.linspace(0,1,10001)])
   vals=[float(geom.point_polyline_distance(pts,poly,False).max()) for poly in (raw,dp,dec)]
   if vals[-1]>.1:rows.append({'id':d['id'],'panel':name,'edge':ei,'flatten_error_mm':vals[0],'dp_error_mm':vals[1],'decimation_error_mm':vals[2]})
write_csv(out/'chord_failures.csv',rows);write_csv(out/'spike_angles.csv',spikes)
lines=['# A1 follow-up diagnostics','',f'{len(bad)} garments flagged by the 1001-point check; {len(rows)} violating edges confirmed using 10001 points.',f'Final max error: {max(r["decimation_error_mm"] for r in rows):.9f} mm.',f'Edges already >0.1 mm after flatten: {sum(r["flatten_error_mm"]>.1 for r in rows)}; after DP: {sum(r["dp_error_mm"]>.1 for r in rows)}.',f'Spike injection: {sum(r["below_fail_threshold"] for r in spikes)}/{len(spikes)} garments below 20 degrees; {sum(r["below_warn_threshold"] for r in spikes)}/{len(spikes)} at or below 45 degrees.','No shared compiler/checker code was changed.']
(out/'summary.md').write_text('\n'.join(lines)+'\n');(out/'README.md').write_text('Dense sampling diagnoses the existing A1 observations, not a replacement evaluation. Chord tests separate flatten, Douglas–Peucker and spacing decimation. Spike angles use the same tangent-based geometric definition as SewCheck: missing T1 failures cannot be called false negatives when the injected geometry never crosses 20 degrees.\n')
print('\n'.join(lines))
