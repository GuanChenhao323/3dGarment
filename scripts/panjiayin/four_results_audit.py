import csv,json,collections
from pathlib import Path
b=Path.home()/'sim_outputs'
def read(s):return list(csv.DictReader((b/s).open()))
def yes(r,k):return r.get(k)=='True'
out={}
for arm,src in [('s1','approved_s1_validated_1795202643'),('edit','approved_edit_validated_1795202643')]:
 rows=read(src+'/results.csv');key=lambda r:(r['garment'],r['family']);old={key(r):r for r in rows if r['method']=='GN_local'};new=[r for r in rows if r['method']=='GN_geometry'];rr={}
 for method in sorted({r['method'] for r in rows}):
  ss=[r for r in rows if r['method']==method];rr[method]={k:sum(yes(r,k) for r in ss) for k in ['success_strict','accepted','manufacturable','hard_soft_manufacturable','repeat_pattern_exact','repeat_residual_exact','repeat_outcome_exact','accepted_fixed_point_exact']};rr[method].update(n=len(ss),errors=sum(bool(r.get('error')) for r in ss),reasons=dict(collections.Counter(r.get('reason') for r in ss)))
 pairs=collections.Counter((yes(old[key(r)],'manufacturable'),yes(r,'manufacturable')) for r in new)
 rr['pairs']={str(k):v for k,v in pairs.items()};rr['repeat_failures']=[{k:r.get(k) for k in ['garment','family','reason','repeat_pattern_exact','repeat_residual_exact','repeat_outcome_exact','accepted_fixed_point_exact']} for r in new if not all(yes(r,k) for k in ['repeat_pattern_exact','repeat_residual_exact','repeat_outcome_exact']) or (yes(r,'manufacturable') and not yes(r,'accepted_fixed_point_exact'))]
 if arm=='edit':
  previous={ (r['garment'],r['family'],r['method']):r for r in read('edit_spr_full_1795181750/results.csv')};diff=[]
  for r in rows:
   k=(r['garment'],r['family'],r['method'])
   if k not in previous:continue
   for f in ['success_strict','accepted','reason']:
    if r.get(f)!=previous[k].get(f):diff.append(dict(key=k,field=f,old=previous[k].get(f),new=r.get(f)))
  rr['legacy_status_mismatches']=diff
 out[arm]=rr
for mode in ['chord','strict']:
 rows=read('approved_compile_'+mode+'_1795202450/results.csv');out[mode]={}
 for kind,oldsrc in [('real','p3a_real_1795182030'),('synthetic','p3a_synthetic_1795182030')]:
  rr=[r for r in rows if r['kind']==kind];old=read(oldsrc+'/clean.csv');out[mode][kind]=dict(n=len(rr),compiled=sum(yes(r,'compiled') for r in rr),errors=sum(bool(r.get('error')) for r in rr),conflicts=dict(collections.Counter(r.get('conflict') for r in rr if r.get('conflict'))),old_joint_chord_spacing=sum(yes(r,'chord_ok') and yes(r,'spacing_ok') for r in old),new_joint_chord_spacing=sum(yes(r,'chord_ok') and yes(r,'spacing_ok') for r in rr))
print(json.dumps(out,indent=2))
