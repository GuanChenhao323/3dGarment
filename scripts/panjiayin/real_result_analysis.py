"""Descriptive analysis of committed C1/S1/R1/A1/A3 results; no solver changes."""
import argparse,csv,json,sys,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from repair_study import provenance,residual_metrics,Pattern,ConstraintGraph

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def yes(x):return x=='True'
def write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    base=Path.home()/'sim_outputs'
    s1=base/'s1_full_1795103020';r1=base/'r1_full_1795103184';a1=base/'a1_real_full_1795103045'
    sources=[s1/'projection.csv',s1/'raw.jsonl',r1/'repair.csv',r1/'wrong.csv',r1/'manifest.json',a1/'clean.csv',ROOT/'reports/panjiayin/repair_study/repair.csv',ROOT/'reports/panjiayin/repair_study/wrong.csv',base/'a3_full_1795085591/scaling.csv']
    m=provenance(sys.argv);m['inputs_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    if m['git_dirty']:raise RuntimeError('Dirty code')
    (out/'manifest.json').write_text(json.dumps(m,indent=2))
    rows=read(sources[0]);acc=[r for r in rows if yes(r['accepted'])]
    lines=['# Real-data evidence and timing analysis','',f'S1: {len(rows)} selected garments; {len(acc)} accepted. Personal subset, not frozen evaluation split.','']
    lines+=['## S1 validity and failures',f"Accepted SPR: {sum(yes(r['after_SPR']) for r in acc)}/{len(acc)}; all-output SPR: {sum(yes(r['after_SPR']) for r in rows)}/{len(rows)}."]
    badbefore=[r for r in rows if not yes(r['before_T2'])]
    lines+=[f"Originally T2-failing garments: {len(badbefore)}; after projection T2 passes: {sum(yes(r['after_T2']) for r in badbefore)}. This includes rejected outputs and does not override acceptance."]
    fail=Counter();mirror=Counter();rings=Counter();stall=0
    for line in (s1/'raw.jsonl').open():
        d=json.loads(line);rid=d['id'];row=next(r for r in rows if r['id']==rid)
        if yes(row['accepted']):
            fail.update({i['check'] for i in d['after']['items'] if i['level']=='T1' and i['status']=='fail'})
        for event in d['solver_log']:
            if event.get('event')=='setup':
                for v in event.get('mirrors',{}).values():mirror[str(v.get('eliminated'))]+=1
            if event.get('event')=='neighbourhood':
                for group in event.get('groups',[]):rings[(group.get('ring'),group.get('accepted'))]+=1
            if event.get('reason')=='stalled':stall+=1
    lines += [f'Accepted T1 failure checks (garment counts; overlap possible): {dict(fail)}.',f'Mirror setup elimination counts: {dict(mirror)}.',f'Neighbourhood ring/accepted group counts: {dict(rings)}. These count recorded group attempts.',f'Recorded stalled log events: {stall}.']
    for label,rr in [('all',rows),('accepted',acc)]:
        for key in ['n_free','n_rows','runtime_s','move_max_mm','after_soft_max_mm','iterations']:
            x=np.array([float(r[key]) for r in rr]);lines.append(f'{label} {key}: median={np.median(x):.6g}, p95={np.quantile(x,.95):.6g}, max={max(x):.6g}.')
        lines.append(f"{label} soft residual >0.1mm with hard constraints met: {sum(yes(r['soft_unmet_with_hard_met']) for r in rr)}/{len(rr)} (residual indicator, not proof of causal conflict).")
    failures=[{k:r[k] for k in ('id','family','reason','runtime_s','move_max_mm','after_hard_max_mm','after_T1','after_T2')} for r in rows if not yes(r['accepted'])]
    write(out/'projection_failures.csv',failures)
    lines+=['Per-case failures, with garment family, are in projection_failures.csv.','No instrumented row/Jacobian/linear-solve/write-back time split; no max_step sweep or generator-output diagnosis. Single recorded timings cannot establish causal scaling or a universal one-second bound. Mirror elimination is not a separate vertex-map ablation.']
    # Exact reason for the R1 selection difference, without silently replacing inputs.
    excluded=[]
    for item in json.loads((r1/'manifest.json').read_text())['excluded']:
        d=json.loads((s1/'accepted'/(item['id']+'.json')).read_text());p=Pattern.from_json(d['pattern']);g=ConstraintGraph.from_json(d['graph']);v=residual_metrics(p,g)
        excluded.append({'id':item['id'],'n_stitches':len(p.stitches),'hard_ok':v['hard_ok'],'hard_max_mm':v['hard_max_mm']})
    write(out/'repair_exclusions.csv',excluded)
    lines+=['','## R1: synthetic and personal real subset side by side','The real reference is S1-projected geometry; synthetic references are generated feasible templates. Different populations: comparisons are descriptive, not a paired test of domain effects. Five S1 accepted exports were excluded from repair; exact stitch counts and residuals are in repair_exclusions.csv.','| dataset | method | n | accepted | hard_ok | median recovery | median untouched moved fraction | median runtime ms |','|---|---|---|---|---|---|---|---|']
    comparisons=[];wrongrows=[]
    for dataset,path in [('synthetic',ROOT/'reports/panjiayin/repair_study'),('real',r1)]:
        rr=read(path/'repair.csv')
        for method in ['B0','B1','B2','GN_global','GN_local']:
            sub=[r for r in rr if r['method']==method]
            v={'dataset':dataset,'method':method,'n':len(sub),'accepted':sum(yes(r['accepted']) for r in sub),'hard_ok':sum(yes(r['hard_ok']) for r in sub)}
            for key in ['inj_recovery','untouched_moved_frac','runtime_s']:v[key]=float(np.nanmedian([float(r[key]) for r in sub]))
            comparisons.append(v);lines.append(f"| {dataset} | {method} | {v['n']} | {v['accepted']} | {v['hard_ok']} | {v['inj_recovery']:.4f} | {v['untouched_moved_frac']:.4f} | {1000*v['runtime_s']:.3f} |")
        counts=Counter((r['kind'],r['outcome']) for r in read(path/'wrong.csv'))
        wrongrows.extend({'dataset':dataset,'kind':k,'outcome':o,'n':n} for (k,o),n in sorted(counts.items()))
    write(out/'repair_comparison.csv',comparisons);write(out/'wrong_outcomes.csv',wrongrows)
    lines+=['','Wrong-declaration outcomes are in wrong_outcomes.csv. Displacement-budget rejection is not semantic recognition of a wrong declaration. Accepted_undetected cases remain failures of declaration detection.','', '## A1 real compiler', (a1/'summary.md').read_text()]
    findings=Counter()
    for r in read(a1/'clean.csv'):
        for key in ['T1_pass','T2_pass','T3_pass','chord_ok','spacing_ok']:findings[key]+=not yes(r[key])
    lines.append(f'Failures by check (overlap possible): {dict(findings)}. Independent DXF round-trip success does not imply notch/spacing/chord success.')
    # Render directly from source CSV, with every real garment retained.
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for flag,col,marker,label in [(True,'#0072B2','o','Accepted (170)'),(False,'#D55E00','x','Rejected (24)')]:
        sub=[r for r in rows if yes(r['accepted'])==flag];axs[0].scatter([int(r['n_free']) for r in sub],[float(r['runtime_s']) for r in sub],s=23,c=col,marker=marker,label=label,alpha=.8)
    axs[0].set_yscale('log');axs[0].axhline(1,color='.4',linestyle='--',linewidth=1,label='1 second');axs[0].set(xlabel='Free variables',ylabel='Projection runtime (s, log scale)',title='A. Personal GCD subset (194 garments)');axs[0].legend(fontsize=8)
    scale=read(sources[-1])
    for method,col,mark in [('GN_local','#0072B2','o'),('GN_global','#D55E00','s')]:
        x=[];y=[];lo=[];hi=[]
        for n in sorted({int(r['n_free']) for r in scale}):
            v=[float(r['runtime_s']) for r in scale if r['method']==method and int(r['n_free'])==n];mid=np.median(v);x.append(n);y.append(mid);lo.append(mid-min(v));hi.append(max(v)-mid)
        axs[1].errorbar(x,y,yerr=[lo,hi],marker=mark,color=col,label=method,capsize=3)
    axs[1].set(xlabel='Free variables',ylabel='Projection runtime (s)',title='B. Disconnected synthetic bodices',ylim=(0,None));axs[1].legend(fontsize=8)
    for ax in axs:ax.grid(alpha=.2)
    fig.savefig(out/'runtime_scaling.png',dpi=180);fig.savefig(out/'runtime_scaling.pdf');plt.close(fig)
    lines+=['','## Figure','runtime_scaling: A shows one recorded solve per real garment, log runtime axis, no omitted failures. B shows medians with min–max bars over five timing repeats per size/method; repeats are not independent garments. Disconnected topology only. Serifs use installed DejaVu Serif.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    (out/'README.md').write_text('Reproducible descriptive reanalysis of previously committed results. Source paths/hashes and analysis git commit are in manifest. No new solver or compiler measurements; no shared code edits. Counts are garment-level unless explicitly labelled runs or recorded events. All negative outcomes retained. See summary and source study manifests for population selection and measurement definitions.\n')
    print('\n'.join(lines[:20]))
if __name__=='__main__':main()
