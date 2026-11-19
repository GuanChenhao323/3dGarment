#!/usr/bin/env python3
"""A2 editing and A3 disconnected synthetic scaling; CPU only."""
import argparse, hashlib, json, sys, time, traceback
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from repair_study import provenance,write_csv,copy_graph,residual_metrics
from sewable.core.pattern import Pattern
from sewable.core.constraints import ConstraintGraph
from sewable.core.synth import inject_seam_error
from sewable.solver import solve,SolverConfig,accepted
from sewable.solver.engine import Problem
from sewable.solver.baselines import solve_independent_rules,solve_global_lsq
from sewable.solver.benchmark import make_edit_benchmark,run_benchmark
from sewable.solver.fixtures import _add_dim

def body_graph(p,g):
    g=copy_graph(g)
    if not g.by_type('dimension'):
        n,i=next((n,i) for n,pan in p.panels.items() for i,r in enumerate(pan.roles) if r=='hem')
        _add_dim(g,'study_hem','edge_length',[(n,i)],p.edge((n,i)).length())
    meas={}
    for j,c in enumerate(g.by_type('dimension')):
        key=f'synthetic_measurement_{j}'
        meas[key]=float(c.args['value']);c.args['expr']=key
    g.meta['measurements']=meas
    return g

def edits(items,out,preserve_body=False):
    rows=[];tasks=[]
    methods={'GN_local':solve,'B1':solve_independent_rules,'B2':solve_global_lsq}
    for k,(gid,p,g) in enumerate(items):
        g=copy_graph(g) if preserve_body else body_graph(p,g)
        # Five attempts exercise supported families, with explicitly retained unsupported families.
        bench=make_edit_benchmark([(p,g)],n=5,seed=k)
        # Cycle can repeat sleeve when gather is unavailable: keep the first task per family.
        bench=list({it['family']:it for it in reversed(bench)}.values())
        tasks.append({'garment':gid,'graph':g.to_json(),'tasks':bench,'unsupported':sorted(set(('lengthen_sleeve','widen_hem','gather_ratio','body','vertex'))-{it['family'] for it in bench})})
        for method,fn in methods.items():
            for task in bench:
                captured=[]
                def wrapped(pp,gg,cfg=None,**kw):
                    result=fn(pp,gg,cfg,**kw);captured.append(result);return result
                r=run_benchmark([(p,g)],solver_fn=wrapped,benchmark=[task],cfg=SolverConfig())['items'][0]
                r.update(garment=gid,method=method,task=json.dumps(task['edit']))
                if captured:
                    res=captured[-1];rm=residual_metrics(res.pattern,res.graph)
                    r.update(rm);r['accepted']=accepted(res)
                    pin=0.
                    if task['edit']['kind']=='vertex':
                        e=task['edit'];pin=float(np.linalg.norm(res.pattern.panels[e['panel']].vertices[e['index']]-np.asarray(e['xy'])))
                    r['pin_error_mm']=pin;r['pin_exact']=pin==0.
                    r['success_strict']=bool(rm['hard_ok'] and pin==0.)
                rows.append(r)
        if (k+1)%20==0:print(f'A2 {k+1}/{len(items)}',flush=True)
    write_csv(out/'edits.csv',rows)
    (out/'tasks.json').write_text(json.dumps(tasks))
    lines=['# A2 synthetic editing','',f'{len(items)} garments; {len(rows)} method-task observations.','', '| method | family | n | strict success | benchmark success | accepted | mean displacement mm | max displacement mm | p95 runtime s |','|---|---|---|---|---|---|---|---|---|']
    for method in methods:
        for fam in sorted({r['family'] for r in rows}):
            rr=[r for r in rows if r['method']==method and r['family']==fam]
            good=[r for r in rr if 'mean_change_mm' in r]
            lines.append(f"| {method} | {fam} | {len(rr)} | {sum(r.get('success_strict',False) for r in rr)} | {sum(r['success'] for r in rr)} | {sum(r.get('accepted',False) for r in rr)} | {np.mean([r['mean_change_mm'] for r in good]):.6g} | {max([r['max_change_mm'] for r in good],default=float('nan')):.6g} | {np.quantile([r['runtime_s'] for r in rr],.95):.6g} |")
    return lines

def stack(items,n):
    out={'format':'gslm-lite','version':1,'units':'mm','name':f'stacked_{n}','panels':{},'stitches':[],'meta':{}}
    gg={'format':'constraint-graph','version':1,'constraints':[],'quantities':{},'meta':{}}
    for k,(_,p,g) in enumerate(items[:n]):
        prefix=f'g{k}_';pd=p.to_json();gd=g.to_json();names=set(pd['panels']);qnames=set(gd['quantities'])
        def remap(v):
            if isinstance(v,str) and (v in names or v in qnames):return prefix+v
            if isinstance(v,list):return [remap(a) for a in v]
            if isinstance(v,dict):return {key:remap(a) for key,a in v.items()}
            return v
        for name,pan in pd['panels'].items():out['panels'][prefix+name]=pan
        for s in pd['stitches']:out['stitches'].append(remap(s))
        for c in gd['constraints']:
            c=remap(c);c['id']=prefix+c['id'];gg['constraints'].append(c)
        for name,q in gd['quantities'].items():
            q=remap(q);gg['quantities'][prefix+name]=q
    p=Pattern.from_json(out);g=ConstraintGraph.from_json(gg)
    for k in range(n):p=inject_seam_error(p,k*5,5.)
    return p,g

def scale(items,out):
    bodices=[x for x in items if x[0].startswith('bodice_') and not x[0].startswith('bodice_ease')]
    rows=[]
    for n in (1,2,4,8,16):
        if len(bodices)<n:continue
        p,g=stack(bodices,n)
        n_rows=len(Problem(p,g,SolverConfig()).rows())
        for repeat in range(5):
            for local in ([True,False] if repeat%2==0 else [False,True]):
                t=time.perf_counter();res=solve(p,g,SolverConfig(local_first=local));dt=time.perf_counter()-t
                meta=next((r for r in res.log if 'n_free' in r),{})
                row={'n_garments':n,'repeat':repeat,'method':'GN_local' if local else 'GN_global','runtime_s':dt,'iterations':res.iterations,'accepted':accepted(res),'reason':res.reason,'n_free':meta.get('n_free'),'n_rows':n_rows}
                row.update(residual_metrics(res.pattern,g));rows.append(row)
        print(f'A3 size {n} complete',flush=True)
    write_csv(out/'scaling.csv',rows)
    lines=['# A3 synthetic disconnected scaling','','5 repeated timing runs per configuration; repeats are not independent garments.','', '| n | method | n_free | n_rows | p50 s | p95 s | max s | accepted |','|---|---|---|---|---|---|---|---|']
    for n in sorted({r['n_garments'] for r in rows}):
        for method in ('GN_local','GN_global'):
            rr=[r for r in rows if r['n_garments']==n and r['method']==method];v=[r['runtime_s'] for r in rr]
            lines.append(f"| {n} | {method} | {rr[0]['n_free']} | {rr[0]['n_rows']} | {np.median(v):.6g} | {np.quantile(v,.95):.6g} | {max(v):.6g} | {sum(r['accepted'] for r in rr)}/{len(rr)} |")
    return lines

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--garments',required=True);ap.add_argument('--out',required=True);ap.add_argument('--mode',choices=['edit','scale'],required=True);ap.add_argument('--limit',type=int)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    paths=sorted(Path(a.garments).glob('*.json'));paths=paths[:a.limit] if a.limit else paths
    items=[]
    for path in paths:
        d=json.loads(path.read_text());items.append((d['id'],Pattern.from_json(d['pattern']),ConstraintGraph.from_json(d['graph'])))
    manifest=provenance(sys.argv);manifest.update(study=a.mode,source=str(Path(a.garments).resolve()),n_garments=len(items),threads=1,solver_config=SolverConfig().to_json(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    lines=edits(items,out) if a.mode=='edit' else scale(items,out)
    (out/'summary.md').write_text('\n'.join(lines)+'\n')
    (out/'README.md').write_text('''# Scope\nSynthetic data only. The input is the 200-garment A1 dataset generated with repair-study seed 0. No true-body fit, real GCD, or external simulator claim.\nA2: to exercise body edits, each existing dimension is given a synthetic scalar measurement equal to its original target and identity expression; ease garments get a hem dimension. These are synthetic measurement-response probes, not anthropometrically validated body formulas. Per garment, use the repository make_edit_benchmark, retain one task per supported family, and run exactly the same tasks through run_benchmark for GN_local, B1 and B2. Unsupported families are in tasks.json.\nReport both repository benchmark success (pin tolerance 1e-6 mm) and strict success (independently recomputed hard residual <0.1 mm and pinned vertex exactly unchanged). Acceptance includes solver rejection policy and is separate. Displacement is relative to the entire pre-edit pattern excluding the pinned vertex, not a claim that all measured points lie outside the intended edit region. Errors count as failed tasks.\nA3: stack 1/2/4/8/16 independent bodices with namespaced graphs and inject +5 mm on the first seam of each. They are disconnected components, so this evaluates this topology only, not one increasingly connected garment. Both methods use default configuration except local_first. Five timing repetitions, alternating method order, one CPU thread; no GPU. p95 with n=5 is descriptive, not a population bound.\nAll raw tasks stay on server. Code and results commits are separate; manifest identifies generating commit.\n''')
    print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
