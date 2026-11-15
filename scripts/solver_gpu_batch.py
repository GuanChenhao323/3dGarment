"""Bounded synthetic solver/XPBD study. No real-data or generalisation claim."""
import argparse, copy, csv, hashlib, json, os, subprocess, sys, time
from pathlib import Path


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def progress(out, jobs, state, active=None):
    """Atomic status snapshot; timestamp is UTC, not the server's local timezone."""
    import datetime
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    records = []
    for i, job in enumerate(jobs):
        name = f'{i:03d}_{job["family"]}_{job["arm"]}_{job["stitch"]}_{job["noise_mm"]}'
        d = out / name
        row = dict(case=name, status='pending', static='', seam_mean_mm='', error='')
        if (d/'done.json').exists():
            rep = json.loads((d/'simulation.report.json').read_text())
            row.update(status='completed', static=rep['convergence']['converged'],
                       seam_mean_mm=rep['seam_alignment']['mean_mm'])
        elif name == active:
            row['status'] = 'running'
        elif (d/'failure.json').exists():
            row.update(status='error', error=json.loads((d/'failure.json').read_text())['error'])
        records.append(row)
    counts = {k:sum(r['status']==k for r in records) for k in ['pending','running','completed','error']}
    lines = ['# 实验进度报告', '', f'更新时间（UTC）：{stamp}', f'队列状态：{state}',
             f'队列进程 PID：{os.getpid()}', f'当前案例：{active or "无"}',
             f'完成 {counts["completed"]}/{len(jobs)}；待运行 {counts["pending"]}；运行中 {counts["running"]}；程序错误 {counts["error"]}',
             '', '范围：两个合成基础案例的受控诊断；不是独立真实服装实验。',
             'completed 表示程序执行完成，不代表仿真通过。static 只表示达到静止，不代表可缝制。',
             '若更新时间停止刷新，请核对进程和日志；不能据旧状态认定仍在运行。', '',
             '| 案例 | 执行状态 | 达到静止 | 平均缝线对齐误差 mm |', '|---|---|---|---|']
    for r in records:
        lines.append(f'| {r["case"]} | {r["status"]} | {r["static"]} | {r["seam_mean_mm"]} |')
        if r['error']: lines.append(f'错误：{r["error"]}')
    tmp = out/'progress.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8'); tmp.replace(out/'progress.md')
    tmp = out/'progress.json.tmp'
    dump(tmp, dict(updated_utc=stamp, state=state, pid=os.getpid(), active=active, counts=counts, cases=records))
    tmp.replace(out/'progress.json')


def worker(job, out):
    import numpy as np
    import warp as wp
    from sewable.solver.fixtures import bodice_case, bodice_ease_case
    from sewable.solver import solve, SolverConfig, accepted, residuals
    from sewable.core.synth import inject_seam_error
    from sewable.check import check_pattern
    from sewable.pipeline.mesh import mesh_pattern
    from sewable.pipeline.body import procedural_body
    from sewable.pipeline.place import initial_placement
    from sewable.pipeline.xpbd import XPBDConfig, simulate
    from sewable.pipeline.report import write_report
    from sewable.pipeline.viewer import write_html_viewer
    wp.init()
    assert wp.is_cuda_available(), 'CUDA unavailable; CPU fallback prohibited'
    p, g = (bodice_case if job['family'] == 'bodice' else bodice_ease_case)()
    assert max(abs(v) for v in residuals(p, g).values()) < 0.1, 'Invalid clean reference'
    inp = copy.deepcopy(p) if job['arm'] == 'clean' else inject_seam_error(p, job['stitch'], job['noise_mm'])
    graph = copy.deepcopy(g)
    if job['arm'] == 'wrong':
        c = next(c for c in graph.constraints if c.type == 'seam_equal')
        c.type = 'gather'
        c.args = dict(a=c.args['a'], b=c.args['b'], r=1.2)
        c.provenance = 'configured'
        c.meta['experiment'] = 'deliberately incorrect seam_equal -> gather r=1.2'
    result = None
    q = inp
    if job['arm'] in ('correct', 'wrong'):
        result = solve(inp, graph, SolverConfig(move_budget='fail', max_move_mm=5))
        q = result.pattern
    def points(pat):
        a = []
        for name in sorted(pat.panels):
            panel = pat.panels[name]
            a.extend(panel.vertices)
            for e in panel.edges:
                if hasattr(e, 'pts'):
                    a.extend(e.pts[1:-1])
        return np.asarray(a)
    def error(a, b):
        d = np.linalg.norm(points(a)-points(b), axis=1)
        return {'mean': float(d.mean()), 'p95': float(np.percentile(d,95)), 'max': float(d.max())}
    chk = check_pattern(q, g)
    meta = dict(job=job, solver_accepted=accepted(result) if result else None,
                solver_reason=result.reason if result else None,
                input_error_to_clean_mm=error(inp,p), output_error_to_clean_mm=error(q,p),
                movement_mm=error(q,inp), original_graph_residuals=residuals(q,g),
                supplied_graph_residuals=residuals(q,graph), clean_check=check_pattern(p,g).to_json(),
                output_check=chk.to_json(), rejected_output_simulated_for_diagnosis=bool(result and not accepted(result)))
    p.save(out/'clean.pattern.json'); inp.save(out/'input.pattern.json'); q.save(out/'output.pattern.json')
    g.save(out/'truth.constraints.json'); graph.save(out/'supplied.constraints.json')
    dump(out/'solver.json',meta)
    body = procedural_body()
    mesh = initial_placement(mesh_pattern(q,15),body,q,mode='auto')
    cfg = XPBDConfig.from_yaml('configs/xpbd_default.yaml', backend='warp',device='cuda:0',frame_cap=2400,time_cap_s=300)
    sim = simulate(mesh,body,cfg)
    assert sim.backend == 'warp'
    write_report(sim,chk,out/'simulation.report.json',mesh=mesh,pattern=q,extra=meta)
    write_html_viewer(sim,q,out/'view.html',mesh=mesh,body=body,overlays={'source':p,'solved':q})
    np.savez_compressed(out/'final.npz',positions_mm=sim.final)
    dump(out/'done.json', {'status':'completed','converged':sim.static_frame is not None})


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--worker'); a=ap.parse_args()
    out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    if a.worker:
        worker(json.loads(a.worker),out); return
    import fcntl
    lock=(out/'queue.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[]
    for fam in ['bodice','ease']:
        jobs.append(dict(family=fam,arm='clean',stitch=0,noise_mm=0))
        for stitch in [0,1]:
            for mag in [2,5,10]:
                for arm in ['raw','correct','wrong']:
                    jobs.append(dict(family=fam,arm=arm,stitch=stitch,noise_mm=mag))
    manifest={'jobs':jobs,'mesh_mm':15,'frames':2400,'simulation_limit_s':300,'job_timeout_s':600,
              'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'scope':'synthetic diagnostic, 2 families; no independent garment statistics'}
    mp=out/'manifest.json'
    if mp.exists():
        assert json.loads(mp.read_text())==manifest,'Manifest changed: use a new output directory'
    else: dump(mp,manifest)
    start=time.time()
    queue_state='finished'
    progress(out,jobs,'running')
    for i,j in enumerate(jobs):
        d=out/f'{i:03d}_{j["family"]}_{j["arm"]}_{j["stitch"]}_{j["noise_mm"]}'; d.mkdir(exist_ok=True)
        if (d/'done.json').exists(): continue
        if time.time()-start>4*3600:
            queue_state='time_limit'; break
        print(f'{i+1}/{len(jobs)} {d.name}',flush=True)
        progress(out,jobs,'running',d.name)
        with (out/'events.jsonl').open('a') as events:
            events.write(json.dumps({'time_unix':time.time(),'event':'start','case':d.name})+'\n')
        with (d/'run.log').open('a') as log:
            try:
                r=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--out',str(d),'--worker',json.dumps(j)],stdout=log,stderr=subprocess.STDOUT)
                deadline=time.monotonic()+600
                while r.poll() is None:
                    if time.monotonic()>deadline:
                        r.kill(); r.wait(); raise TimeoutError('Worker exceeded 600 seconds')
                    progress(out,jobs,'running',d.name)
                    time.sleep(10)
                if r.returncode: raise RuntimeError(f'worker exit {r.returncode}; see {d}/run.log')
            except Exception as e:
                dump(d/'failure.json',{'error':str(e)}); print(f'STOPPED: {e}',flush=True)
                queue_state='stopped_on_error'
                progress(out,jobs,queue_state)
                break
        progress(out,jobs,'running')
    progress(out,jobs,queue_state)
    rows=[]
    for d in sorted(out.iterdir()):
        if not d.is_dir() or not (d/'done.json').exists(): continue
        s=json.loads((d/'solver.json').read_text()); r=json.loads((d/'simulation.report.json').read_text())
        rows.append(dict(case=d.name,**s['job'],solver_accepted=s['solver_accepted'],solver_reason=s['solver_reason'],
                         error_to_clean_p95_mm=s['output_error_to_clean_mm']['p95'],move_max_mm=s['movement_mm']['max'],
                         static=r['convergence']['converged'],seam_mean_mm=r['seam_alignment']['mean_mm'],seam_max_mm=r['seam_alignment']['max_mm'],
                         self_intersections=r['penetration'].get('self_intersecting_edges'),runtime_s=r['runtime_s']))
    if rows:
        with (out/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'Completed {len(rows)}/{len(jobs)}; summary: {out}/summary.csv',flush=True)

if __name__=='__main__': main()
