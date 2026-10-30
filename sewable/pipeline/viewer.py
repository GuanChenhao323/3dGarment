"""D4 viewer: self-contained HTML (three.js from cdnjs, pinned r128) + matplotlib PNG of the 2D panels.

The HTML embeds all data as JSON (subsampled frames, faces, per-panel colours, seam vertex pairs with ids and
alignment error, optional body mesh) and the panel PNG as base64, so the single file can be mailed or attached
to a report. Only three.js itself is fetched from the CDN.

`write_panel_png(..., overlays=...)` draws optional 2D overlays per panel in the same layout:
    overlays = {"source": Pattern, "solved": Pattern, "compiled": {panel: (N,2) polyline}}
(source / solved / compiled are the hooks for the solver and compiler stages, drawn dashed / solid / dotted).
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

THREE_URL = "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"
PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7", "#9c755f",
           "#bab0ac", "#2f6f9f", "#c3612a"]
SEAM_PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#ff7f0e"]


def _panel_layout(mesh, gap: float = 60.0) -> Dict[str, np.ndarray]:
    offs, x = {}, 0.0
    for k, name in enumerate(mesh.panel_names):
        P = mesh.rest_2d[mesh.vertex_panel == k]
        lo, hi = P.min(0), P.max(0)
        offs[name] = np.array([x - lo[0], -lo[1]])
        x += (hi[0] - lo[0]) + gap
    return offs


def _outline(panel_or_poly, tol=0.5):
    if isinstance(panel_or_poly, np.ndarray):
        return panel_or_poly
    return panel_or_poly.outline(tol)


def write_panel_png(mesh, pattern, path: Union[str, Path], sim=None, overlays: Optional[Dict[str, Any]] = None,
                    dpi: int = 110) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    offs = _panel_layout(mesh)
    W = sum(np.ptp(mesh.rest_2d[mesh.vertex_panel == k][:, 0]) + 60 for k in range(len(mesh.panel_names)))
    H = float(np.ptp(mesh.rest_2d[:, 1])) + 80
    fig, ax = plt.subplots(figsize=(min(18, max(6, W / 120)), min(10, max(4, H / 120))), dpi=dpi)
    for k, name in enumerate(mesh.panel_names):
        o = offs[name]
        F = mesh.panel_faces(name)
        P = mesh.rest_2d + o
        ax.triplot(P[:, 0], P[:, 1], F, color=PALETTE[k % len(PALETTE)], lw=0.3, alpha=0.6)
        poly = _outline(pattern.panels[name]) + o
        ax.fill(poly[:, 0], poly[:, 1], color=PALETTE[k % len(PALETTE)], alpha=0.12, lw=0)
        ax.plot(*np.vstack([poly, poly[:1]]).T, color=PALETTE[k % len(PALETTE)], lw=1.2)
        c = poly.mean(0)
        ax.text(c[0], c[1], name, ha="center", va="center", fontsize=8)
    styles = {"source": dict(ls="--", color="0.4", lw=1.0), "solved": dict(ls="-", color="#1f3a93", lw=1.0),
              "compiled": dict(ls=":", color="#c0392b", lw=1.0)}
    for key, ov in (overlays or {}).items():
        st = styles.get(key, dict(ls="-.", color="k", lw=0.8))
        for name in mesh.panel_names:
            if hasattr(ov, "panels"):
                if name not in ov.panels:
                    continue
                poly = _outline(ov.panels[name])
            elif isinstance(ov, dict) and name in ov:
                poly = np.asarray(ov[name], float)
            else:
                continue
            poly = poly + offs[name]
            ax.plot(*np.vstack([poly, poly[:1]]).T, **st, label=key if name == mesh.panel_names[0] else None)
    for k, (pairs, (a, b, flip)) in enumerate(zip(mesh.seam_pairs, mesh.stitch_refs)):
        col = SEAM_PALETTE[k % len(SEAM_PALETTE)]
        for side, ref in ((0, a), (1, b)):
            ids = pairs[:, side]
            P = mesh.rest_2d[ids] + offs[ref[0]]
            ax.plot(P[:, 0], P[:, 1], "o", ms=2.2, color=col)
            ax.plot(P[:1, 0], P[:1, 1], "s", ms=4.5, color=col)   # first correspondence marks orientation
            m = P[len(P) // 2]
            lab = f"s{k}"
            if sim is not None and k < len(sim.seam_alignment_mm):
                lab += f" ({sim.seam_alignment_mm[k]:.1f}mm)"
            ax.text(m[0], m[1], lab, fontsize=7, color=col)
    ax.set_aspect("equal")
    ax.axis("off")
    if overlays:
        ax.legend(loc="upper right", fontsize=7)
    ax.set_title(f"{pattern.name}: {mesh.n_vertices} vertices, {mesh.n_faces} triangles, "
                 f"min angle {mesh.quality.get('min_angle_deg', float('nan')):.1f} deg", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def viewer_payload(sim, pattern, mesh=None, body=None, max_frames: int = 30, include_body: bool = True,
                   body_max_faces: int = 60000) -> Dict[str, Any]:
    mesh = mesh or sim.mesh
    frames = list(range(len(sim.positions)))
    if len(frames) > max_frames:
        frames = sorted(set(np.linspace(0, len(frames) - 1, max_frames).round().astype(int).tolist()))
    pos = [np.round(np.asarray(sim.positions[i], float), 1).ravel().tolist() for i in frames]
    seams = []
    for k, (pairs, (a, b, flip)) in enumerate(zip(mesh.seam_pairs, mesh.stitch_refs)):
        seams.append({"id": k, "a": f"{a[0]}:{a[1]}", "b": f"{b[0]}:{b[1]}", "flip": bool(flip),
                      "pairs": pairs.astype(int).tolist(),
                      "alignment_mm": round(float(sim.seam_alignment_mm[k]), 3) if k < len(sim.seam_alignment_mm) else None,
                      "color": SEAM_PALETTE[k % len(SEAM_PALETTE)]})
    out = {"name": pattern.name, "frames": pos, "frame_ids": [int(sim.frames[i]) for i in frames],
           "faces": mesh.faces.astype(int).ravel().tolist(), "vertex_panel": mesh.vertex_panel.astype(int).tolist(),
           "panels": [{"name": n, "color": PALETTE[k % len(PALETTE)]} for k, n in enumerate(mesh.panel_names)],
           "seams": seams, "summary": sim.summary()}
    if include_body and body is not None:
        try:
            V, F = body.display_mesh()
            if len(F) > body_max_faces:
                F = F[np.linspace(0, len(F) - 1, body_max_faces).astype(int)]
            out["body"] = {"vertices": np.round(np.asarray(V, float), 1).ravel().tolist(),
                           "faces": np.asarray(F, int).ravel().tolist()}
        except Exception:  # noqa: BLE001 - body without display mesh
            pass
    return out


_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f6f5f2;--fg:#1d1d1f;--muted:#6b6b70;--panel:#ffffff;--line:#d9d7d2}
@media (prefers-color-scheme: dark){:root{--bg:#151517;--fg:#ececf0;--muted:#a0a0a8;--panel:#1f1f23;--line:#33333a}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif}
#wrap{display:flex;flex-wrap:wrap;min-height:100vh}
#view{flex:1 1 560px;min-height:70vh;position:relative}
#side{flex:0 1 340px;padding:16px;background:var(--panel);border-left:1px solid var(--line);overflow:auto;box-sizing:border-box}
h1{font-size:16px;margin:0 0 8px} h2{font-size:13px;margin:16px 0 6px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:middle}
table{border-collapse:collapse;width:100%;font-size:12px} td{padding:2px 4px;border-bottom:1px solid var(--line)}
img{max-width:100%;border:1px solid var(--line);border-radius:4px;background:#fff}
label{font-size:12px;color:var(--muted)} input[type=range]{width:100%}
#hint{position:absolute;left:12px;bottom:10px;font-size:12px;color:var(--muted)}
</style></head><body>
<div id="wrap"><div id="view"><div id="hint">drag: rotate · wheel: zoom · shift-drag: pan</div></div>
<div id="side"><h1>__TITLE__</h1><div id="sum"></div>
<label>frame <span id="fl"></span></label><input id="fr" type="range" min="0" max="0" value="0">
<label><input id="bodyon" type="checkbox" checked> body</label>
<label><input id="seamon" type="checkbox" checked> seams</label>
<h2>Panels</h2><div id="panels"></div><h2>Seams (mean alignment)</h2><table id="seams"></table>
<h2>2D panels</h2><img alt="2D panels with seam correspondences" src="data:image/png;base64,__PNG__">
</div></div>
<script id="data" type="application/json">__DATA__</script>
<script src="__THREE__"></script>
<script>
(function(){
const D=JSON.parse(document.getElementById('data').textContent);
const view=document.getElementById('view');
const S=D.summary; document.getElementById('sum').innerHTML=
 `backend ${S.backend} · ${S.runtime_s}s · static frame ${S.static_frame} / ${S.frames_simulated}<br>`+
 `seam alignment mean ${S.seam_alignment_mean_mm==null?'-':S.seam_alignment_mean_mm.toFixed(2)} mm · `+
 `body-inside vertices ${S.penetration.body_vertices_inside} · self-intersecting edges ${S.penetration.self_intersecting_edges}`;
document.getElementById('panels').innerHTML=D.panels.map(p=>`<div><span class="sw" style="background:${p.color}"></span>${p.name}</div>`).join('');
document.getElementById('seams').innerHTML=D.seams.map(s=>`<tr><td><span class="sw" style="background:${s.color}"></span>s${s.id}</td><td>${s.a} ↔ ${s.b}${s.flip?' (flip)':''}</td><td>${s.alignment_mm==null?'':s.alignment_mm.toFixed(2)+' mm'}</td></tr>`).join('');
if(typeof THREE==='undefined'){view.innerHTML+='<p style="padding:16px">three.js could not be loaded (offline?). Data is embedded in this file.</p>';return;}
const scene=new THREE.Scene(); const dark=matchMedia('(prefers-color-scheme: dark)').matches;
scene.background=new THREE.Color(dark?0x151517:0xf6f5f2);
const cam=new THREE.PerspectiveCamera(35,1,0.01,100); const ren=new THREE.WebGLRenderer({antialias:true});
ren.setPixelRatio(window.devicePixelRatio); view.appendChild(ren.domElement);
scene.add(new THREE.HemisphereLight(0xffffff,0x555555,0.9)); const dl=new THREE.DirectionalLight(0xffffff,0.6); dl.position.set(1,2,3); scene.add(dl);
const N=D.vertex_panel.length; const geo=new THREE.BufferGeometry();
const pos=new Float32Array(N*3); const col=new Float32Array(N*3);
for(let i=0;i<N;i++){const c=new THREE.Color(D.panels[D.vertex_panel[i]].color); col[3*i]=c.r;col[3*i+1]=c.g;col[3*i+2]=c.b;}
geo.setAttribute('position',new THREE.BufferAttribute(pos,3)); geo.setAttribute('color',new THREE.BufferAttribute(col,3));
geo.setIndex(D.faces);
const cloth=new THREE.Mesh(geo,new THREE.MeshPhongMaterial({vertexColors:true,side:THREE.DoubleSide,shininess:10}));
scene.add(cloth);
let body=null;
if(D.body){const bg=new THREE.BufferGeometry(); bg.setAttribute('position',new THREE.BufferAttribute(new Float32Array(D.body.vertices.map(v=>v/1000)),3)); bg.setIndex(D.body.faces); bg.computeVertexNormals();
 body=new THREE.Mesh(bg,new THREE.MeshPhongMaterial({color:0x9a9a9f,transparent:true,opacity:0.55})); scene.add(body);}
const seamGeo=new THREE.BufferGeometry(); let nseg=0; D.seams.forEach(s=>nseg+=s.pairs.length);
const sp=new Float32Array(nseg*6), sc=new Float32Array(nseg*6); let q=0;
D.seams.forEach(s=>{const c=new THREE.Color(s.color); s.pairs.forEach(()=>{for(let k=0;k<2;k++){sc[q*6+3*k]=c.r;sc[q*6+3*k+1]=c.g;sc[q*6+3*k+2]=c.b;} q++;});});
seamGeo.setAttribute('position',new THREE.BufferAttribute(sp,3)); seamGeo.setAttribute('color',new THREE.BufferAttribute(sc,3));
const seams=new THREE.LineSegments(seamGeo,new THREE.LineBasicMaterial({vertexColors:true})); scene.add(seams);
function setFrame(f){const P=D.frames[f]; for(let i=0;i<P.length;i++) pos[i]=P[i]/1000; geo.attributes.position.needsUpdate=true; geo.computeVertexNormals();
 let q=0; D.seams.forEach(s=>s.pairs.forEach(([a,b])=>{for(let k=0;k<3;k++){sp[q*6+k]=P[3*a+k]/1000; sp[q*6+3+k]=P[3*b+k]/1000;} q++;})); seamGeo.attributes.position.needsUpdate=true;
 document.getElementById('fl').textContent=D.frame_ids[f];}
const fr=document.getElementById('fr'); fr.max=D.frames.length-1; fr.value=D.frames.length-1; fr.oninput=()=>{setFrame(+fr.value);draw();};
document.getElementById('bodyon').onchange=e=>{if(body)body.visible=e.target.checked;draw();};
document.getElementById('seamon').onchange=e=>{seams.visible=e.target.checked;draw();};
setFrame(D.frames.length-1); geo.computeBoundingSphere();
const tgt=geo.boundingSphere.center.clone(); let rad=geo.boundingSphere.radius*3.2, th=0.3, ph=1.35;
function place(){cam.position.set(tgt.x+rad*Math.sin(ph)*Math.sin(th),tgt.y+rad*Math.cos(ph),tgt.z+rad*Math.sin(ph)*Math.cos(th)); cam.lookAt(tgt);}
function draw(){place(); ren.render(scene,cam);}
function resize(){const w=view.clientWidth,h=Math.max(view.clientHeight,400); ren.setSize(w,h); cam.aspect=w/h; cam.updateProjectionMatrix(); draw();}
let drag=null; ren.domElement.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,pan:e.shiftKey};});
addEventListener('pointerup',()=>drag=null);
addEventListener('pointermove',e=>{if(!drag)return; const dx=e.clientX-drag.x, dy=e.clientY-drag.y; drag.x=e.clientX; drag.y=e.clientY;
 if(drag.pan){const r=new THREE.Vector3().subVectors(cam.position,tgt).cross(cam.up).normalize(); tgt.addScaledVector(r,dx*rad*0.0015); tgt.y+=dy*rad*0.0015;}
 else{th-=dx*0.008; ph=Math.min(3.1,Math.max(0.05,ph-dy*0.008));} draw();});
ren.domElement.addEventListener('wheel',e=>{e.preventDefault(); rad*=Math.exp(e.deltaY*0.001); draw();},{passive:false});
addEventListener('resize',resize); resize();
})();
</script></body></html>
"""


def write_html_viewer(sim, pattern, path: Union[str, Path], mesh=None, body=None, overlays: Optional[Dict[str, Any]] = None,
                      png_path: Optional[Union[str, Path]] = None, max_frames: int = 30) -> Dict[str, str]:
    """D4: write `path` (HTML) and the 2D panel PNG (default `<path stem>.panels.png`). Returns both paths."""
    path = Path(path)
    mesh = mesh or sim.mesh
    if mesh is None:
        raise ValueError("SimResult carries no mesh; pass mesh=")
    png_path = Path(png_path) if png_path else path.with_name(path.stem + ".panels.png")
    write_panel_png(mesh, pattern, png_path, sim=sim, overlays=overlays)
    payload = viewer_payload(sim, pattern, mesh, body, max_frames=max_frames)
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    png64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    doc = (_HTML.replace("__TITLE__", html.escape(f"{pattern.name} drape")).replace("__THREE__", THREE_URL)
           .replace("__PNG__", png64).replace("__DATA__", data))
    path.write_text(doc, encoding="utf-8")
    return {"html": str(path), "png": str(png_path)}
