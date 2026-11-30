"""Run the same Diana sleeve/ring meshes in Blender's independent cloth solver."""

import argparse
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def worker(cache,root,names,seeds,fine,flat_start):
    import bpy

    assert bpy.app.version[:2]==(4,5)
    for seed,name in product(seeds,names):
        dst=root/f"{name}-{seed}.npz"
        if dst.exists():
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with np.load(cache/f"{name}.npz") as data:
            rest,init,faces,pairs,pins=[data[k] for k in ["rest","initial","faces","pairs","pins"]]
            shape=data["grid"]
        rng=np.random.default_rng(seed)
        moved=init+rng.normal(0,1.,init.shape)
        moved[pins]=init[pins]
        if flat_start:
            # All wrists start at the same height. A seeded rigid yaw preserves every rest length.
            yaw=np.deg2rad(rng.uniform(-1,1))
            moved=np.column_stack([rest[:,0]*np.cos(yaw),-rest[:,1]-500,rest[:,0]*np.sin(yaw)])
        scene=bpy.context.scene
        scene.gravity=(0,-9.81,0)
        scene.render.fps=60
        scene.frame_end=360
        mesh=bpy.data.meshes.new("Sleeve")
        mesh.from_pydata((moved/1000).tolist(),pairs.tolist(),faces.tolist())
        mesh.update()
        obj=bpy.data.objects.new("Sleeve",mesh)
        scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active=obj
        obj.select_set(True)
        obj.shape_key_add(name="Initial position")
        if flat_start:
            guide=obj.shape_key_add(name="Mount native notches")
            for idx in pins:
                guide.data[int(idx)].co=init[idx]/1000
            for frame,value in [(1,0.),(41,1.)]:
                guide.value=value
                guide.keyframe_insert(data_path="value",frame=frame)
        else:
            flat=obj.shape_key_add(name="Native flat pattern")
            flat.data.foreach_set("co",(np.column_stack([rest,np.zeros(len(rest))])/1000).astype("f").ravel())
            flat.value=0
        group=obj.vertex_groups.new(name="Armhole")
        group.add(pins.tolist(),1.0,"REPLACE")
        cloth=obj.modifiers.new("Cloth","CLOTH")
        preset=next(f for p in bpy.utils.preset_paths("cloth") for f in Path(p).glob("*.py")
                    if f.stem.lower()=="cotton")
        with bpy.context.temp_override(cloth=cloth):
            exec(compile(preset.read_bytes(),str(preset),"exec"),{"bpy":bpy})
        if not flat_start:
            cloth.settings.rest_shape_key=flat
        cloth.settings.vertex_group_mass=group.name
        cloth.settings.use_sewing_springs=True
        cloth.settings.sewing_force_max=5
        cloth.collision_settings.use_self_collision=True
        cloth.collision_settings.self_distance_min=0.0015
        cloth.point_cache.frame_end=scene.frame_end
        prev=moved; quiet=0
        for frame in range(1,scene.frame_end+1):
            scene.frame_set(frame)
            evaluated=obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
            xyz=np.empty(3*len(rest),dtype="f")
            evaluated.vertices.foreach_get("co",xyz)
            xyz=xyz.reshape(-1,3)*1000
            if not np.isfinite(xyz).all():
                raise ValueError("non-finite cloth simulation")
            frac=float((np.linalg.norm(xyz-prev,axis=1)>0.3).mean())
            quiet=quiet+1 if frame>=60 and frac<0.015 else 0
            prev=xyz
            if quiet>=12:
                break
        gap=float(np.linalg.norm(xyz[pairs[:,0]]-xyz[pairs[:,1]],axis=1).max())
        pin=float(np.linalg.norm(xyz[pins]-init[pins],axis=1).max())
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f,xyz=xyz.reshape(*shape,3),fine=fine,backend="blender",
                                frames=frame,settled=quiet>=12,gap=gap,pin=pin)
        dst.with_suffix(".partial").replace(dst)
        print(name,seed,frame,quiet>=12,gap,pin,flush=True)


def main():
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from drape_diana_fixture import make_mesh,score

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("blender",type=Path)
    p.add_argument("input",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fine",type=int,choices=[1,2],default=1)
    p.add_argument("--smoke",action="store_true")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--common-placement",action="store_true")
    mode.add_argument("--flat-start",action="store_true")
    a=p.parse_args()
    designs=json.loads(a.input.read_text())["designs"]
    names=list(designs) if not a.smoke else ["source","targetA"]
    seeds=[101,211,307] if not a.smoke else [101]
    a.out.mkdir(parents=True,exist_ok=True)
    # Bind stored realizations to all geometric and solver inputs before reusing them.
    from hashlib import sha256
    protocol={"input":sha256(a.input.read_bytes()).hexdigest(),"fine":a.fine,"common_placement":a.common_placement,
              "flat_start":a.flat_start,
              "script":sha256(Path(__file__).read_bytes()).hexdigest(),
              "blender":subprocess.check_output([str(a.blender),"--version"],text=True).splitlines()[0]}
    meta=a.out/"protocol.json"
    if meta.exists() and json.loads(meta.read_text())!=protocol:
        raise ValueError("Existing output uses a different Blender fixture protocol")
    meta.write_text(json.dumps(protocol))
    with tempfile.TemporaryDirectory() as tmp:
        placement=make_mesh(designs["source"],a.fine)[0].x if a.common_placement else None
        for n in names:
            m,ids=make_mesh(designs[n],a.fine,placement)
            np.savez(Path(tmp)/f"{n}.npz",rest=m.rest_2d,initial=m.x,faces=m.faces,
                     pairs=m.seam_pairs[0],pins=ids[0],grid=ids.shape)
        subprocess.run([str(a.blender),"-b","-t","2","--python-exit-code","1","--python",str(Path(__file__).resolve()),
                        "--",tmp,str(a.out.resolve()),",".join(names),",".join(map(str,seeds)),str(a.fine),
                        str(int(a.flat_start))],check=True)
    if not a.smoke:
        (a.out/"scores.json").write_text(json.dumps(score(a.out,seeds),indent=2))
    if a.common_placement:
        with np.load(a.out/"source-101.npz") as s,np.load(a.out/"targetA-101.npz") as t:
            if np.array_equal(s["xyz"],t["xyz"]):
                raise RuntimeError("Matched-placement rest-shape sensitivity check failed")


if __name__=="__main__":
    if "--" in sys.argv:
        cache,root,names,seeds,fine,flat=sys.argv[sys.argv.index("--")+1:]
        worker(Path(cache),Path(root),names.split(","),list(map(int,seeds.split(","))),int(fine),bool(int(flat)))
    else:
        main()
