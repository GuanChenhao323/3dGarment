"""Cross a natural mild gather and plain sleeve photograph with each received paper at frozen v2 inference."""

import argparse
import csv
import json
import os
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
import yaml
from adaptive_sleeve_handoff import arcs, width
from archived_sleeve_ratio import bounds
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from edit_saved_sleeve_request import repair
from grade_frozen_sleeve_profiles import decode, predictor
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from PIL import Image
from prepare_recovered_drapes import record_json
from score_cap_local_luminance import calibrated_scene
from semantic_sleeve_edit import emphasize
from test_selective_sleeve_edit import score_cut
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def named(root, label):
    (p,) = list((root / label).glob("*_specification.json"))
    return p


def photo(a, protocol, h, scene, renderer, material, background):
    import pyrender

    label = protocol["aliases"][f"old_{h}_as_plain"]
    paper = named(a.drape, label)
    source = named(a.drape, h + "_source")
    if (
        paper.read_bytes() != source.read_bytes()
        or digest(paper) != protocol["inputs"][label]
    ):
        raise ValueError("Simulated source is not the registered intact paper")
    root = paper.parent / "0"
    q = read(root / "drape.json")
    stamp = read(root / "registered.json")
    mesh = Path(q["final_mesh"])
    if not (
        mesh.resolve().is_relative_to(root.resolve())
        and q["static"]
        and not q["body_collisions"]
        and not q["self_collisions"]
        and digest(mesh) == stamp["mesh"]
    ):
        raise ValueError("Intended source lacks a settled contact-free first drape")
    v, f = read_surface(mesh, 10)
    node = scene.add(
        pyrender.Mesh.from_trimesh(
            trimesh.Trimesh(vertices=v / 1000, faces=f, process=False),
            material=material,
        )
    )
    try:
        rgb, depth = renderer.render(scene)
    finally:
        scene.remove_node(node)
    visible = (depth > 0) & ((background == 0) | (depth < background - 1e-5))
    if not visible.any():
        raise ValueError("No visible garment")
    return np.where(depth[:, :, None] > 0, rgb, np.uint8(255)), visible, stamp["mesh"]


def prepare(a):
    import pyrender
    from OpenGL import GL

    p = read(a.drape / "protocol.json")
    clean = read(a.baseline)
    if (
        p["rank"] != 1
        or p["selective_from"] is None
        or digest(a.body) != p["body"]
        or digest(a.config) != p["config"]
    ):
        raise ValueError(
            "Expected the registered natural-source drapes, camera configuration and body"
        )
    if digest(Path(clean["records"])) != clean["records_sha256"]:
        raise ValueError("Frozen prompt source changed")
    with Path(clean["records"]).open() as f:
        template = json.loads(next(f))
    if (
        template["task"] != "geo2con"
        or template["compact_mirror"]
        or template["target_format"] != "constraints"
    ):
        raise ValueError("Expected default frozen prompt")
    a.out.mkdir(parents=True, exist_ok=True)
    scene, _, _ = calibrated_scene(a.body, a.config, 0)
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    w, h = yaml.safe_load(a.config.read_text())["render"]["config"]["resolution"]
    renderer = pyrender.OffscreenRenderer(w, h)
    try:
        backend = GL.glGetString(GL.GL_RENDERER).decode()
        if not any(x in backend.lower() for x in ("llvmpipe", "softpipe")):
            raise ValueError("Expected the registered software renderer")
        _, background = renderer.render(scene)
        cloth = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(0.72, 0.72, 0.72, 1),
            metallicFactor=0,
            roughnessFactor=0.9,
            doubleSided=True,
        )
        data = [
            photo(a, p, h, scene, renderer, cloth, background)
            for h in ("plain", "gather")
        ]
    finally:
        renderer.delete()
    queries = []
    cases = {}
    photos = {}
    for j, (pixels, mask, mesh_hash) in enumerate(data):
        path = a.out / f"front_{j:02}.png"
        img = Image.fromarray(pixels)
        if path.exists():
            with Image.open(path) as prior:
                if not np.array_equal(np.asarray(prior), pixels):
                    raise ValueError("Rendered source changed")
        else:
            img.save(path)
        photos[str(j)] = {"sha": digest(path), "mesh": mesh_hash, "visible": int(mask.sum())}
    for i, view in enumerate(("plain", "gather")):
        pattern = load_garmentcode(read(named(a.drape, view + "_source")))
        geom = geometry_text(pattern, stitch_lengths=True, include_placement=True)
        obj = json.loads(geom)
        roles = cap_edges(obj)
        lengths = oriented_lengths(obj)
        halves = {}
        for half in ("f", "b"):
            s, t = roles["right", half]
            halves[half] = {"sleeve": s, "torso": t, "torso_mm": lengths[s, t][1]}
        for j, hist in enumerate(("plain", "gather")):
            row = deepcopy(template)
            key = f"case_{2 * i + j:02}"
            path = a.out / f"front_{j:02}.png"
            msg = row["messages"][1]["content"]
            old = row["geometry_text"]
            if msg[1]["text"].count(old) != 1:
                raise ValueError("Invalid prompt")
            msg[1]["text"] = msg[1]["text"].replace(old, geom)
            msg[0]["image"] = str(path)
            row["messages"][2]["content"][0]["text"] = '{"constraints":[]}'
            row.update(
                id=key,
                garment_id=key,
                design_id=key,
                body_id=key,
                meta={},
                geometry_text=geom,
                images=[str(path)],
            )
            queries.append(row)
            cases[key] = {"roles": halves, "receipt": view, "history": hist}
    output = a.out / "queries.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in queries)
    if output.exists() and output.read_text() != payload:
        raise ValueError("Queries changed")
    if not output.exists():
        output.write_text(payload)
    pixels = np.any(data[0][0] != data[1][0], axis=-1)
    record_json(
        a.out / "protocol.json",
        {
            "n": len(cases),
            "cases": cases,
            "source": digest(a.drape / "protocol.json"),
            "frozen": clean["records_sha256"],
            "records": digest(output),
            "script": digest(Path(__file__)),
            "photos": photos,
            "changed_pixels": int(pixels.sum()),
            "mask_disagreement": int((data[0][1] ^ data[1][1]).sum()),
            "total_pixels": int(pixels.size),
            "backend": backend,
        },
    )


def grade(a):
    p = read(a.out / "protocol.json")
    if (
        digest(a.out / "queries.jsonl") != p["records"]
        or digest(a.drape / "protocol.json") != p["source"]
    ):
        raise ValueError("Frozen inputs changed")
    a.prefix_batches = None
    pred = predictor(a, p)
    rows = []
    for key, record in p["cases"].items():
        view, h = record["receipt"], record["history"]
        inc = named(a.drape, view + "_source")
        pattern = load_garmentcode(read(inc))
        actual = load_garmentcode(read(named(a.drape, h + "_source")))
        target = load_garmentcode(read(named(a.drape, h + "_target")))
        roles = record["roles"]
        names, interval = decode(
            pred[key], roles, [roles[k]["torso_mm"] for k in ("f", "b")], 1.2
        )
        flag = None
        if interval is not None and names == ["seam_equal"] * 2:
            flag = False
        if interval is not None and names == ["gather"] * 2:
            flag = True
        out = {
            "id": key,
            "receipt": view,
            "history": h,
            "front_op": names[0],
            "back_op": names[1],
            "q_min": interval[0] if interval else None,
            "q_max": interval[1] if interval else None,
            "selected": None if flag is None else int(flag),
            "correct": int(flag is not None and flag == (h == "gather")),
            "message": None,
            "repair": 0,
            "edit": 0,
            "kept": 0,
        }
        if flag is not None:
            bits = width(arcs(pattern))
            cells = bounds(bits, reserve_plain=True)
            code = (
                max(1, min(2**bits - 1, bisect_right(cells, sum(interval) / 2) - 1))
                if flag
                else 0
            )
            msg = format(code, f"0{bits}b")
            with TemporaryDirectory(dir=a.out) as work:
                cut = Path(work) / "cut.json"
                result = Path(work) / "edit.json"
                repair(inc, msg, a.arm_mm, cut, consistent=False)
                emphasize(cut, a.arm_mm, result, flag)
                out.update(
                    message=msg,
                    repair=score_cut(cut, actual, False)[0],
                    edit=score_cut(result, target, False)[0],
                    kept=int(inc.read_bytes() == cut.read_bytes()),
                )
        rows.append(out)
    with (a.out / "scores.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "grade"))
    for k in ("drape", "baseline", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--body", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--arm-mm", type=float)
    a = ap.parse_args()
    if a.stage == "prepare":
        prepare(a)
    else:
        grade(a)
