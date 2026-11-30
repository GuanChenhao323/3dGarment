"""Carry the first four differing rectangle edits next to a predicted gather into native assembly."""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import yaml
from assemble_routed_seam_memory import assemble, distances, read_surface
from compare_visible_repairs import pair
from native_routing_edits import apply_moves, test_receipt
from native_stitch_indices import load_indexed_native
from project_marked_rectangle import project_panels
from test_frozen_seam_memory import parsed, sha
from test_seams_after_coordinate_repair import assess, manifests
from sewable.gen.schema import text_to_pattern


def roster(root, out):
    ids, preds, paths = manifests(root, None, "broad")
    with paths[0].open() as clean, paths[1].open() as received:
        selected = []
        for i, (rid, pred) in enumerate(zip(ids, preds, strict=True), 1):
            cr, dr = json.loads(next(clean)), json.loads(next(received))
            if not rid == cr["id"] == dr["id"]:
                raise ValueError("Record mismatch")
            single, four = {}, {}
            _, t1 = assess(cr, dr, pred, collect=single)
            _, t4 = assess(cr, dr, pred, editor=project_panels, collect=four)
            different = {
                n
                for n, p in single["v2"].panels.items()
                if not np.allclose(
                    p.vertices, four["v2"].panels[n].vertices, atol=1e-8, rtol=0
                )
            }
            keys = {
                k
                for k, ops in parsed(pred).items()
                if len(ops) == 1
                and ops[0][0] == "gather"
                and any(n in different for n, _ in k)
            }
            if not keys:
                continue
            raw = text_to_pattern("{}", geometry_text=dr["geometry_text"])[0]
            arms = {
                "mid": single["stop"],
                "single": single["v2"],
                "four": four["v2"],
                "equal": four["equal"],
                "shape": four["shape"],
                "declared": four["declared"],
            }
            selected.append(
                (
                    i,
                    rid,
                    cr,
                    dr,
                    raw,
                    arms,
                    keys,
                    {"single": t1["v2"], "four": t4["v2"]},
                )
            )
            if len(selected) == 4:
                break
    if len(selected) != 4:
        raise ValueError("Insufficient eligible patterns")
    (out / "protocol.json").write_text(
        json.dumps(
            {
                "selection": "first differing edits incident to a predicted gather",
                "cases": [[r[0], r[1], sorted(r[6])] for r in selected],
                "pred_sha256": sha(root / "pert/raw.jsonl"),
                "source": sha(Path(__file__)),
            },
            indent=2,
        )
    )
    return selected


def garment(row, dataset, out):
    rank, rid, cr, dr, raw, arms, keys, trace = row
    batch, body, sid = rid.split(":")[0].split("__")
    folder = dataset / batch / body / sid
    source = folder / (sid + "_specification.json")
    original = json.loads(source.read_text())
    if original["properties"]["units_in_meter"] != 100:
        raise ValueError("Expected native centimetres")
    _, stitches = load_indexed_native(original)
    mapped = {i: pair(s.a, s.b) for i, s in stitches.items() if pair(s.a, s.b) in keys}
    if len(mapped) != len(keys):
        raise ValueError("Lost native stitch correspondence")
    receipt = test_receipt(original, cr, dr, replay_harvest=True, all_curves=True)
    cfg = folder.parent / ("dataset_properties_" + body + ".yaml")
    scale = yaml.safe_load(cfg.read_text())["sim"]["config"]["resolution_scale"]
    released = read_surface(folder / (sid + "_boxmesh.ply"), 10.0)
    target = assemble(source, scale)
    with tempfile.TemporaryDirectory(dir=out) as td:
        path = Path(td) / source.name
        results = {
            "native": distances(target, released, target[1], mapped),
            "repeat": distances(assemble(source, scale), released, target[1], mapped),
        }
        cache = {}
        for arm, spec in [
            ("raw", receipt),
            *((a, apply_moves(receipt, raw, cut)[0]) for a, cut in arms.items()),
        ]:
            path.write_text(json.dumps(spec))
            digest = sha(path)
            if digest not in cache:
                try:
                    mesh = assemble(path, scale)
                except Exception as exc:
                    cache[digest] = {
                        "failure": type(exc).__name__,
                        "message": str(exc),
                        "curves": {},
                    }
                else:
                    cache[digest] = distances(mesh, released, target[1], mapped)
            results[arm] = cache[digest]
    passed = [r for r in results.values() if "failure" not in r]
    common = set(mapped).intersection(*(r["curves"] for r in passed))
    (out / f"case_{rank}.json").write_text(
        json.dumps(
            {
                "original_sha": sha(source),
                "stitches": mapped,
                "second_stage": trace,
                "results": results,
            },
            indent=2,
        )
    )
    return [
        dict(
            position=rank,
            arm=a,
            flagged=len(mapped),
            matched=len(common) if "failure" not in r else 0,
            success=int("failure" not in r),
            failure=r.get("failure", ""),
            local_mm=np.mean([r["curves"][k] for k in common])
            if common and "failure" not in r
            else "",
            surface_mm=r.get("release_surface_mm", ""),
        )
        for a, r in results.items()
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "data", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    selected = roster(a.root, a.out)
    rows = []
    for case in selected:
        rows.extend(garment(case, a.data, a.out))
    with (a.out / "aggregate.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
