"""Locate length changes along registered sleeve seams, in their native material order."""

import argparse
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_routed_seam_memory import BoxMesh
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from score_released_routed_seams import release_curves
from test_draped_underarm_tape import locate, outer_key, underarm_key
from trace_draped_seams import labeled_curves


def lengths(x):
    return np.linalg.norm(np.diff(x, axis=0), axis=1)


def measure(a, rank, gid, expected, tmp, hashes):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    src = folder / (sid + "_specification.json")
    if digest(src) != hashes["spec_hash"]:
        raise ValueError("Changed released cut")
    cut = read(src)
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    receipt = native_spec(gid, folder, 1.2)
    lower = underarm_key(receipt, arm)
    rows = {}
    for name, role in (("underarm", lower), ("outer", outer_key(receipt, lower))):
        rows[name] = (locate(cut, role), role)
    dest = tmp / src.name
    shutil.copyfile(src, dest)
    props = yaml.safe_load(
        (folder.parent / "dataset_properties_default_body.yaml").read_text()
    )
    mesh = BoxMesh(str(dest), props["sim"]["config"]["resolution_scale"])
    mesh.load()
    labels = [
        ",".join(s) if isinstance(s, list) else s for s in mesh.stitch_segmentation
    ]
    ordered = labeled_curves(
        np.arange(len(mesh.vertices)), np.array(mesh.faces), None, labels
    )
    for name, (idx, (panel_name, edge_id)) in rows.items():
        panel = mesh.panels[panel_name]
        local = panel.edges[edge_id].vertex_range
        ids = [mesh.verts_loc_glob[panel_name, i] for i in local]
        if len(set(ids)) != len(ids) or len(ids) < 4:
            raise ValueError("Ambiguous ordered material edge")
        planar = np.asarray(panel.panel_vertices)[local] * 10
        rest = np.asarray(mesh.vertices)[ids] * 10
        legacy = ordered[idx]
        old_rest = np.asarray(mesh.vertices)[legacy] * 10
        mapped, missing = release_curves(
            folder, sid, {"panel": rest, "label": old_rest}
        )
        if missing:
            raise ValueError(
                f"Material registration failed on {rank}/{name}: {missing}"
            )
        flat, box, final = map(lengths, (planar, rest, mapped["panel"]))
        ref = expected[name]
        if (
            max(
                abs(lengths(old_rest).sum() - float(ref["rest_mm"])),
                abs(lengths(mapped["label"]).sum() - float(ref["draped_mm"])),
            )
            > 0.002
        ):
            raise ValueError(f"Previous labelled path failed replay at {rank}/{name}")
        for part, which in (("ends", [0, -1]), ("interior", slice(1, -1))):
            vertices = [0, -1] if part == "ends" else range(1, len(ids) - 1)
            yield {
                "rank": rank,
                "seam": name,
                "part": part,
                "segments": len(flat[which]),
                "panel_knots_absent_from_label": len(set(ids) - set(legacy)),
                "label_knots_outside_panel_edge": len(set(legacy) - set(ids)),
                "tip_knots_absent_from_label": len({ids[0], ids[-1]} - set(legacy)),
                "flat_mm": flat[which].sum(),
                "box_mm": box[which].sum(),
                "draped_mm": final[which].sum(),
                "absolute_box_minus_flat_mm": abs(box[which] - flat[which]).sum(),
                "absolute_drape_minus_flat_mm": abs(final[which] - flat[which]).sum(),
                "largest_box_minus_flat_mm": (box[which] - flat[which]).max(),
                "max_panels_at_knot": max(
                    len({p for p, _ in mesh.verts_glob_loc[ids[i]]}) for i in vertices
                ),
                "sampled_minus_analytic_flat_mm": flat.sum()
                - float(ref["archived_flat_mm"]),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset", "budget", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    reg = read(a.registry)
    with a.budget.open() as f:
        sources = [r for r in csv.DictReader(f) if r["method"] == "transferred"]
    rows = []
    for rank in sorted({int(r["rank"]) for r in sources}):
        gid = reg["cases"][rank - 1]
        expected = {r["seam"]: r for r in sources if int(r["rank"]) == rank}
        with TemporaryDirectory(dir=a.out.parent) as temp:
            rows.extend(measure(a, rank, gid, expected, Path(temp), reg["native"][gid]))
    if len(rows) != 28:
        raise ValueError("Incomplete seven-design trace")
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
