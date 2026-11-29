"""Compare fixed endpoint candidates against the independent drapes shipped with the designs."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from scipy.spatial import cKDTree
from score_cap_local_surfaces import case_geometry
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from test_visible_cap_scan import decision, distances
from transfer_sleeve_witnesses import cap_edges


def trial(a, gid, view):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    spec, params, released = [folder / (sid + suffix) for suffix in
                              ("_specification.json", "_design_params.yaml", "_sim.ply")]
    meshes, _, sites, _, _ = case_geometry(a, gid, view)
    meshes["release"] = read_surface(released, 10)
    choices = {}
    for key in ("release", "plain0", "plain1", "gather0", "gather1"):
        seed = int.from_bytes(hashlib.sha256((gid + "/" + key).encode()).digest()[:4], "big")
        obs = sample_points(meshes[key], 2000, seed)
        for j in range(2):
            arms = ["repair" + str(j), "keep" + str(j)]
            diff = distances(obs, meshes[arms[0]]) - distances(obs, meshes[arms[1]])
            near = cKDTree(np.vstack([sites[k] for k in arms])).query(obs)[0] <= 50
            choices[f"{key}/{j}"] = {"global": float(diff.mean()),
                                     "local": float(diff[near].mean()) if near.any() else None,
                                     "local_points": int(near.sum())}
    design = yaml.safe_load(params.read_text())["design"]
    factor = design["sleeve"]["connect_ruffle"]["v"]
    left = design["left"] if design["left"]["enable_asym"]["v"] else design
    factors = {"right": factor, "left": left["sleeve"]["connect_ruffle"]["v"]}
    labels = {side: decision(abs(r - 1) - abs(r - 1.2)) for side, r in factors.items()}
    label = labels["left"] if labels["left"] == labels["right"] else None
    cut = load_garmentcode(read(spec))
    flat = canonical(cut, False)
    cap_ratios = {}
    for (side, half), (s, t) in cap_edges(flat).items():
        r = cut.edge(s).length() / cut.edge(t).length()
        cap_ratios[side + "/" + half] = r
        if decision(abs(r - 1) - abs(r - 1.2)) != labels[side]:
            label = None
    redraft = load_garmentcode(native_spec(gid, folder, factor)) if factors["left"] == factor else None
    if redraft is None or set(cut.panels) != set(redraft.panels) or any(
        len(p.edges) != len(redraft.panels[n].edges) for n, p in cut.panels.items()
    ):
        delta = None
    else:
        delta = float(np.linalg.norm(samples(cut) - samples(redraft), axis=1).max())
    return {"id": gid, "inputs": [digest(x) for x in (spec, params, released)],
            "factors": factors, "cap_ratios": cap_ratios, "label": label, "max_redraft_delta_mm": delta,
            "same_flat_redraft": flat == canonical(redraft, False) if redraft is not None else None, "scores": choices}


def run(a):
    views = read(a.images / "summary.json")
    ids = read(a.references / "registration.json")["cases"]
    if set(views) != set(ids):
        raise ValueError("Different registered roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {
        "source": digest(Path(__file__)), "roster": digest(a.references / "registration.json"),
        "images": digest(a.images / "summary.json"), "candidates": digest(a.candidates / "summary.json"),
        "test": "released garment surface without labels; fixed 1 and 1.2 candidates, 2000 points, 50 mm",
        "controls": "same frozen candidate simulations compared with two plain and two gathered native target runs",
    })
    totals = {m: {"release_correct": 0, "release_complete": 0, "plain_complete": 0,
                  "gather_complete": 0, "release_and_plain_complete": 0} for m in ("local", "global")}
    labels = []
    for gid in ids:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, trial(a, gid, views[gid]))
        r = read(f)
        if r["id"] != gid:
            raise ValueError("Different saved observation")
        labels.append(r["label"])
        for method, s in totals.items():
            pred = {k: decision(v[method]) for k, v in r["scores"].items()}
            release = [r["label"] is not None and y == r["label"] for k, y in pred.items() if k.startswith("release")]
            plain = all(y == 0 for k, y in pred.items() if k.startswith("plain"))
            s["release_correct"] += sum(release)
            s["release_complete"] += all(release)
            s["plain_complete"] += plain
            s["gather_complete"] += all(y == 1 for k, y in pred.items() if k.startswith("gather"))
            s["release_and_plain_complete"] += all(release) and plain
    record_json(a.out / "summary.json", {"designs": len(ids), "release_labels": labels, "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "images", "references", "candidates", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    a.infer_joins = True
    run(a)
