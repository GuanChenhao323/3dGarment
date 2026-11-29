"""Recover introduced sleeve damage while retaining the released garment's original fullness."""

import argparse
import hashlib
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored, select_span_candidate
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import decode, read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from project_cap_neighbors import project_neighbors
from repair_cap_placement_pairs import shrink_cap
from run_paired_drape import compute
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites, changed_stitches
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from test_visible_cap_scan import decision, distances
from transfer_sleeve_witnesses import cap_edges


def actions(cut, caps, arm):
    lengths = {s: cut.edge(s).length() / 1.2 for s, _ in caps}
    repaired = select_span_candidate(cut, caps, [
        anchored(cut, caps, True, True, span=v, target_lengths=lengths, deadband_mm=0)
        for v in ((arm, True, True), (None, False), None)
    ])
    return {"keep": cut, "reduce": project_neighbors(cut, repaired, caps)}


def prepare(a, gid):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    spec = folder / (sid + "_specification.json")
    bp = folder / (sid + "_body_measurements.yaml")
    design = folder / (sid + "_design_params.yaml")
    source = read(spec)
    arm = 10 * yaml.safe_load(bp.read_text())["body"]["arm_length"]
    native = load_garmentcode(source)
    clean, _ = decode(native)
    caps = list(cap_edges(canonical(native)).values())
    if len(caps) != 4:
        raise ValueError("Expected four sleeve interfaces")
    expanded = {s: 1.2 * clean.edge(s).length() for s, _ in caps}
    corrupt = shrink_cap(clean, caps, target_lengths=expanded, deadband_mm=0)
    ref = samples(clean)
    cap_set = {frozenset(pair) for pair in caps}
    guards = [(s.a, s.b) for s in clean.stitches if frozenset((s.a, s.b)) not in cap_set and
              abs(clean.edge(s.a).length() - clean.edge(s.b).length()) <= 3]
    info = {"source": digest(spec), "body": digest(bp), "design": digest(design), "conditions": {}}
    for condition, observed in (("clean", clean), ("damaged", corrupt)):
        choices = actions(observed, caps, arm)
        measures = {}
        for action, q in choices.items():
            root = a.out / sid / condition / action
            root.mkdir(parents=True, exist_ok=True)
            dest = root / spec.name
            record_json(dest, native_edges(source, q)[0])
            error = max(abs(q.edge(s).length() - clean.edge(s).length()) for s, _ in caps)
            loss = sum(abs(q.edge(s).length() - q.edge(t).length()) > 3 for s, t in guards)
            stationary = np.linalg.norm(samples(observed) - ref, axis=1) <= 1e-6
            move = np.linalg.norm(samples(q) - samples(observed), axis=1)
            bad = int(np.sum(move[stationary] > 1))
            measures[action] = {
                "spec": digest(dest), "cap_error_mm": float(error), "other_equal_seams_lost": loss,
                "stationary_samples_moved": bad, "cad": bool(error <= 3 and loss == 0 and bad == 0),
                "outline_mean_mm": float(np.linalg.norm(samples(q) - ref, axis=1).mean()),
                "equal_residual_mm": float(np.mean([abs(q.edge(s).length() - q.edge(t).length()) for s, t in caps])),
            }
        info["conditions"][condition] = measures
    design_cfg = yaml.safe_load(design.read_text())["design"]
    left = design_cfg["left"] if design_cfg["left"]["enable_asym"]["v"] else design_cfg
    info["declared"] = [d["sleeve"]["connect_ruffle"]["v"] for d in (left, design_cfg)]
    info["native_ratios"] = [float(native.edge(s).length() / native.edge(t).length()) for s, t in caps]
    return info


def trial(a, gid, info):
    sid = gid.split("__")[-1]
    published = a.dataset.joinpath(*gid.split("__"), sid + "_sim.ply")
    seed = int.from_bytes(hashlib.sha256((gid + "/release").encode()).digest()[:4], "big")
    obs = sample_points(read_surface(published, 10), 2000, seed)
    condition_rows = {}
    for condition, measures in info["conditions"].items():
        base = a.out / sid / condition
        specs = {key: base / key / (sid + "_specification.json") for key in measures}
        joins = changed_stitches(specs["keep"], specs["reduce"])
        quality, scores = {}, {}
        for i in range(2):
            ds, sites = {}, []
            for key, spec in specs.items():
                sim_root = getattr(a, "simulations", None)
                dest = (sim_root / sid / condition / key if sim_root else spec.parent) / str(i)
                f = dest / "result.json"
                proto = {"id": gid, "condition": condition, "action": key, "repeat": i,
                         "spec": digest(spec), "config": digest(a.config)}
                if proto["spec"] != measures[key]["spec"]:
                    raise ValueError("Different registered action")
                if not f.exists():
                    record_json(f, {"protocol": proto, **compute(spec, published, dest, a)})
                rec = read(f)
                if rec["protocol"] != proto:
                    raise ValueError("Different drape realization")
                tag = key + str(i)
                if rec.get("failure"):
                    quality[tag] = {"failure": rec["failure"]}
                    continue
                d = rec["drape"]
                mesh = Path(d["final_mesh"])
                quality[tag] = {k: d[k] for k in ("static", "self_collisions", "body_collisions")}
                ds[key] = distances(obs, read_surface(mesh, 10))
                if joins:
                    sites.append(cap_sites(mesh, sid, spec, joins)[0])
            if len(ds) == 2:
                delta = ds["reduce"] - ds["keep"]
                mask = cKDTree(np.vstack(sites)).query(obs)[0] <= 50 if sites else np.zeros(len(obs), bool)
                scores[str(i)] = {"global": float(delta.mean()), "local": float(delta[mask].mean()) if mask.any() else None,
                                  "local_points": int(mask.sum())}
        condition_rows[condition] = {"scores": scores, "quality": quality, "joins": sorted(joins)}
    methods = {}
    for method in ("local", "global", "nearest_equal", "always_keep", "always_reduce", "supplied"):
        decisions, correct, cad = {}, [], []
        for condition, i in product(("clean", "damaged"), range(2)):
            choices = info["conditions"][condition]
            if method in ("local", "global"):
                margin = condition_rows[condition]["scores"].get(str(i), {}).get(method)
                keep = decision(margin)
            elif method == "nearest_equal":
                keep = decision(choices["reduce"]["equal_residual_mm"] - choices["keep"]["equal_residual_mm"])
            else:
                keep = int(method == "always_keep" or (method == "supplied" and condition == "clean"))
            key = None if keep is None else ("keep" if keep else "reduce")
            decisions[condition + str(i)] = key
            correct.append(key == ("keep" if condition == "clean" else "reduce"))
            cad.append(key is not None and choices[key]["cad"])
        methods[method] = {"decisions": decisions, "correct": sum(correct), "complete_intent": all(correct), "joint_cad": all(cad)}
    return {"id": gid, "released_surface": digest(published), "conditions": condition_rows, "methods": methods}


def run(a):
    ids = sorted(read(a.registration)["cases"], key=lambda g: hashlib.sha256(g.encode()).digest())[:4]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "roster": digest(a.registration),
                "ids": ids, "config": digest(a.config), "texture": digest(a.texture),
                "damage": "multiply native cap lengths by 1.20 about each chord midpoint",
                "repair": "divide observed cap length by 1.20 with chained attachment-aware anchoring",
                "observation": "same independent released target surface for clean and damaged cuts"})
    for gid in ids:
        sid = gid.split("__")[-1]
        info = prepare(a, gid)
        record_json(a.out / (sid + "_cuts.json"), info)
    if a.prepare_only:
        return
    totals = {}
    for gid in ids[:a.limit]:
        sid = gid.split("__")[-1]
        f = a.out / (sid + ".json")
        if not f.exists():
            record_json(f, trial(a, gid, read(a.out / (sid + "_cuts.json"))))
        saved = read(f)
        if saved["id"] != gid:
            raise ValueError("Different saved donor")
        for k, v in saved["methods"].items():
            t = totals.setdefault(k, {"correct": 0, "complete_intent": 0, "joint_cad": 0})
            for m in t:
                t[m] += v[m]
    if a.limit is None or a.limit >= len(ids):
        record_json(a.out / "summary.json", {"designs": len(ids), "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "registration", "config", "texture", "system-dir", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.idle_card = True
    run(a)
