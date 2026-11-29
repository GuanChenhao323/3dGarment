"""Choose bending stiffness outside the edited sleeve and score the action on the sleeve."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from diagnose_native_gather_drape import solve
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites, changed_stitches
from test_visible_cap_scan import distances


def configurations(a):
    cfg = yaml.safe_load(a.config.read_text())
    if cfg["sim"]["config"]["material"]["garment_edge_ke"] != 1:
        raise ValueError("Unexpected nominal stiffness")
    paths = {1: a.config}
    for bend in (100, 500):
        cfg["sim"]["config"]["material"]["garment_edge_ke"] = bend
        path = a.out / f"bend_{bend}.yaml"
        if not path.exists():
            with path.open("x") as f:
                yaml.safe_dump(cfg, f)
        if yaml.safe_load(path.read_text()) != cfg:
            raise ValueError("Different simulation settings")
        paths[bend] = path
    return paths


def geometry(a, gid, spec, released, repeat, bend, config, pilot, material):
    sid = gid.split("__")[-1]
    action, condition = spec.parent.name, spec.parent.parent.name
    if bend == 1:
        rec = read(spec.parent / str(repeat) / "result.json")
    elif bend == material["bend"]:
        parent = (a.diagnosis / "matched" if pilot else
                  a.confirmation / "matched" / "simulations" / sid)
        rec = read(parent / condition / action / str(repeat) / "result.json")
        config = Path(material["path"])
    else:
        parent = a.out / "simulations" / sid / str(bend) / condition / action
        rec = solve(a, gid, "extra", config, spec, released, parent, repeat, digest(spec))
    p = rec["protocol"]
    if (p["id"], p["spec"], p["config"], p["repeat"]) != (gid, digest(spec), digest(config), repeat):
        raise ValueError("Different simulation or cut")
    return None if rec.get("failure") else Path(rec["drape"]["final_mesh"])


def margins_from_costs(near_cost, far_cost):
    bends = sorted(near_cost)
    best = min(bends, key=far_cost.get)
    margins = {f"{b:g}": near_cost[b][1] - near_cost[b][0] for b in bends}
    margins.update(remote=margins[f"{best:g}"], uniform=float(np.mean(list(margins.values()))),
                   profiled=min(v[1] for v in near_cost.values()) - min(v[0] for v in near_cost.values()))
    return best, margins


def contrast(points, paths, specs, sid, joins):
    field, sites = {}, []
    for (bend, action), path in paths.items():
        if path is None:
            return {"missing": True}
        field[bend, action] = distances(points, read_surface(path, 10))
        sites.append(cap_sites(path, sid, specs[action], joins)[0])
    radius = cKDTree(np.vstack(sites)).query(points)[0]
    near, far = radius <= 50, radius > 100
    if not near.any() or not far.any():
        return {"missing": True}
    bends = sorted({b for b, _ in field})
    near_cost = {b: [float(field[b, act][near].mean()) for act in ("keep", "reduce")] for b in bends}
    far_cost = {b: float(np.mean([field[b, act][far].mean() for act in ("keep", "reduce")])) for b in bends}
    best, margins = margins_from_costs(near_cost, far_cost)
    return {"chosen": best, "remote_mean_mm": far_cost, "local_mean_mm": near_cost,
            "counts": [int(near.sum()), int(far.sum())], "margins": margins}


def grade(rows, bends, release_bend, info):
    methods = {}
    for name in [f"{b:g}" for b in bends] + ["remote", "uniform", "profiled", "release"]:
        key = f"{release_bend:g}" if name == "release" else name
        correct, cad = [], []
        for tag, row in rows.items():
            condition = tag[:-1]
            margins = row.get("margins", {})
            margin = margins.get(key)
            act = None if margin is None or margin == 0 else ("keep" if margin > 0 else "reduce")
            correct.append(act == ("keep" if condition == "clean" else "reduce"))
            cad.append(act is not None and info["conditions"][condition][act]["cad"])
        methods[name] = [sum(correct), int(all(correct)), int(all(cad))]
    return methods


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = configurations(a)
    conf = read(a.confirmation / "protocol.json")
    development = conf["excluded_development"]
    pilot = read(a.diagnosis / "protocol.json")
    if development != pilot["id"]:
        raise ValueError("Different development donor")
    rosters = {g: path for path in a.prepared for g in read(path / "protocol.json")["ids"]}
    ids = [development] + conf["ids"]
    if len(ids) != 8 or set(rosters) != set(ids):
        raise ValueError("Different preregistered cohorts")
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "ids": ids,
                "confirmation": digest(a.confirmation / "protocol.json"), "pilot": development,
                "stiffness": "nominal and release" if a.paired else sorted(cfg),
                "support_mm": [50, 100], "n_points": 2000,
                "primary": "both repeats on both cuts; seven donors separate from pilot"})
    if a.prepare_only:
        return
    totals, eligible = {}, {}
    for gid in ids[:a.limit]:
        sid = gid.split("__")[-1]
        base = rosters[gid]
        info = read(base / (sid + "_cuts.json"))
        out = a.out / (sid + ".json")
        if not out.exists():
            mat = ({"bend": pilot["edge_ke"][1], "path": str(a.diagnosis / "release_material.yaml")}
                   if gid == development else conf["material"][gid])
            bends = sorted({1, mat["bend"]}) if a.paired else sorted(cfg)
            released = a.dataset.joinpath(*gid.split("__"), sid + "_sim.ply")
            target = (read(base / (sid + ".json")) if gid == development else
                      read(a.confirmation / "nominal" / (sid + ".json")))
            if target["released_surface"] != digest(released) or target["id"] != gid:
                raise ValueError("Different release target")
            rows = {}
            if a.cached:
                archived = read(a.cached / (sid + ".json"))
                if archived["id"] != gid or archived["release_bend"] != mat["bend"]:
                    raise ValueError("Cached distances have different provenance")
                old = read(a.cached / "protocol.json")
                new = read(a.out / "protocol.json")
                if {k:v for k,v in old.items() if k != "source"} != {k:v for k,v in new.items() if k != "source"}:
                    raise ValueError("Different material or observation protocol")
                rows = archived["rows"]
                if set(rows) != {"clean0", "clean1", "damaged0", "damaged1"}:
                    raise ValueError("Missing action comparison")
                for row in rows.values():
                    if row.get("missing"):
                        continue
                    near, far = [{float(k): v for k, v in row[n].items()}
                                 for n in ("local_mean_mm", "remote_mean_mm")]
                    if set(near) != set(bends) or set(far) != set(bends):
                        raise ValueError("Cached distances have different stiffness options")
                    best, margins = margins_from_costs(near, far)
                    if best != row["chosen"] or any(margins[n] != row["margins"][n]
                                                    for n in ("remote", "uniform", "profiled")):
                        raise ValueError("Cached material choice did not replay")
                    row["margins"] = margins
            else:
                seed = int.from_bytes(hashlib.sha256((gid + "/release").encode()).digest()[:4], "big")
                obs = sample_points(read_surface(released, 10), 2000, seed)
            for condition in (() if a.cached else ("clean", "damaged")):
                specs = {k: base / sid / condition / k / (sid + "_specification.json") for k in ("keep", "reduce")}
                if any(digest(v) != info["conditions"][condition][k]["spec"] for k, v in specs.items()):
                    raise ValueError("Different registered actions")
                joins = changed_stitches(specs["keep"], specs["reduce"])
                for i in range(2):
                    paths = {(b, k): geometry(a, gid, spec, released, i, b, cfg[b], gid == development, mat)
                             for b in bends for k, spec in specs.items()}
                    rows[condition + str(i)] = contrast(obs, paths, specs, sid, joins)
            methods = grade(rows, bends, mat["bend"], info)
            record_json(out, {"id": gid, "release_bend": mat["bend"], "rows": rows, "methods": methods})
        rec = read(out)
        if rec["id"] != gid:
            raise ValueError("Different saved geometry")
        if gid != development:
            for name, scores in rec["methods"].items():
                totals[name] = [a + b for a, b in zip(totals.get(name, [0, 0, 0]), scores, strict=True)]
                eligible[name] = eligible.get(name, 0) + 1
    if a.limit is None:
        record_json(a.out / "summary.json", {"development_excluded": development, "heldout": 7,
                    "columns": ["correct", "garments_intent", "garments_CAD"], "methods": totals,
                    "eligible": eligible})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, action="append", required=True)
    for name in ("dataset", "confirmation", "diagnosis", "config", "system-dir", "texture", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--cached", type=Path)
    run(p.parse_args())
