"""Choose between two exact same-length source placements using flat cues or an independent drape."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import max_difference, replay_difference
from probe_program_cap_ambiguity import canonical
from scipy.spatial import cKDTree
from score_cap_local_surfaces import cap_sites
from select_native_cap_anchor import costs, family
from sewable.core.pattern import load_garmentcode
from test_damage_on_native_gathers import actions
from test_visible_cap_scan import distances
from transfer_sleeve_witnesses import cap_edges


def flat_case(a, gid):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    arm = 10 * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())["body"]["arm_length"]
    pairs = {}
    for t in (0, 1):
        base = a.witness / sid / str(t)
        candidates = [load_garmentcode(read(base / key / (sid + "_specification.json"))) for key in ("mid", "upper")]
        caps = list(cap_edges(canonical(candidates[0])).values())
        observations = [family(q, caps, 1.2, [i])[i] for i, q in enumerate(candidates)]
        if replay_difference(*observations) > 2e-6 or canonical(observations[0]) != canonical(observations[1]):
            raise ValueError("Candidates did not produce the same input after native serialization")
        # Use the same canonical ordering for every input, independent of which source is native.
        observed = observations[0]
        editor = actions(observed, caps, arm)["reduce"]
        cue = [costs(q, caps) for q in candidates]
        modes = {key: [c[key] for c in cue] for key in ("guides", "seams")}
        modes["joint"] = [sum(c.values()) for c in cue]
        modes["closest_to_editor"] = [max_difference(q, editor) for q in candidates]
        modes["least_motion"] = [max_difference(q, observed) for q in candidates]
        selected = {k: int(round(v[1], 8) <= round(v[0], 8)) for k, v in modes.items()}
        selected.update(always_mid=0, always_upper=1)
        ranked = [(round(c["guides"], 8), round(c["seams"], 8), -i) for i, c in enumerate(cue)]
        selected["seams_on_guide_tie"] = int(ranked[1] < ranked[0])
        pairs[str(t)] = {"costs": modes, "choices": selected}
    return pairs


def surface_case(a, gid, drape):
    sid = gid.split("__")[-1]
    rows = {}
    for fault in ("0", "1"):
        meshes, hashes, sites = {}, {}, {}
        for action in ("mid", "upper"):
            spec = a.witness / sid / fault / action / (sid + "_specification.json")
            for i in range(2):
                rec = read(a.drapes / sid / fault / action / str(i) / "result.json")
                if rec["protocol"]["spec"] != digest(spec) or rec["protocol"]["repeat"] != i:
                    raise ValueError("Different realization")
                if rec.get("failure"):
                    continue
                path = Path(rec["drape"]["final_mesh"])
                meshes[action, i] = read_surface(path, 10)
                hashes[action, i] = digest(path)
                sites[action, i] = cap_sites(path, sid, spec)[0]
        for i in range(2):
            j = 1 - i
            for target in ("mid", "upper"):
                key = f"{fault}/{target}{i}"
                if any(k not in meshes for k in ((target, i), ("mid", j), ("upper", j))):
                    rows[key] = {"missing": True}
                    continue
                seed = int.from_bytes(hashlib.sha256((gid + "/" + key).encode()).digest()[:4], "big")
                points = sample_points(meshes[target, i], 2000, seed)
                same = hashes[target, i] in [hashes[k, j] for k in ("mid", "upper")]
                region = cKDTree(np.vstack([sites[k, j] for k in ("mid", "upper")])).query(points)[0] <= 50
                diff = distances(points, meshes["mid", j]) - distances(points, meshes["upper", j])
                rows[key] = {"duplicate_mesh": same, "points": int(region.sum()), "target": target,
                             "global_mm": float(diff.mean()), "local_mm": float(diff[region].mean()) if region.any() else None}
    counts = {k: sum(not v.get("missing") and not v["duplicate_mesh"] and v[k] not in (None, 0)
                     and (v[k] > 0) == (v["target"] == "upper") for v in rows.values())
              for k in ("global_mm", "local_mm")}
    return {"rows": rows, "correct": counts, "released": drape["correct"]}


def run(a):
    eligible = read(a.witness / "summary.json")["eligible_drapes"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)),
                "witness": digest(a.witness / "summary.json"), "ids": eligible, "flat_tie": "upper",
                "reciprocal": "use the other candidate repeat and count identical target hashes as failures"})
    totals = {}
    for gid in eligible:
        scores = flat_case(a, gid)
        record_json(a.out / (gid.split("__")[-1] + ".json"), {"id": gid, "pairs": scores})
        for key in scores["0"]["choices"]:
            correct = sum(r["choices"][key] == int(t) for t,r in scores.items())
            count = totals.setdefault(key, [0, 0])
            count[0] += correct
            count[1] += correct == 2
    record_json(a.out / "summary.json", {"n": len(eligible), "flat": totals})
    if a.drapes and eligible:
        drape = read(a.drapes / "summary.json")
        if drape["id"] != eligible[0]:
            raise ValueError("Different surface pilot")
        record_json(a.out / "reciprocal.json", surface_case(a, eligible[0], drape))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("witness", "dataset", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--drapes", type=Path)
    run(p.parse_args())
