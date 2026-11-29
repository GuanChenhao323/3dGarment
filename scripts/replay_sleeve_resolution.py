"""Replay unlabelled resolution and grade its native exports against the frozen redraft outcomes."""

import argparse
import hashlib
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from attribute_repair_support import valid_seams
from compare_drape_surfaces import read_surface, sample_points
from compare_visible_repairs import pair
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import native_draft, program_twins
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import run as resolve
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import constraints_text
from transfer_sleeve_witnesses import cap_edges


def grade(raw, cut, target, graph, caps, task, history, *, native_target=False):
    ref, g = (target, graph) if native_target else decode(target, constraints_text(target, graph))
    keys = {pair(*k) for k in caps}
    initial, xyz, desired = [samples(q) for q in (raw, cut, ref)]
    move = np.linalg.norm(xyz - initial, axis=1)
    stationary = np.linalg.norm(initial - desired, axis=1) <= 1e-6
    bad = int((move[stationary] > 1).sum())
    valid = valid_seams(cut, g)[0]
    if task == "repair":
        before = valid_seams(raw, g)[0]
        lost = len(before - valid)
        good = (move.max() <= 1e-6 if history == "gather" else
                keys.issubset(valid) and not (keys & before) and not lost and not bad)
    else:
        lost = len(valid_seams(ref, g)[0] - keys - valid)
        good = not lost and not bad and all(abs(cut.edge(s).length() - ref.edge(s).length()) <= 3 for s,_ in caps)
    return bool(good), lost, bad, float(np.linalg.norm(xyz - desired, axis=1).mean())


def case(a, gid):
    sid = gid.split("__")[-1]
    file = sid + "_specification.json"
    folder = a.dataset.joinpath(*gid.split("__"))
    d = a.study
    control = read(d / "release_targets" / (sid + ".json"))
    old = read(d / "cap_projection" / (sid + ".json"))
    cohort = read(a.cohort / (sid + ".json"))
    if any(r["id"] != gid for r in (control, old, cohort)):
        raise ValueError("Different donor")
    plain, pg, gather, gg, damaged = program_twins(cohort, a.dataset)
    raw, _ = decode(damaged)
    caps = list(cap_edges(canonical(gather)).values())
    targets = {("gather", "repair"): (gather, gg), ("plain", "repair"): (plain, pg),
               ("gather", "edit"): native_draft(cohort, a.dataset, 1.2 * 1.1),
               ("plain", "edit"): native_draft(cohort, a.dataset, 1.1)}
    rows, grades = {}, {}
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        tmp = Path(tmp)
        for k in ("plain0", "plain1", "gather0", "gather1", "release"):
            path = (folder / (sid + "_sim.ply") if k == "release" else Path(read(
                    d / "references" / sid / k[:-1] / k[-1] / "result.json")["drape"]["final_mesh"]))
            seed = int.from_bytes(hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big")
            pts = tmp / "query.npy"
            np.save(pts, sample_points(read_surface(path, 10), 2000, seed))
            for j in range(2):
                with tempfile.TemporaryDirectory(dir=tmp) as dst:
                    args = SimpleNamespace(pattern=d / "references" / sid / "gather" / file,
                        body_measurements=folder / (sid + "_body_measurements.yaml"), points_mm=pts, work=tmp / "work",
                        out=Path(dst), edit_factor=1.1, keep_simulation=d / "candidates" / sid / "keep" / str(j) / "result.json",
                        repair_simulation=d / "candidates" / sid / "repair" / str(j) / "result.json")
                    result = resolve(args)
                    key = f"{k}/{j}"
                    prev = control["scores"][key]
                    if (result["local_points"] != prev["local_points"] or
                        not np.isclose(result["repair_minus_keep_mm"], prev["local"], atol=1e-8, rtol=0)):
                        raise ValueError("Registered measured margin failed replay")
                    rows[key] = {n:result[n] for n in ("action", "local_points", "repair_minus_keep_mm", "repair_sha256", "edit_sha256")}
                    if k != "release":
                        for task in ("repair", "edit"):
                            spec = args.out / task / file
                            if digest(spec) != result[task + "_sha256"]:
                                raise ValueError("Emitted pattern changed")
                            grades[key, task] = grade(raw, load_garmentcode(read(spec)), *targets[k[:-1], task],
                                                       caps, task, k[:-1])
            pts.unlink()
    joint = []
    for i in range(2):
        for j in range(2):
            pair_keys = [f"{h}{i}/{j}" for h in ("gather", "plain")]
            label = "".join(str(int(rows[k]["action"] == "keep")) for k in pair_keys)
            saved = old["projected"][label]
            for task in ("repair", "edit"):
                x, y = [grades[k, task] for k in pair_keys]
                if ((x[0] and y[0], x[1] + y[1], x[2] + y[2]) !=
                    (saved[task], saved[task + "_lost"], saved[task + "_unchanged_samples_moved"]) or
                    not np.isclose((x[3] + y[3]) / 2, saved[task + "_mean_mm"], atol=1e-6, rtol=0)):
                    raise ValueError("Exported CAD differs from native redraft score")
            joint.append(saved["joint"])
    return {"id": gid, "queries": rows, "cad_all": all(joint)}


def run(a):
    ids = read(a.study / "references/registration.json")["cases"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)),
        "resolver": digest(Path(__file__).with_name("resolve_sleeve_from_drape.py")),
        "observations": digest(a.study / "release_targets/summary.json"),
        "editor": digest(a.study / "cap_projection/summary.json"), "ids": list(ids)})
    totals = {"queries": 0, "cad_all": 0}
    for gid in ids:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, case(a, gid))
        r = read(f)
        if r["id"] != gid:
            raise ValueError("Different stored donor")
        totals["queries"] += len(r["queries"])
        totals["cad_all"] += r["cad_all"]
    record_json(a.out / "summary.json", {"designs": len(ids), **totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("study", "dataset", "cohort", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
