"""Use available inverse hypotheses and a repeat-based keep test on a frozen released-drape study."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import field
from export_repair_spec import NonrepresentableBezier
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import save
from score_cap_local_surfaces import cap_sites
from sewable.core.pattern import load_garmentcode
from test_released_expansion_amount import fit, inverse
from test_three_sleeve_actions import measure
from transfer_sleeve_witnesses import cap_edges


def run(a):
    meta = read(a.study / "protocol.json")
    base = read(a.study / "summary.json")
    gid = meta["id"]
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    filename = sid + "_specification.json"
    source = folder / filename
    release = folder / (sid + "_sim.ply")
    if digest(release) != meta["release"] or digest(source) != meta["source"] or base["id"] != gid:
        raise ValueError("Wrong registered source or target")
    native = load_garmentcode(read(source))
    obsmesh = read_surface(release, 10)
    seed = int.from_bytes(hashlib.sha256((gid + "/amount").encode()).digest()[:4], "big")
    rows = {}
    for condition in ("clean", "damaged"):
        keep_path = a.study / condition / "keep" / filename
        incoming = read(keep_path)
        caps = list(cap_edges(canonical(load_garmentcode(incoming))).values())
        paths = {}
        for arm in ("keep", "mid", "upper"):
            spec = a.study / condition / arm / filename
            for i in range(2):
                rec = read(spec.parent / str(i) / "result.json")
                stamp = {"cut": digest(spec), "material": meta["material"], "texture": meta["texture"], "repeat": i}
                if rec["protocol"] != stamp:
                    raise ValueError("Changed candidate")
                if not rec.get("failure"):
                    paths[arm, i] = Path(rec["drape"]["final_mesh"])
        for i in range(2):
            key = f"{condition}/{i}"
            row = rows[key] = {}
            if ("keep", i) not in paths or ("keep", 1-i) not in paths:
                continue
            keep_mesh = read_surface(paths["keep", i], 10)
            points = sample_points(keep_mesh, 20000, seed)
            sites, _ = cap_sites(paths["keep", i], sid, keep_path)
            near = points[cKDTree(sites).query(points)[0] <= 50][::4]
            if not len(near):
                continue
            probes = (near[:, None, :] + np.vstack((np.zeros(3), 10*np.eye(3), -10*np.eye(3)))).reshape(-1, 3)
            first, obs = field(probes, keep_mesh), field(probes, obsmesh)
            second = field(probes, read_surface(paths["keep", 1-i], 10))
            d_obs, d_repeat = float(np.mean((obs-first)**2)), float(np.mean((second-first)**2))
            row.update(observed_mse=d_obs, repeat_mse=d_repeat)
            fits = [(*fit(first, field(probes, read_surface(paths[arm, i], 10)), obs), anchor)
                    for anchor, arm in enumerate(("mid", "upper")) if (arm, i) in paths]
            if not fits:
                continue
            _, amount, anchor = min(fits)
            if len(fits) == 2 and (base["rows"][key]["released"]["amount"] != amount or base["rows"][key]["released"]["anchor"] != anchor):
                raise ValueError("Complete-library baseline failed exact replay")
            for name, v in (("available", amount), ("repeat_gate", 0. if d_obs <= d_repeat else amount)):
                r = row[name] = {"amount": v, "anchor": anchor, "pass": False}
                try:
                    updated = inverse(incoming, caps, v, anchor)
                except NonrepresentableBezier as exc:
                    r["failure"] = str(exc)
                    continue
                bound = max_difference(load_garmentcode(updated), native)
                checks = measure(updated, native, 1.)
                r.update(checks, boundary_mm=bound)
                r["pass"] = bool(bound <= 3. and checks["cap_and_joins"])
    save(a.out / "summary.json", {"id": gid, "frozen": digest(a.study / "summary.json"), "scorer": digest(Path(__file__)),
         "rows": rows, "passes": {m: sum(r.get(m, {}).get("pass", False) for r in rows.values()) for m in ("available", "repeat_gate")}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "dataset", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
