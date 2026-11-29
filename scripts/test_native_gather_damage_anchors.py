"""Cross the injected deformation with the repair anchor at fixed observed excess."""

import argparse
from pathlib import Path

import numpy as np
import yaml
from anchor_cap_repairs import anchored
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from repair_cap_placement_pairs import shrink_cap
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from test_damage_on_native_gathers import actions
from transfer_sleeve_witnesses import cap_edges


def trial(a, gid):
    sid = gid.split("__")[-1]
    baseline = read(a.prepared / (sid + "_cuts.json"))
    folder = a.dataset.joinpath(*gid.split("__"))
    spec = folder / (sid + "_specification.json")
    bp = folder / (sid + "_body_measurements.yaml")
    if [digest(spec), digest(bp)] != [baseline["source"], baseline["body"]]:
        raise ValueError("Different released pattern or body")
    native = load_garmentcode(read(spec))
    raw, _ = decode(native)
    caps = list(cap_edges(canonical(native)).values())
    keys = {frozenset(e) for e in caps}
    guards = [(s.a, s.b) for s in raw.stitches if frozenset((s.a, s.b)) not in keys
              and abs(raw.edge(s.a).length() - raw.edge(s.b).length()) <= 3]
    arm = 10 * yaml.safe_load(bp.read_text())["body"]["arm_length"]
    expand = {s: 1.20 * raw.edge(s).length() for s, _ in caps}
    damage = {
        "midpoint": shrink_cap(raw, caps, target_lengths=expand, deadband_mm=0),
        "upper": anchored(raw, caps, True, True, span=(None, False), target_lengths=expand, deadband_mm=0),
    }
    ref = samples(raw)
    rows = {}
    for forward, cut in damage.items():
        lens = {s: cut.edge(s).length() / 1.20 for s, _ in caps}
        incoming = samples(cut)
        fixed = np.linalg.norm(incoming - ref, axis=1) <= 1e-6
        for k, q in (("midpoint", shrink_cap(cut, caps, target_lengths=lens, deadband_mm=0)),
                     ("deployed", actions(cut, caps, arm)["reduce"]),
                     ("upper", anchored(cut, caps, True, True, span=(None, False), target_lengths=lens, deadband_mm=0))):
            xyz = samples(q)
            length = max(abs(q.edge(s).length() - raw.edge(s).length()) for s, _ in caps)
            lost = sum(abs(q.edge(s).length() - q.edge(t).length()) > 3 for s, t in guards)
            moved = int(np.sum(np.linalg.norm(xyz - incoming, axis=1)[fixed] > 1))
            entry = rows[forward + "/" + k] = {
                "cap_error_mm": float(length), "other_equal_seams_lost": lost, "stationary_samples_moved": moved,
                "outline_mean_mm": float(np.linalg.norm(xyz - ref, axis=1).mean()),
                "outline_max_mm": float(np.linalg.norm(xyz - ref, axis=1).max()),
                "cad": bool(length <= 3 and lost == 0 and moved == 0),
            }
            if forward == "midpoint" and k == "deployed":
                old = baseline["conditions"]["damaged"]["reduce"]
                if any(not np.isclose(v, old[n], atol=1e-8, rtol=0) for n, v in entry.items() if n in old):
                    raise ValueError("Original gather repair did not replay")
    if rows["midpoint/midpoint"]["outline_max_mm"] > 1e-6:
        raise ValueError("Midpoint forward/inverse sanity check failed")
    return {"id": gid, "rows": rows}


def run(a):
    proto = a.prepared / "protocol.json"
    ids = read(proto)["ids"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "study": digest(proto),
                "forward": ["midpoint", "upper"], "inverse": ["midpoint", "upper", "deployed"]})
    summary = {}
    for gid in ids:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, trial(a, gid))
        r = read(f)
        if r["id"] != gid:
            raise ValueError("Different saved donor")
        for m, v in r["rows"].items():
            summary[m] = summary.get(m, 0) + int(v["cad"])
    record_json(a.out / "summary.json", {"designs": len(ids), "cad": summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("prepared", "dataset", "out"):
        p.add_argument("--" + n, type=Path, required=True)
    run(p.parse_args())
