"""Score the draped cloth next to the exact seam whose inferred declaration was changed."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from native_stitch_indices import load_indexed_native
from panel_material_probes import OFFSETS, N
from prepare_recovered_drapes import record_json
from trace_alternative_material_edges import distance
from trace_panel_edit_neighborhood import extract


def features(record, request, config, cache):
    sid = record["protocol"]["id"].split("__")[-1]
    spec = Path(record["drape"]["final_mesh"]).with_name(sid + "_specification.json")
    _, edges = load_indexed_native(spec)
    pair = {tuple(request[s]) for s in ("long", "short")}
    (index,) = [i for i, st in edges.items() if {st.a, st.b} == pair]
    protocol = record["protocol"]
    adapted = {
        **record,
        "protocol": {
            **protocol,
            "spec_sha256": protocol["spec"],
            "config_sha256": protocol["config"],
        },
        "export": {"stitch": index, "short": request["short"], "long": request["long"]},
    }
    return extract(adapted, config, cache)


def run(a):
    studies = {name: Path(directory) for name, directory in a.study}
    if len(studies) != len(a.study):
        raise ValueError("Duplicate treatment")
    rosters = [json.loads((s / "selection.json").read_text()) for s in studies.values()]
    if any(r != rosters[0] for r in rosters):
        raise ValueError("Study populations differ")
    if a.only and not any(r["id"].split("__")[-1] == a.only for r in rosters[0]):
        raise ValueError("Requested garment is outside the registered roster")
    config = (
        hashlib.sha256(a.config.read_bytes()).hexdigest(),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    for case in rosters[0]:
        gid = case["id"]
        sid = gid.split("__")[-1]
        if a.only and sid != a.only:
            continue
        target = json.loads((a.fixed / case["cohort"] / (sid + ".json")).read_text())
        if target["id"] != gid:
            raise ValueError("Different original request")
        cache, fields, quality, refs = {}, {}, {}, {}
        controls = {}
        for name, study in studies.items():
            for arm in (
                "A1",
                "A2",
                "B1",
                "B2",
                "attributed_A",
                "attributed_B",
                "length_A",
                "length_B",
            ):
                r = json.loads(
                    (study / sid / "simulations" / arm / "result.json").read_text()
                )
                protocol = r["protocol"]
                if (protocol["id"], protocol["arm"], protocol["config"]) != (
                    gid,
                    arm,
                    config[0],
                ):
                    raise ValueError("Mismatched native simulation")
                drape = r.get("drape", {})
                if arm.startswith("length_"):
                    identity = (protocol, drape.get("final_mesh"), r.get("failure"))
                    if arm in controls and controls[arm] != identity:
                        raise ValueError(
                            "Unchanged length-graph control has different geometry or drape"
                        )
                    controls[arm] = identity
                label = arm if arm in ("A1", "A2", "B1", "B2") else name + "/" + arm
                if label == arm:
                    identity = (
                        protocol,
                        str(Path(drape["final_mesh"]).resolve()) if drape else None,
                    )
                    if arm in refs:
                        if refs[arm] != identity:
                            raise ValueError(
                                "The treatments must share the same reference drapes"
                            )
                        continue
                    refs[arm] = identity
                quality[label] = {
                    k: drape.get(k)
                    for k in ("static", "self_collisions", "body_collisions")
                }
                if r.get("failure"):
                    quality[label]["failure"] = r["failure"]
                else:
                    fields[label] = features(r, target["request"], config, cache)
        paths = [x[1] for x in refs.values() if x[1] is not None]
        if len(paths) != len(set(paths)):
            raise ValueError("Duplicate native reference state")
        scores = {}
        if all(k in fields for k in ("A1", "A2", "B1", "B2")):
            for off in OFFSETS:
                section = {}
                for feature in fields["A1"][off]:
                    vals = {k: v[off][feature] for k, v in fields.items()}
                    mask = np.logical_and.reduce(
                        [np.isfinite(x).all(axis=1) for x in vals.values()]
                    )
                    s = {"points_of_32": int(mask.sum())}
                    if mask.sum() >= N // 2:
                        valid = {label: x[mask] for label, x in vals.items()}
                        s["repeat_rms"] = [
                            distance(valid[t + "1"], valid[t + "2"]) for t in "AB"
                        ]
                        s["against_intended_repeats"] = {
                            label: [
                                distance(valid[label], valid[label[-1] + i])
                                for i in "12"
                            ]
                            for label in vals
                            if "/" in label
                        }
                    section[feature] = s
                scores[str(off)] = section
        record_json(
            a.out / (sid + ".json"), {"id": gid, "quality": quality, "scores": scores}
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--study", nargs=2, action="append", required=True, metavar=("LABEL", "PATH")
    )
    for name in ("config", "fixed", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--only", help="Score this short garment ID from the matching roster"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)
