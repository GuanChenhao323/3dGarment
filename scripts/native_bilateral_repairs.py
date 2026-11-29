"""Register and mesh an outcome-blind paired subset of the bilateral repair study."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from native_stitch_indices import load_indexed_native
from prepare_recovered_drapes import record_json
from probe_collapsed_seams import native_mesh

ARMS = (
    "native",
    "pristine",
    "raw",
    "full_original",
    "full_median_all_four",
    "full_mixture_model",
    "target_original",
    "target_median_all_four",
    "target_mixture_model",
)


def register(a):
    design = json.loads(a.pairs.read_text())
    key = lambda p: hashlib.sha256(
        ("bilateral-native-v1:" + p["asymmetric"] + ":" + p["symmetric"]).encode()
    ).digest()
    selected = sorted(design["pairs"], key=key)[: a.n]
    if a.n < 1 or len(selected) != a.n:
        raise ValueError("Invalid pair count")
    ids = [r[t] for r in selected for t in ("asymmetric", "symmetric")]
    record_json(
        a.out,
        {
            "ids": ids,
            "pairs": selected,
            "parent": hashlib.sha256(a.pairs.read_bytes()).hexdigest(),
            "arms": list(ARMS),
            "view": "broad",
            "model": "paired",
            "selection": "first complete pairs by prespecified hash, independent of prediction, repair and mesh outcomes",
            "endpoints": [
                "native mesh success",
                "normalized target sewing-line chord error relative to pristine quantized simulation",
                "whole surface distance to shared reference",
                "static convergence and collisions",
            ],
        },
    )


def mesh(a):
    selected = json.loads(a.roster.read_text())
    if selected["arms"] != list(ARMS):
        raise ValueError("Different native study")
    res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    a.out.mkdir(parents=True, exist_ok=True)
    ids = [rid.removesuffix(":geo2con") for rid in selected["ids"]]
    idfile = a.out / "ids.txt"
    if idfile.exists() and idfile.read_text().splitlines() != ids:
        raise ValueError("Different native IDs")
    if not idfile.exists():
        idfile.write_text("".join(i + "\n" for i in ids))
    for gid in ids[: a.limit]:
        batch, body, sid = gid.split("__")
        case = a.variants / sid
        fname = sid + "_specification.json"
        trace = json.loads((case / "trace.json").read_text())
        target = {tuple(e) for e in trace["edge"]}
        rawspec = a.dataset / batch / body / sid / fname
        _, indexed = load_indexed_native(rawspec)
        hits = [i for i, s in indexed.items() if {s.a, s.b} == target]
        if len(hits) != 1:
            raise ValueError("Missing or ambiguous native target")
        cache = {}
        rows = {}
        for arm in ARMS:
            path = rawspec if arm == "native" else case / arm / fname
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            _, indices = load_indexed_native(path)
            if set(indices) != set(indexed) or any(
                (a.a, a.b) != (indices[i].a, indices[i].b) for i, a in indexed.items()
            ):
                raise ValueError("Native sewing correspondence changed")
            if digest not in cache:
                record = a.out / (sid + "_" + digest + ".json")
                if record.exists():
                    result = json.loads(record.read_text())
                else:
                    result = {
                        "sha256": digest,
                        "resolution": res,
                        "mesh": native_mesh(path, res),
                    }
                    record_json(record, result)
                if result["sha256"] != digest or result["resolution"] != res:
                    raise ValueError("Different cached mesh")
                cache[digest] = result["mesh"]
            rows[arm] = {
                "id": gid,
                "arm": arm,
                "native_stitch_index": hits[0],
                "target": trace["edge"],
                "mesh": cache[digest],
                "sha256": digest,
            }
            if arm != "native":
                record_json(case / arm / "export.json", rows[arm])
        record_json(a.out / (sid + "_preflight.json"), rows)
    if all(
        (a.out / (gid.split("__")[-1] + "_preflight.json")).is_file() for gid in ids
    ):
        record_json(
            a.out / "preflight.json",
            {
                gid: json.loads(
                    (a.out / (gid.split("__")[-1] + "_preflight.json")).read_text()
                )
                for gid in ids
            },
        )


def score(a):
    from trace_alternative_material_edges import extract, distance

    roster = json.loads(a.roster.read_text())
    preflight = json.loads((a.preflight / "preflight.json").read_text())
    config = (
        hashlib.sha256(a.config.read_bytes()).hexdigest(),
        yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"],
    )
    results = {}
    for rid in roster["ids"]:
        gid = rid.removesuffix(":geo2con")
        sid = gid.split("__")[-1]
        mesh_cache = {}
        values = {}
        rows = {}
        for arm in roster["arms"]:
            rec = json.loads((a.simulations / sid / arm / "result.json").read_text())
            proto = rec["protocol"]
            pf = preflight[gid][arm]
            if (
                proto["id"],
                proto["arm"],
                proto["spec_sha256"],
                proto["config_sha256"],
            ) != (gid, arm, pf["sha256"], config[0]):
                raise ValueError("Unmatched drape or native preflight")
            row = {"failure": rec.get("failure"), "mesh": pf["mesh"]["success"]}
            rows[arm] = row
            if rec.get("failure") or not rec.get("drape"):
                continue
            drape = rec["drape"]
            row.update(
                {k: drape[k] for k in ("static", "self_collisions", "body_collisions")}
            )
            row["surface_error_to_dataset_mm"] = 0.5 * sum(
                rec["distance"][k]["mean_mm"]
                for k in ("candidate_to_reference", "reference_to_candidate")
            )
            edges = [tuple(e) for e in pf["target"]]
            material = extract(
                {
                    **rec,
                    "protocol": {
                        **proto,
                        "spec": proto["spec_sha256"],
                        "config": proto["config_sha256"],
                    },
                },
                config,
                edges,
                mesh_cache,
                False,
            )
            values[arm] = [material[e][0]["chords_per_rest_length"] for e in edges]
        for arm, data in values.items():
            if "pristine" in values:
                rows[arm]["chord_rms_vs_pristine"] = [
                    distance(x, y) for x, y in zip(data, values["pristine"])
                ]
        results[gid] = rows
    record_json(a.out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("register")
    r.add_argument("--pairs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--n", type=int, default=2)
    m = sub.add_parser("mesh")
    for n in ("roster", "config", "dataset", "variants", "out"):
        m.add_argument("--" + n, type=Path, required=True)
    m.add_argument("--limit", type=int)
    s = sub.add_parser("score")
    for n in ("roster", "preflight", "config", "simulations", "out"):
        s.add_argument("--" + n, type=Path, required=True)
    a = p.parse_args()
    if a.mode == "register":
        register(a)
    elif a.mode == "mesh":
        mesh(a)
    else:
        score(a)
