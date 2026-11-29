"""Compare published learned and exact unsigned distance fields for the same two executable actions."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from run_chunked_validation import digest, select_card
from test_stemnet_cap_drapes import decode, encode_observation, model_context, read, weight_digest, write_once


def cost(observation, left, right):
    return float(np.mean((observation - left) ** 2) - np.mean((observation - right) ** 2))


def score(a, gid, manifest, model, params, normalizer):
    from estimate_cap_fullness_from_surface import candidate_fields, field
    from run_tto_delta_on_test_set import MAX_DISTANCE
    from score_cap_local_surfaces import case_geometry

    sid = gid.split("__")[-1]
    meshes, points, sites, _, _ = case_geometry(a, gid, manifest)
    bases = candidate_fields(meshes, points, sites)
    if MAX_DISTANCE != 0.01:
        raise ValueError("Unexpected published UDF normalization")
    labels = {}
    latents = {}
    with torch.no_grad():
        for k, item in manifest["renders"].items():
            if k not in meshes:
                continue
            source = a.candidates if k[:-1] in ("keep", "repair") else a.references
            r = read(source / sid / k[:-1] / k[-1] / "result.json")
            mesh = Path(r["drape"]["final_mesh"])
            if digest(mesh) != item["mesh"]:
                raise ValueError("The encoder did not receive its registered surface")
            seed = int.from_bytes(hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big")
            _, z = encode_observation(model, normalizer, mesh, seed)
            labels[k] = decode(model, params, z)
            latents[k] = model.decode_latents(z)
            if source == a.references:
                baseline = read(a.direct / (sid + "_" + k + ".json"))
                old = baseline["predictions"]["initial"]
                if (baseline["id"] != [gid, k] or old["action"] != labels[k]["action"]
                    or not np.allclose(old["factors"], labels[k]["factors"], rtol=0, atol=1e-4)):
                    raise ValueError("Frozen parameter-head prediction failed replay")
        rows = {}
        for j, (probes, _, _) in bases.items():
            # Solver meshes are in centimetres; the frozen geometric probes are in millimetres.
            xyz = torch.as_tensor(probes / 10, dtype=torch.float32, device="cuda")
            queries = normalizer.normalize_pcd(xyz)
            exact = {k: np.minimum(field(probes, mesh), 10) / 10 for k, mesh in meshes.items()}
            learned = {}
            for k, z in latents.items():
                v = torch.cat([model.predict_udf(z, chunk[None]).reshape(-1)
                               for chunk in queries.split(512)])
                if not torch.isfinite(v).all():
                    raise ValueError("Non-finite learned field")
                learned[k] = torch.clamp(v, 0, 1).cpu().numpy()
            l, r = "repair" + str(j), "keep" + str(j)
            for h in ("plain", "gather"):
                for i in range(2):
                    k = h + str(i)
                    if any(n not in learned for n in (k, l, r)):
                        continue
                    v = {}
                    for m, obs, candidates in (("exact", exact, exact), ("learned", learned, learned),
                                               ("learned_target", learned, exact), ("learned_candidates", exact, learned)):
                        v[m] = cost(obs[k], candidates[l], candidates[r])
                    v["parameters"] = (cost(*(np.array(labels[n]["factors"]) for n in (k, l, r)))
                                       if all(all(labels[n]["sleeves"]) for n in (k, l, r)) else None)
                    rows[f"{h}{i}_vs_{j}"] = v
    cad = read(a.cad / (sid + ".json"))
    if cad["id"] != gid:
        raise ValueError("Different CAD donor")
    methods = {}
    for m in ("exact", "learned", "learned_target", "learned_candidates", "parameters"):
        correct, reported, passed = 0, 0, []
        for i in range(2):
            for j in range(2):
                pair = []
                for h in ("gather", "plain"):
                    margin = rows.get(f"{h}{i}_vs_{j}", {}).get(m)
                    action = None if margin is None or margin == 0 else int(margin > 0)
                    pair.append(action)
                    reported += action is not None
                    correct += action == int(h == "gather")
                passed.append(None not in pair and cad["binary_actions"]["".join(map(str, pair))]["joint"])
        methods[m] = {"reported": reported, "correct": correct, "intent": correct == 8, "cad": all(passed)}
    return {"id": gid, "parameters": labels, "margins": rows, "methods": methods}


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    old = read(a.direct / "protocol.json")
    if ("encoder_seed" not in old or old["steps"] != 0 or old["weights_md5"] != weight_digest(a)
        or old["body"] != digest(a.body) or old["images"] != digest(a.images / "summary.json")):
        raise ValueError("Different direct model or observation protocol")
    write_once(a.out / "protocol.json", {"source": digest(Path(__file__)),
               "direct": digest(a.direct / "protocol.json"), "cad": digest(a.cad / "summary.json"),
               "support": "candidate_fields of the frozen continuous experiment, 50 mm neighborhood",
               "unit": "both learned and exact fields clipped at the upstream 10 mm limit",
               "points": 5120})
    model, params, normalizer = model_context(a)
    views = read(a.images / "summary.json")
    totals = {}
    for gid in list(views)[:a.limit]:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            write_once(f, score(a, gid, views[gid], model, params, normalizer))
        item = read(f)
        if item["id"] != gid:
            raise ValueError("Different stored observation")
        for k, v in item["methods"].items():
            t = totals.setdefault(k, dict.fromkeys(v, 0))
            for m in t:
                t[m] += v[m]
    if a.limit is None:
        write_once(a.out / "summary.json", {"designs": len(views), "methods": totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("images", "references", "candidates", "source", "weights", "body", "cad", "direct", "out"):
        p.add_argument("--" + n, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    a.infer_joins = True
    with select_card(min_free_gib=16, idle_only=True) as (uid, _):
        os.environ["CUDA_VISIBLE_DEVICES"] = uid
        run(a)
