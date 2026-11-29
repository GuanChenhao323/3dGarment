"""Evaluate the released NeuralTailor panel and stitch networks on independent sleeve drapes."""

import argparse
import hashlib
import json
from pathlib import Path

import nets
import numpy as np
import torch
import yaml
from compare_drape_surfaces import read_surface, sample_points
from data.panel_classes import PanelClasses
from data.pattern_converter import InvalidPatternDefError, NNSewingPattern
from prepare_recovered_drapes import record_json

from sewable.core.pattern import FormatError, load_garmentcode

WEIGHTS = {
    "att": "7ddc1cb857ae932b2ee7a11f6c0b426ec05c74b0",
    "stitch_model": "7bdd5ef9ed9d981d99861ee7a3dc17715c32d5df",
}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def model(root, name):
    cfg = yaml.safe_load((root / "models" / "att" / (name + ".yaml")).read_text())
    path = root / cfg["NN"]["pre-trained"]
    raw = path.read_bytes()
    if (
        hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        != WEIGHTS[name]
    ):
        raise ValueError("Unexpected official checkpoint")
    m = getattr(nets, cfg["NN"]["model"])(cfg["dataset"], cfg["NN"], cfg["NN"]["loss"])
    ck = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
    m.load_state_dict(
        {k.removeprefix("module."): v for k, v in ck.items()}, strict=True
    )
    m.eval()
    m.device_ids = ["cpu"]
    return m, cfg["dataset"]


def aggregate(spec):
    pattern = load_garmentcode(spec, derive_flip=False)
    lengths = {s: [0.0, 0.0] for s in ("l", "r")}
    regions = {s: set() for s in lengths}
    for stitch in pattern.stitches:
        for sleeve, torso in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
            if sleeve[0] not in ("sleeve_lf", "sleeve_lb", "sleeve_rf", "sleeve_rb"):
                continue
            if torso[0] not in ("top_front", "top_front_left", "top_back"):
                continue
            side = sleeve[0][-2]
            regions[side].add("back" if torso[0] == "top_back" else "front")
            for i, e in enumerate((sleeve, torso)):
                lengths[side][i] += pattern.edge(e).length()
    return {
        s: a / b if b > 0 and regions[s] == {"back", "front"} else None
        for s, (a, b) in lengths.items()
    }


def read_action(ratios):
    values = list(ratios.values())
    if any(x is None or x == 1.1 for x in values):
        return None
    classes = {int(x > 1.1) for x in values}
    return classes.pop() if len(classes) == 1 else None


@torch.inference_mode()
def apply_stitches(p, tm, stats, mapped):
    if not mapped:
        p.stitches_from_pair_classifier(tm, stats)
        return
    p.pattern["stitches"] = []
    edges, mapping, _ = p.all_edge_pairs(device="cpu")
    features = (edges - torch.tensor(stats["f_shift"])) / torch.tensor(stats["f_scale"])
    logits = tm(features).flatten()
    indices = torch.round(logits.sigmoid()).nonzero().flatten().tolist()
    # As upstream, an edge shared across predictions retains its highest-scoring pair.
    # Both the pair and its score must use the original classifier row.
    best = {}
    for i in indices:
        for edge in mapping[i]:
            if edge not in best or logits[i] > logits[best[edge]]:
                best[edge] = i
    for i in indices:
        first, second = mapping[i]
        if best[first] == best[second] == i:
            p.pattern["stitches"].append(
                p._stitch_entry(*first, *second, score=logits[i].item())
            )


@torch.inference_mode()
def predict(mesh, seed, shift, shape, stitch, names, mapped):
    sm, cfg = shape
    tm, scfg = stitch
    stats = cfg["standardize"]
    points = sample_points(read_surface(mesh, 1), cfg["mesh_samples"], seed) + shift
    x = torch.tensor(
        (points - stats["f_shift"]) / stats["f_scale"], dtype=torch.float32
    )
    out = sm(x[None])
    features = out["outlines"][0].cpu().numpy()
    vals = [
        out[k][0].cpu().numpy() * stats["gt_scale"][k] + stats["gt_shift"][k]
        for k in ("outlines", "rotations", "translations")
    ]
    p = NNSewingPattern(view_ids=False, panel_classifier=names)
    try:
        p.pattern_from_tensors(*vals, padded=True)
        apply_stitches(p, tm, scfg["standardize"], mapped)
        ratios = aggregate(p.spec)
        decision = read_action(ratios)
        quality = {
            "panels": len(p.pattern["panels"]),
            "stitches": len(p.pattern["stitches"]),
            "ratios": ratios,
            "decision": decision,
        }
    except (
        InvalidPatternDefError,
        FormatError,
        TypeError,
        ValueError,
        IndexError,
    ) as exc:
        quality = {"error": str(exc), "decision": None}
    return features, quality


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    shape, stitch = (model(a.upstream, x) for x in WEIGHTS)
    names = PanelClasses(str(a.upstream / shape[1]["panel_classification"]))
    if a.native_pattern:
        p = NNSewingPattern(str(a.native_pattern))

        def pairs():
            return {
                frozenset((e["panel"], e["edge"]) for e in s[:2])
                for s in p.pattern["stitches"]
            }

        actual = pairs()
        apply_stitches(p, stitch[0], stitch[1]["standardize"], a.mapped_stitches)
        inferred = pairs()
        print(
            json.dumps(
                {
                    "native": len(actual),
                    "predicted": len(inferred),
                    "overlap": len(actual & inferred),
                }
            )
        )
        return
    if a.native_mesh:
        _, q = predict(
            a.native_mesh, 0, np.zeros(3), shape, stitch, names, a.mapped_stitches
        )
        print(json.dumps(q))
        return
    manifest = json.loads((a.images / "summary.json").read_text())
    body_y = min(
        float(s.split()[2])
        for s in a.body.read_text().splitlines()
        if s.startswith("v ")
    )
    # Native training template floor is -1.120733 m. Garment inputs use centimetres.
    shift = np.array([0.0, -112.0733 - 100 * body_y, 0.0])
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "weights": WEIGHTS,
            "mapped_stitches": a.mapped_stitches,
            "images": digest(a.images / "summary.json"),
            "body": digest(a.body),
            "translation_cm": shift.tolist(),
            "upstream_body_blob": "452c1fbe0af8c6c591cbd8a8b097ea3654c6d425",
            "panels": digest(a.upstream / shape[1]["panel_classification"]),
        },
    )
    rows = []
    for gid, item in manifest.items():
        sid = gid.split("__")[-1]
        f = a.out / (sid + ".json")
        if not f.exists():
            features, recon, comparisons = {}, {}, {}
            for arm in ("plain", "gather", "repair", "keep"):
                parent = a.references if arm in ("plain", "gather") else a.candidates
                for i in range(2):
                    k = arm + str(i)
                    r = json.loads(
                        (parent / sid / arm / str(i) / "result.json").read_text()
                    )
                    if r["protocol"]["id"] != gid or r["protocol"]["repeat"] != i:
                        raise ValueError("Wrong CAD observation")
                    if r.get("failure"):
                        continue
                    mesh = Path(r["drape"]["final_mesh"])
                    if digest(mesh) != item["renders"][k]["mesh"]:
                        raise ValueError("Target differs from registered observation")
                    seed = int.from_bytes(
                        hashlib.sha256((gid + "/" + k).encode()).digest()[:4], "big"
                    )
                    features[k], recon[k] = predict(
                        mesh, seed, shift, shape, stitch, names, a.mapped_stitches
                    )
            for arm in ("plain", "gather"):
                for i in range(2):
                    for j in range(2):
                        k = arm + str(i)
                        if all(
                            n in features
                            for n in (k, "repair" + str(j), "keep" + str(j))
                        ):
                            costs = [
                                float(
                                    np.mean((features[k] - features[b + str(j)]) ** 2)
                                )
                                for b in ("repair", "keep")
                            ]
                            comparisons[f"{k}_vs_{j}"] = (
                                None
                                if costs[0] == costs[1]
                                else int(costs[1] < costs[0])
                            )
            record_json(
                f, {"id": gid, "reconstructions": recon, "comparisons": comparisons}
            )
        row = json.loads(f.read_text())
        if row["id"] != gid:
            raise ValueError("Different saved garment")
        rows.append(row)
    summary = {}
    for m in ("direct", "candidate_outlines"):
        total, answers, right, complete = 0, 0, 0, 0
        for row in rows:
            outcomes = []
            for arm in ("plain", "gather"):
                for i in range(2):
                    k = arm + str(i)
                    choices = (
                        [row["reconstructions"].get(k, {}).get("decision")]
                        if m == "direct"
                        else [row["comparisons"].get(f"{k}_vs_{j}") for j in range(2)]
                    )
                    for x in choices:
                        answers += x is not None
                        outcomes.append(x == int(arm == "gather"))
            total += len(outcomes)
            right += sum(outcomes)
            complete += all(outcomes)
        summary[m] = {
            "eligible": total,
            "answered": answers,
            "correct": right,
            "all_repeats": complete,
        }
    record_json(a.out / "summary.json", {"garments": len(rows), "methods": summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "upstream",
        "references",
        "candidates",
        "images",
        "out",
        "body",
        "native-mesh",
        "native-pattern",
    ):
        p.add_argument("--" + key, type=Path, required=key == "upstream")
    p.add_argument("--mapped-stitches", action="store_true")
    run(p.parse_args())
