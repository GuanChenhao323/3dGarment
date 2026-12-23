"""Audit complementarity of independently generated and solved image proposals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from stitch_topology import contour_key, structure

from experiments.structure import evaluate_walk as base
from experiments.structure import predict_generator_fallback as src

STUDY = "grade_generator_fallback"
SPEC = src.SPEC
VECTOR = "23650403c9c420d906295e387e6b48cd64ef64c89913c9128e29aac99dbe11db"
ATTACH = "bf1d87731082e49d4f4c5597a2faa7de6306639adad1ebdbe95aba31ac940c38"
DIRECT = "dd93ce05d4bb731802c860f1f2d99e24201ead1b08198b071bb43750bfd6a57a"
METRICS = ("complete", "t2", "verified", "joint", "t1_fail", "iou_ppm", "f1_ppm")
EXTRA = ("generation_rejected", "relation_rejected", "solver_failed")
METHODS = {
    "vector": ("vector", None, None),
    **{k: (k, None, None) for k in src.DIRECT},
    **{m + "_" + k: (k, m, k) for k in src.DIRECT for m in ("both", "cut")},
    "program_on_lookup": ("program", "both", "lookup"),
    "lookup_on_program": ("lookup", "both", "program"),
}


def arm(v, screen):
    rejected = sum(v[k] for k in EXTRA)
    if rejected != int(screen is None):
        raise ValueError("Different rejections")
    if screen is not None and (
        v["own"] != int(screen["bad"] == 0)
        or [screen[k] for k in ("cut", "bad", "count")]
        != [v[k] for k in ("t1_fail", "own_bad", "n_pred")]
    ):
        raise ValueError("Different self-check")
    if v["joint"] != v["own"] * v["full_rule"] * v["verified"] or v["verified"] > v[
        "complete"
    ] * v["t2"] * (1 - v["t1_fail"]):
        raise ValueError("Invalid verification")
    return {k: v[k] for k in (*METRICS, *EXTRA)}


def join(raw, g, a, d, ref, g_hash):
    if (
        raw["input"] != [a["input"]["draw"], a["input"]["joint_ease"], d["input"]]
        or a["input"]["garments"] != g_hash
        or g["tags"] != a["tags"]
        or g["input"][0] != raw["input"][0]
    ):
        raise ValueError("Changed inputs")
    checks = raw["checks"]
    if src.select(checks) != raw["choices"]:
        raise ValueError("Changed selector")
    v = g["scores"]["joint"]
    t = a["scores"]["interval"]
    if any(t[k] != v[k] for k in ("verified", "matched", "complete", "valid")):
        raise ValueError("Changed attachment")
    z = {**v, **t, "own": t["self_pass"], "n_pred": v["requests"], "own_bad": t["bad"]}
    scores = {"vector": arm(z, checks["vector"])}
    for k, (model, policy) in src.DIRECT.items():
        scores[k] = arm(d["results"][model + "_" + policy], checks[k])
    topology = structure(json.loads(ref["geometry_text"]))
    key = hashlib.sha256(repr(contour_key(*topology)).encode()).hexdigest()
    return {
        "scores": scores,
        "choices": raw["choices"],
        "unseen": int("unseen" in g["tags"]),
        "graph": key,
    }


def cell(r, name):
    k, m, choice = METHODS[name]
    take = int(k != "vector") if m is None else r["choices"][m][choice]
    return {"direct": take, **r["scores"][k if take else "vector"]}


def opportunity(seq, k):
    z = [(r["scores"]["vector"], r["scores"][k], r["choices"]["both"][k]) for r in seq]

    def first(a):
        if not a["complete"]:
            return "incomplete"
        if a["t1_fail"]:
            return "cuts"
        return "other"

    extra = [(first(a), use) for a, b, use in z if not a["verified"] and b["verified"]]
    return {
        "alternative": k,
        "n": len(seq),
        "extra": len(extra),
        "taken": sum(use for key, use in extra),
        "missed": sum(1 - use for key, use in extra),
        **{
            x: sum(key == x for key, use in extra)
            for x in ("incomplete", "cuts", "other")
        },
        **{
            s + "_union": sum(max(a[s], b[s]) for a, b, _ in z)
            for s in ("complete", "t2", "verified", "joint")
        },
    }


def contrasts(rows):
    pairs = [
        (m, "vector")
        for m, v in METHODS.items()
        if v[1] and m.startswith(("both_", "cut_"))
    ] + [
        ("both_program", "both_lookup"),
        ("cut_program", "cut_lookup"),
        ("both_program", "lookup_on_program"),
        ("program_on_lookup", "both_lookup"),
        ("both_program", "program_on_lookup"),
        ("lookup_on_program", "both_lookup"),
    ]
    diff = np.array(
        [
            [[cell(r, k)[f] - cell(r, c)[f] for f in METRICS] for k, c in pairs]
            for r in rows
        ]
    )
    scaled = diff * np.array([1 if f.endswith("_ppm") else 1000000 for f in METRICS])
    for unit in ("rank", "graph"):
        tags, idx = np.unique([r[unit] for r in rows], return_inverse=True)
        n = len(tags)
        weights = (
            np.random.default_rng(1212)
            .multinomial(n, np.full(n, 1 / n), size=10000)
            .astype(float)
        )
        totals = np.zeros((n, *scaled.shape[1:]))
        np.add.at(totals, idx, scaled)
        values = (weights @ totals.reshape(n, -1)) / (weights @ np.bincount(idx))[
            :, None
        ]
        lo, hi = np.quantile(values, [0.025, 0.975], axis=0).reshape(
            2, *scaled.shape[1:]
        )
        for j, (k, c) in enumerate(pairs):
            for l, f in enumerate(METRICS):
                v = diff[:, j, l]
                yield {
                    "strategy": k,
                    "control": c,
                    "metric": f,
                    "unit": unit,
                    "groups": n,
                    "up": int(sum(v > 0)),
                    "down": int(sum(v < 0)),
                    "ppm": round(scaled[:, j, l].mean()),
                    "lo": round(lo[j, l]),
                    "hi": round(hi[j, l]),
                }


def tables(rows):
    totals = []
    room = []
    for label, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        for m in METHODS:
            data = [cell(r, m) for r in seq]
            scores = {
                k: round(np.mean([v[k] for v in data]))
                if k.endswith("_ppm")
                else sum(v[k] for v in data)
                for k in data[0]
            }
            totals.append({"subset": label, "strategy": m, "n": len(seq), **scores})
        for k in src.DIRECT:
            room.append({"subset": label, **opportunity(seq, k)})
    if len({r["graph"] for r in rows}) != 325 or len(seq) != 111:
        raise ValueError("Wrong cohort")
    if [v["verified"] for v in totals[:4]] != [115, 76, 76, 73] or [
        v["joint"] for v in totals[:4]
    ] != [91, 63, 64, 58]:
        raise ValueError("Different baselines")
    return {
        "generator_fallback.csv": totals,
        "generator_fallback_pairs.csv": list(contrasts(rows)),
        "generator_room.csv": room,
    }


PRED = "c48b69917035558f710528a0cf0affdd8abddd03b7548e549643d5dd5ca4bf54"


def run(root, validation, grade, paired, refs, published):
    private(root)
    sources = (
        (root / src.STUDY, PRED),
        (root / "garments", VECTOR),
        (root / "audit_ease", ATTACH),
        (grade, DIRECT),
    )
    archives = [(d, src.orig.bind(d, h)) for d, h in sources]
    if read(root / src.STUDY / "protocol.json")["spec"] != digest(SPEC):
        raise ValueError("Changed plan")
    if (
        digest(paired / "geometry.val.jsonl") != src.IMAGES
        or digest(validation.parent / "paired" / "geometry.val.jsonl") != src.IMAGES
        or read(root / "garments" / "protocol.json")["paired"]
        != digest(paired / "paired.json")
    ):
        raise ValueError("Wrong images")
    if any(read(d / "protocol.json")["refs"] != digest(refs) for d, h in sources[1:]):
        raise ValueError("Wrong targets")
    targets = cohort(paired, refs)
    cases, _, seal = src.answers(validation.parent / "paired", validation, False)
    if seal != src.orig.DEVELOPMENT or any(
        case[k] != ref[k]
        for case, ref in zip(cases, targets, strict=True)
        for k in ("images", "design_id", "garment_id")
    ):
        raise ValueError("Wrong validation order")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": [h for d, h in sources],
        "predictor": digest(Path(src.__file__)),
        "refs": digest(refs),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            payload = join(
                *[checked(d, ff, i) for d, ff in archives],
                targets[i - 1],
                archives[1][1][f.name],
            )
            obj = {"rank": i, "source": digest(out / "protocol.json"), **payload}
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Changed grade")
            files[f.name] = digest(f)
            rows.append(obj)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "validation", "grade", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
