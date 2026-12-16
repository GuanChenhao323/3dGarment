"""Rematch drawings from the marginal supervision study and retain all failures."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_mask_degrees import assign
from draw_port_stream import checked
from grade_conditional_links import STRATA
from grade_simultaneous import FIELDS, self_check
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_mask_degrees import ARMS
from verify_conditional_links import KEYS, SELF, inspect

from sewable.gen.stitch_program import compact

PAIRS = (("degree", "weight"), ("degree", "joint"), ("weight", "joint"))
SOURCES = {
    "draw_degree": "draw_mask_degrees",
    "grade_degree": "grade_mask_degrees",
    "garments": "verify_conditional_links",
    "plans_degree": "plan_mask_degrees",
    "plans": "plan_conditional_links",
    "topology": "grade_conditional_links",
}


def tables(rows):
    scores = []
    pairs = []
    for tag, n in STRATA.items():
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Changed support")
        if not g:
            continue
        n = len(g)
        for k in ARMS:
            counts = {f: sum(r[k][f] for r in g) for f in FIELDS + SELF}
            for f in ("iou_ppm", "f1_ppm"):
                counts[f] = round(counts[f] / n)
            scores.append(dict(support=tag, method=k, n=n, **counts))
        weights = np.random.default_rng(1212).multinomial(
            n, np.full(n, 1 / n), size=10000
        )
        for a, b in PAIRS:
            delta = np.array(
                [[r[a][f] - r[b][f] for f in KEYS] for r in g], dtype=float
            )
            val = delta * np.array([1 if f.endswith("_ppm") else 1000000 for f in KEYS])
            ci = np.quantile(weights @ val / n, [0.025, 0.975], axis=0)
            for j, f in enumerate(KEYS):
                x = delta[:, j]
                pairs.append(
                    {
                        "support": tag,
                        "method": a,
                        "control": b,
                        "metric": f,
                        "n": n,
                        "higher": int(sum(x > 0)),
                        "lower": int(sum(x < 0)),
                        "same": int(sum(x == 0)),
                        "delta_ppm": round(val[:, j].mean()),
                        "lo_ppm": round(ci[0, j]),
                        "hi_ppm": round(ci[1, j]),
                    }
                )
    return {"scores.csv": scores, "pairs.csv": pairs}


def score(ref, d, t, b, earlier):
    scores = {}
    proofs = {}
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    for k in ARMS:
        owner = d["owners"][k]
        top = t["results"][k]
        if owner in b["scores"]:
            z = earlier["results"][owner]
            if any(v != top[f] for f, v in z.items() if f != "changed"):
                raise ValueError("Inconsistent reused graph")
            scores[k] = b["scores"][owner]
            proofs[k] = {"archive": owner}
        elif owner != k:
            if t["results"][owner] != top:
                raise ValueError("Incorrect plan reuse")
            scores[k] = scores[owner]
            proofs[k] = {"owner": owner}
        else:
            item = d["drawings"][k]
            entry = item["entries"]["separate"]
            z, proof = inspect(ref, target, truth, entry, top["exact"])
            audit = self_check(entry, item["free"], None)
            scores[k] = {**z, **{f: audit[f] for f in SELF}}
            proofs[k] = proof
    return scores, proofs


def run(paired, refs, root, first):
    private(root)
    meta = {}
    files = {}
    for k, s in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", s)
    if not (
        meta["garments"]["refs"] == meta["grade_degree"]["refs"] == digest(refs)
        and meta["draw_degree"]["paired"]
        == meta["garments"]["paired"]
        == digest(paired / "paired.json")
        and meta["draw_degree"]["plans"] == digest(root / "plans_degree/all/done.json")
        and not meta["garments"]["extra"]
    ):
        raise ValueError("Source mismatch")
    out = root / "garments_degree"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **{k: v for m in meta.values() for k, v in m["helpers"].items()},
                **signature(tuple(SOURCES.values())),
            },
            "modules": meta["garments"]["modules"],
            "refs": digest(refs),
            "paired": digest(paired / "paired.json"),
            "sources": {k: digest(root / k / "all/done.json") for k in SOURCES},
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "verify_mask_degrees")[1]
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d, t, b, p, q, earlier = [checked(root / k, files[k], i) for k in SOURCES]
        sig = {k: f[name] for k, f in files.items()}
        if not (
            d["input"] == [sig["plans_degree"], sig["plans"], b["input"][0]]
            and t["input"] == [sig["plans_degree"], sig["topology"]]
            and sig["topology"] == b["input"][1]
            and t["tags"] == b["tags"]
            and d["owners"] == assign(p["plans"], q["plans"])
        ):
            raise ValueError("Plans changed")
        scores, proof = score(truth[i - 1], d, t, b, earlier)
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": h,
                    "input": sig,
                    "tags": t["tags"],
                    "scores": scores,
                    "proof": proof,
                }
            )
        )
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Pilot mismatch")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 25 == 0:
            print("grade", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
