"""Localize exact cyclic contour loss on sealed S74 lists and S77 selections."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_contact_preference as prev
from sewable.gen.stitch_program import compact

base = prev.base
src = prev.src
g = prev.g
verify = prev.verify
STUDY = prev.STUDY + "_support"
GRADE = "7ef2a28098524285ac9dc66e8bee0387b39276120e847c4fe9c0fc7624bf21e7"
SPEC = Path("docs/shadow-contour-support.md")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "grade": GRADE,
        "prior": prev.protocol(features, paired, refs),
    }


def classify(keys, target, indices, chosen):
    retained = [keys[j] for j in indices]
    if len({k[0] for k in retained}) != len(retained) or {k[0] for k in keys} != {
        k[0] for k in retained
    }:
        raise ValueError("Not a partition")
    if not set(chosen.values()).issubset(indices):
        raise ValueError("Missing representative")
    old = keys[chosen["old"]]
    new = keys[chosen["local"]]
    a, b = old[0] == target[0], new[0] == target[0]
    p, q = old == target, new == target
    available = any(k[0] == target[0] for k in keys)
    exact = target in keys
    kept = target in retained
    if a and b and p != q:
        raise ValueError("Two correct representatives")
    return {
        "no_graph": int(not available),
        "wrong_boundary": int(available and not exact),
        "discarded": int(exact and not kept),
        "choice": int(kept and not q),
        "hit": int(q),
        "exact_available": int(exact),
        "retained": int(kept),
        "gain_graph": int(b and not a),
        "gain_exact": int(q and not p),
        "loss_graph": int(a and not b),
        "loss_exact": int(p and not q),
    }


def rows(features, root, paired, refs, ids):
    inputs = src.src.archive(
        root, src.src.STUDY, src.src.protocol(features, paired), src.DEV
    )
    rank = src.src.archive(
        root,
        src.STUDY,
        src.protocol(features, paired, prev.SHADOW, prev.FIT),
        prev.PRED,
    )
    grades = src.src.archive(
        root, prev.STUDY, prev.protocol(features, paired, refs), GRADE
    )
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        b, a, c = [checked(*v, i) for v in (inputs, rank, grades)]
        if c["input"][:2] != [rank[1][f], inputs[1][f]] or a["input"] != inputs[1][f]:
            raise ValueError("Source mismatch")
        cat = verify.Refined()
        t = cat.index(
            verify.selected.old.structure(json.loads(truth[i - 1]["geometry_text"]))
        )
        keys = [
            cat.index(verify.selected.layout.layout(row["plan"])) for row in b["items"]
        ]
        scores = classify(keys, t, a["ids"], a["chosen"])
        if (
            prev.grade(a["chosen"], dict(enumerate(keys)), t, c["role"]) != c["scores"]
            or c["available"] + scores["no_graph"] != 1
        ):
            raise ValueError("S77 drift")
        yield {
            "rank": i,
            "input": grades[1][f],
            "scores": scores,
            "novel": c["novel"],
            "unseen": c["unseen"],
        }


def tables(result):
    out = []
    for tag, n in g.TAGS.items():
        part = [r["scores"] for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong support")
        z = {k: sum(v[k] for v in part) for k in part[0]}
        if (
            sum(
                z[k]
                for k in ("no_graph", "wrong_boundary", "discarded", "choice", "hit")
            )
            != n
        ):
            raise ValueError("Not exhaustive")
        out.append({"support": tag, "n": n, **z})
    return {"shadow_contour_support.csv": out}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
