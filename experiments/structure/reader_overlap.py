"""Measure reader ceilings and co-occurring type errors without re-prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import grade_role_tree as src
from sewable.gen.stitch_program import compact

base = src.base
STUDY = src.STUDY + "_overlap"
SPEC = Path("docs/reader-overlap.md")
PRIOR = "5b2d1406531c9ddec42d12195f3143a774f083a3e2467ff3b8c0186dbfb5b4d4"
METHODS = ("direct", "pooled", "type", "tree", "three")
FIELDS = src.FIELDS


def protocol():
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": digest(Path(src.__file__)),
        "receipt": PRIOR,
    }


def analyze(a):
    scores = {}
    for p in src.SETS:
        v = a["scores"][p]
        scores[p] = {m: {k: v[m][k] for k in FIELDS} for m in ("direct", "tree")}
        scores[p]["list"] = {k: max(v[m][k] for m in METHODS) for k in FIELDS}
    supplied = scores["supplied"]
    for m in METHODS:
        level = min(a["proofs"][m], default=4)
        if any(
            a["scores"]["supplied"][m][k] != int(level >= j)
            for j, k in enumerate(FIELDS, 2)
        ):
            raise ValueError("Wrong identity")
    seams = [max(z) for z in zip(*(a["proofs"][m] for m in METHODS), strict=True)]
    supplied["seam"] = {
        k: int(min(seams, default=4) >= j) for j, k in enumerate(FIELDS, 2)
    }
    if any(supplied["seam"][k] < supplied["list"][k] for k in FIELDS):
        raise ValueError("Broken upper bound")
    masks = {}
    stats = {}
    for m in ("direct", "tree"):
        counts = a["counts"][m]
        wrong = {k: z["seams"] - z[k] for k, z in counts.items()}
        num = sum(wrong.values())
        if num != a["proofs"][m].count(1):
            raise ValueError("Wrong confusion counts")
        mask = sum(1 << i for i, k in enumerate(src.old.KINDS) if wrong[k])
        masks[m] = mask
        flip = counts["ease"]["gather"]
        if flip > wrong["ease"]:
            raise ValueError("Excess flips")
        stats[m] = {
            "fail": int(num > 0),
            "multi_class": int(mask.bit_count() > 1),
            "flip": int(flip > 0),
            "sole_flip": int(flip > 0 and num == flip),
            "flip_and_false_slack": int(flip > 0 and wrong["seam_equal"] > 0),
            "missed_by_all": int(num > 0 and not supplied["seam"]["kind"]),
        }
    return {"scores": scores, "masks": masks, "stats": stats, "best": seams}


def rows(root, ids):
    folder = root / src.STUDY
    path = folder / "all/done.json"
    if (
        digest(path) != PRIOR
        or read(path)["source"] != digest(folder / "protocol.json")
        or read(folder / "protocol.json")["code"] != digest(Path(src.__file__))
    ):
        raise ValueError("S96 drift")
    files = read(path)["files"]
    for i in ids:
        a = checked(folder, files, i)
        yield {
            "rank": i,
            "input": files[f"case_{i:03d}.json"],
            **analyze(a),
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def tables(result):
    out = []
    errors = []
    pairs = []
    for tag, n in src.old.prior.upper.earlier.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        head = {"subset": tag, "n": n}
        for m in ("direct", "tree"):
            v = [r["stats"][m] for r in part]
            errors.append(
                {
                    **head,
                    "method": m,
                    **{k: sum(z[k] for z in v) for k in v[0]},
                    **{
                        f"mask{j}": sum(r["masks"][m] == j for r in part)
                        for j in range(8)
                    },
                }
            )
        for p in src.SETS:
            methods = part[0]["scores"][p]
            for m in methods:
                out.append(
                    {
                        **head,
                        "layout": p,
                        "method": m,
                        **{k: sum(r["scores"][p][m][k] for r in part) for k in FIELDS},
                    }
                )
            tests = [
                (m, c, k)
                for m in methods
                if m in ("list", "seam")
                for c in ("direct", "tree", "list")
                if m != c
                for k in FIELDS
            ]
            diff = np.array(
                [
                    [r["scores"][p][m][k] - r["scores"][p][c][k] for m, c, k in tests]
                    for r in part
                ]
            )
            if np.any(diff < 0):
                raise ValueError("Negative oracle gain")
            ci = cluster([r["group"] for r in part], diff)
            for (m, c, k), x, z in zip(tests, diff.T, ci, strict=True):
                pairs.append(
                    {
                        **head,
                        "layout": p,
                        "method": m,
                        "control": c,
                        "metric": k,
                        "gain": int(sum(x > 0)),
                        **z,
                    }
                )
    return {
        "reader_overlap.csv": out,
        "reader_overlap_errors.csv": errors,
        "reader_overlap_pairs.csv": pairs,
    }


def run(root, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol()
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
    for i, r in zip(ids, rows(root, ids), strict=True):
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
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
