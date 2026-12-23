"""Prove which complete command lists are reachable inside each S84 bank."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import bank_capacity as test
from experiments.structure import grade_ring_cross as prior
from sewable.gen.stitch_program import compact

src = test.reader
base = src.base
cap = test.cap
STUDY = src.STUDY + "_grade"
PRED = "cdc67538e322ef2d641e397c48efbc40030dd630dffa2316f53f0cbf737438a9"
PRIOR = "51db1c0dddfc3f6cac91efdca275322615f8e07e53ce954f9a046c5aa1e5ac31"
RULES = src.source.RULES
ARMS = (*RULES, "union")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "search": digest(Path(test.__file__)),
        "reader": src.protocol(features, paired),
        "prior": prior.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def combine(values):
    v = list(values)
    return 1 if 1 in v else -1 if -1 in v else 0


def bounds(c, arm, z):
    v = [c["scores"][m] for m in src.source.ARMS if m.split("_")[0] == arm]
    if any(r["support"] != z["shape"] for r in v):
        raise ValueError("S84 support drift")
    for k, m in (("exact", "shape"), ("direction", "direction"), ("amount", "fixed")):
        if z[m] == 0 and any(r["four_" + k] for r in v):
            raise ValueError("Lost a known solution")
        for prefix in ("first", "four"):
            z[prefix + "_" + k] = max(r[prefix + "_" + k] for r in v)


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    panels = ar(
        root,
        src.source.source.STUDY,
        src.source.source.protocol(features, paired),
        src.source.PRED,
    )
    grades = ar(root, prior.STUDY, prior.protocol(features, paired, refs), PRIOR)
    bank, values = test.catalog(paired)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, panels, grades
        a, b, c = [checked(*v, i) for v in archives]
        if [a["input"], panels[1][f]] != c["input"][:2]:
            raise ValueError("Archive mismatch")
        choices = src.unpack(a["entries"], bank)
        opts = {int(j): (p, tuple(map(tuple, v))) for j, (p, v) in b["panels"].items()}
        r = truth[i - 1]
        gold = annotated(
            cap.old.structure(json.loads(r["geometry_text"])),
            truth=cap.old.expected(*cap.old.reference(r)),
        )
        scores = {}
        proofs = {}
        for arm in RULES:
            kept = prior.prev.pool(b, arm, opts)
            scores[arm], proofs[arm] = test.audit(
                gold, cap.index(kept, False), choices, values
            )
            bounds(c, arm, scores[arm])
        scores["union"] = {
            k: combine(scores[m][k] for m in RULES) for k in scores["old"]
        }
        test.check(scores["union"])
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "proofs": proofs,
            **{k: c[k] for k in ("group", "novel", "unseen")},
        }


def categories(v):
    if any(v[m] < 0 for m in test.LEVEL):
        return "unresolved"
    if not v["shape"]:
        return "no_shape"
    if v["fixed"]:
        return "reachable"
    if v["values"] and v["medians"]:
        return "either"
    if v["values"]:
        return "amount_only"
    if v["medians"]:
        return "role_only"
    if v["both"]:
        return "joint"
    return "outside"


def tables(result):
    out = []
    attribution = []
    pairs = []
    for tag, n in prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        for m in ARMS:
            v = [r["scores"][m] for r in part]
            h = {"subset": tag, "method": m, "n": n}
            out.append(
                {
                    **h,
                    **{k: sum(x[k] == 1 for x in v) for k in v[0]},
                    "unknown": sum(any(j < 0 for j in x.values()) for x in v),
                }
            )
            attribution.append(
                {
                    **h,
                    **{
                        k: sum(categories(x) == k for x in v)
                        for k in (
                            "no_shape",
                            "reachable",
                            "amount_only",
                            "role_only",
                            "either",
                            "joint",
                            "outside",
                            "unresolved",
                        )
                    },
                }
            )
        if (
            tuple(
                out[-1][k]
                for k in ("shape", "first_exact", "first_direction", "first_amount")
            )
            != {
                "all": (362, 212, 150, 80),
                "unseen": (46, 8, 4, 1),
                "novel": (16, 3, 2, 0),
            }[tag]
        ):
            raise ValueError("First choices changed")
        v = [r["scores"]["union"] for r in part]
        for x, y in (
            ("fixed", "first_amount"),
            ("values", "fixed"),
            ("medians", "fixed"),
            ("both", "fixed"),
            ("values", "medians"),
        ):
            low = np.array([int(t[x] == 1) - int(t[y] != 0) for t in v])
            high = np.array([int(t[x] != 0) - int(t[y] == 1) for t in v])
            ci = cluster([r["group"] for r in part], np.stack([low, high], axis=1))
            pairs.append(
                {
                    "subset": tag,
                    "method": x,
                    "control": y,
                    "n": n,
                    "gain": int(sum(low > 0)),
                    "loss": int(sum(high < 0)),
                    "unknown": int(sum(low != high)),
                    "groups": ci[0]["groups"],
                    "lo_ppm": ci[0]["lo_ppm"],
                    "hi_ppm": ci[1]["hi_ppm"],
                }
            )
    return {
        "bank_capacity.csv": out,
        "bank_capacity_attribution.csv": attribution,
        "bank_capacity_pairs.csv": pairs,
    }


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
