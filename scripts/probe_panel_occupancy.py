"""Identify what information in the panel masks explains conditional graph recovery."""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np
from audit_crossing_support import CHECK, STATES, reference, solve
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from factor_crossings import SOURCE, menu, vectors
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from scipy.sparse import csc_matrix, vstack
from score_coupled_images import cohort
from seam_fragments import signature

MODES = ("presence", "size", "degree", "counts", "mask")
PREVIOUS = "4715c8e079ba9050265d1cb05a82f3724f28d8c8818ff7792543915c68a8a7d9"


def label(mask, mode):
    if not mask:
        raise ValueError("Missing panel")
    return {
        "presence": 1,
        "size": len(mask),
        "degree": sum(mask),
        "counts": (len(mask), sum(mask)),
        "mask": mask,
    }[mode]


def intervention(d, v, z, mode):
    ranks = []
    banned = np.zeros(len(z))
    slots = {k for k in v if len(k) == 1}
    for key in sorted(slots):
        want = label(v[key], mode)
        if key not in d.keys:
            ranks.append(0)
            continue
        i = d.keys.index(key)
        masses = {}
        for j, x in enumerate(d.vocab[i][1:], int(d.offsets[i]) + 1):
            group = label(x, mode)
            masses[group] = np.logaddexp(masses.get(group, -np.inf), z[j])
            if group != want:
                banned[j] = 1
        ranks.append(
            1 + sum(int(w > masses[want]) for w in masses.values())
            if want in masses
            else 0
        )
    if not ranks:
        raise ValueError("No present slots")
    if not all(ranks):
        return None, ranks
    model = copy(d)
    model.A = vstack([d.A, csc_matrix(banned[None, :])], format="csc")
    model.lo = np.r_[d.lo, 0.0]
    model.hi = np.r_[d.hi, 0.0]
    return model, ranks


def probe(d, z, target, v, prior):
    out = {}
    costs = d.costs(z)
    for mode in MODES:
        model, ranks = intervention(d, v, z, mode)
        if mode in ("mask", "presence"):
            r = solve(d, costs, v, mode, target)
            if r != prior[mode]:
                raise ValueError("Changed control")
        elif model is None:
            r = {"state": "missing", **dict.fromkeys(CHECK, 0)}
        else:
            r = solve(model, costs, v, "presence", target)
        if r["state"] == "ok":
            picks = r["plan"]["picks"]
            for k, x in v.items():
                if len(k) == 1:
                    i = d.keys.index(k)
                    if label(d.vocab[i][picks[i]], mode) != label(x, mode):
                        raise ValueError("Wrong panel class")
        if (r["state"] == "missing") != (0 in ranks):
            raise ValueError("Inconsistent local support")
        out[mode] = {**r, "ranks": ranks}
    return out


def tables(rows):
    seq = [r["results"] for r in rows if r["novel"]]
    if len(seq) != 42:
        raise ValueError("Wrong support")
    counts = []
    pairs = []
    for mode in MODES:
        group = [r[mode] for r in seq]
        counts.append(
            {
                "method": mode,
                "n": len(seq),
                **{k: sum(t["state"] == k for t in group) for k in STATES},
                **{k: sum(t[k] for t in group) for k in CHECK},
                "first": sum(all(j == 1 for j in t["ranks"]) for t in group),
                "four": sum(all(1 <= j <= 4 for j in t["ranks"]) for t in group),
            }
        )
        for other in MODES[: MODES.index(mode)]:
            for metric in ("incidence", "exact"):
                diff = [r[mode][metric] - r[other][metric] for r in seq]
                pairs.append(
                    {
                        "method": mode,
                        "control": other,
                        "metric": metric,
                        "gain": diff.count(1),
                        "loss": diff.count(-1),
                        "net": sum(diff),
                    }
                )
    return {"panel_occupancy_counts.csv": counts, "panel_occupancy_pairs.csv": pairs}


def run(root, paired, refs, first, published):
    private(root)
    dst = root / "panel_occupancy"
    src = root / "crossing_support"
    pred = root / "swap_plans"
    a, ix = inputs(src, "all", "audit_crossing_support")
    b, ff = inputs(pred, "all", "decode_interface_swaps")
    c, gi = inputs(root / "crossing_grade", "all", "grade_crossing_factors")
    if (
        digest(src / "all/done.json") != PREVIOUS
        or a["grade"] != digest(root / "crossing_grade/all/done.json")
        or c["refs"] != digest(refs)
        or c["sources"][1] != SOURCE
        or digest(pred / "all/done.json") != SOURCE
        or b["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {**a["helpers"], **signature(("audit_crossing_support",))},
        "prior": PREVIOUS,
        "spec": digest(Path("docs/panel-occupancy.md")),
    }
    if published:
        old, files = inputs(dst, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Changed probe")
    truth = cohort(paired, refs)
    small, d, factors = menu(root)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        prior = checked(src, ix, i)
        r = {"rank": i, "input": ix[name], "novel": "novel" in prior["tags"]}
        if i in PILOT or r["novel"]:
            if (
                prior["input"] != gi[name]
                or checked(root / "crossing_grade", gi, i)["input"][1] != ff[name]
            ):
                raise ValueError("Wrong image")
            raw = checked(pred, ff, i)
            z = vectors(small, factors, np.array(raw["logits"]["vertical"], float))[
                "open"
            ]
            t, v, _ = reference(json.loads(truth[i - 1]["geometry_text"]))
            r["results"] = probe(d, z, t, v, prior["results"])
        if published and checked(dst, files, i) != {
            **r,
            "source": digest(dst / "protocol.json"),
        }:
            raise ValueError("Changed witness")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for name, items in t.items():
            if (
                not render(items)
                == (dst / "all" / name).read_bytes()
                == (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed aggregate")
        print("Verified conditional panel classes")
        return
    seal(dst, stamp, rows, first, t)
    for k in t:
        print(k, digest(dst / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
