"""Separate use of new options from cases where the two parents provably cannot match."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_silent_caption import STRATA
from grade_typed_links import METRICS
from marginal_draw import seal
from plan_caption_blocks import BASE
from plan_conditional_links import PILOT, private
from plan_paired_menus import METHODS, SPEC
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

HISTORY = "c35f18c2ab79bed05c7f86085930da8deafee42fff24f91f14cc849c58082743"
CONTROLS = ("joint", "caption", "restricted", "silentopen")
ALL = ("joint", "caption", *METHODS)


def access(j, c, r, o, proof, outside):
    both_miss = not (j or c)
    if both_miss != (proof is not None):
        raise ValueError("Missing reference search")
    impossible = both_miss and not (proof["found"] or proof["unresolved"])
    if impossible and (r or (o and not outside)):
        raise ValueError("Impossible recovery")
    return {
        "outside": int(outside > 0),
        "new_choices": outside,
        "parent_miss": int(both_miss),
        "recoverable": int(both_miss and proof["found"]),
        "restricted_new": int(both_miss and r),
        "open_new": int(both_miss and o),
        "necessary": int(impossible and o),
        "outside_hits": int(outside and o),
        "lost": int(r and not o),
        "gained": int(o and not r),
    }


def evaluate(src, row, old, ref):
    t = structure(json.loads(ref["geometry_text"]))
    pred = row["plans"]
    if not src["available"] and pred["open"] != pred["silentopen"]:
        raise ValueError("Changed on empty text")
    scores = {}
    for k in ALL:
        plan = pred[k] if k in METHODS else src["plans"][k]
        v = tally(plan, t, src["plans"]["joint"]["actions"])
        if k not in METHODS and any(v[m] != old["scores"][k][m] for m in METRICS):
            raise ValueError("Wrong reference")
        scores[k] = {m: v[m] for m in METRICS}
    data = access(
        *(scores[k]["incidence"] for k in ("joint", "caption", "restricted", "open")),
        old["proof"],
        row["outside"],
    )
    data["limit"] = pred["restricted"]["limited"]
    data["changed"] = int(pred["open"].get("actions") != pred["restricted"]["actions"])
    return dict(
        scores=scores, data=data, **{k: old[k] for k in ("available", "tag", "group")}
    )


def decision(s, a):
    def diff(k, g="all", m="incidence"):
        return s[g, "open"][m] - s[g, k][m]

    v = {k: diff(k) for k in CONTROLS}
    v.update(
        exact=diff("joint", m="exact"),
        boundary=diff("joint", "boundary"),
        novel=diff("joint", "novel"),
    )
    if a["gained"] - a["lost"] != v["restricted"]:
        raise ValueError("Wrong pairs")
    ok = (
        min(v["joint"], v["caption"]) >= 5
        and min(v["restricted"], v["silentopen"]) > 0
        and min(v["exact"], v["boundary"], v["novel"]) >= 0
    )
    return dict(
        **v, draw=int(ok), support=int(v["restricted"] > 0 and a["necessary"] > 0)
    )


def tables(rows):
    totals = {}
    access_rows = []
    pairs = []
    for tag, n in STRATA.items():
        subset = [r for r in rows if tag == "all" or r["tag"] == tag]
        if len(subset) != n:
            raise ValueError("Changed split")
        for described in (False, True):
            g = [r for r in subset if r["available"] or not described]
            label = tag + ("_text" if described else "")
            info = {"support": label, "n": len(g)}
            access_rows.append(
                {**info, **{m: sum(r["data"][m] for r in g) for m in g[0]["data"]}}
            )
            for k in ALL:
                totals[label, k] = {
                    **info,
                    "method": k,
                    **{m: sum(r["scores"][k][m] for r in g) for m in METRICS},
                }
            cols = [(k, m) for k in CONTROLS for m in ("incidence", "exact")]
            z = np.array(
                [
                    [r["scores"]["open"][m] - r["scores"][k][m] for k, m in cols]
                    for r in g
                ]
            )
            for (k, m), v, (d, l, h), c in zip(
                cols, z.T, interval(z), cluster([r["group"] for r in g], z), strict=True
            ):
                if d != c["delta_ppm"]:
                    raise ValueError("Estimator mismatch")
                pairs.append(
                    dict(
                        **info,
                        control=k,
                        metric=m,
                        gain=int((v > 0).sum()),
                        loss=int((v < 0).sum()),
                        delta_ppm=int(d),
                        lo_ppm=int(l),
                        hi_ppm=int(h),
                        groups=c["groups"],
                        graph_lo=c["lo_ppm"],
                        graph_hi=c["hi_ppm"],
                    )
                )
    return {
        "menus_scores.csv": list(totals.values()),
        "menus_access.csv": access_rows,
        "menus_pairs.csv": pairs,
        "menus_decision.csv": [decision(totals, access_rows[0])],
    }


def run(root, paired, refs, first, published):
    private(root)
    p = root / "silent_plans"
    q = root / "paired_menus"
    b = root / "caption_blocks_grade"
    out = root / "paired_menus_grade"
    _, f = inputs(p, "all", "plan_silent_caption")
    a, g = inputs(q, "all", "plan_paired_menus")
    m, h = inputs(b, "all", "grade_caption_blocks")
    if not (
        digest(p / "all/done.json") == a["sources"][0] == BASE
        and digest(b / "all/done.json") == HISTORY
        and a["spec"] == digest(SPEC)
        and a["paired"] == digest(paired / "paired.json")
        and m["refs"] == digest(refs)
    ):
        raise ValueError("Stale parent")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **a["helpers"],
            **signature(
                ("plan_paired_menus", "grade_caption_blocks", "grade_silent_caption")
            ),
        },
        "plans": digest(q / "all/done.json"),
        "control": HISTORY,
        "refs": digest(refs),
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Changed study")
    rows = []
    truth = cohort(paired, refs)
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        src, pred, old = checked(p, f, i), checked(q, g, i), checked(b, h, i)
        if not pred["input"][0] == f[name] == old["input"][0]:
            raise ValueError("Mismatched case")
        r = dict(
            rank=i,
            input=[f[name], g[name], h[name]],
            **evaluate(src, pred, old, truth[i - 1]),
        )
        if published and checked(out, idx, i) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed evidence")
        rows.append(r)
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed publication")
    else:
        seal(out, meta, rows, first, t)
    for k in t:
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
