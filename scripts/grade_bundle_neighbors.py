"""Audit blind operation selection on geometric correspondences and signed maps."""

import argparse
import json
from pathlib import Path

from bundle_neighbors import ARMS
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from marginal_draw import seal
from ordered_maps import bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected, score
from score_stitch_program import reference
from seam_fragments import signature
from signed_lengths import signed
from stitch_topology import structure
from verify_typed_transfer import CONTROL

from sewable.gen.stitch_program import expand

FILES = {
    "bundle_neighbors": "bundle_neighbors",
    "signed_amounts": "signed_amounts",
    "draw": "draw_conditional_links",
    "neutral_grade": "grade_neutral_joint",
    "signed_options": "signed_options",
}
AMOUNTS = "7db7a0a9c786ca03b10c6f646caedeabb5e943c9181a0c6cbecf622250b12a78"
PRED = "afbfbfeea8e39dca7aa0432f39cacc393c1fad383f5219b93950a1881213dc2e"


def local(mapping, truth, ops):
    whole = [True] * 3
    for op in ops:
        a, b = map(tuple, op[1:3])
        if a not in mapping:
            continue
        kind, donor, v, length = truth[pair(mapping[a], mapping[b])]
        target = a if mapping[a] == donor else b
        ok = agreement(kind, v, length, op, target)
        for j, k in enumerate(("kind", "side", "three")):
            whole[j] &= bool(ok.get(k))
    return whole


def evaluate(b, a, d, n, s, ref):
    obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
    trace = n["proof"]["initial"]["correspondence"]
    truth = expected(*reference(ref))
    targets = structure(json.loads(ref["geometry_text"]))
    parts = signed(structure(obj), targets) if "exact" in s["tags"] else None
    v = {}
    for k in ARMS:
        rules = b["rules"][k]
        ops = expand(obj, rules)
        z = score(truth, obj["stitches"], ops, trace)["all"]
        if (
            z["match"] != n["scores"]["raw"]["matched"]
            or z["complete"] != n["scores"]["raw"]["complete"]
        ):
            raise ValueError("Changed correspondence")
        out = {
            "changed": int(rules != b["rules"]["typed"]),
            "matched": z["match"],
            "family_hits": z["kind"],
            "side_hits": z["side"],
            "hits": z["three"],
            "complete": z["complete"],
            "family": int(z["complete"] and z["match"] == z["kind"]),
            "direction": z["full_side"],
            "program": z["full_rule"],
        }
        if parts:
            q = bounds(parts, lambda m, ops=ops: local(m, truth, ops))
            for j, t in enumerate(("family", "direction", "program")):
                out["signed_" + t] = q[j][0]
            m = s["metrics"]
            if k in ("typed", "fixed") and (
                out["signed_family"] != m["typed_kind"]
                or out["signed_direction"] != m["typed_side"]
            ):
                raise ValueError("Changed types")
            if k == "typed" and out["signed_program"] != m["typed_three"]:
                raise ValueError("Changed requests")
            ceiling = a["values"][
                "typed_independent" if k in ("typed", "fixed") else "any_independent"
            ]
            if out["signed_program"] > ceiling:
                raise ValueError("Exceeded catalog")
        v[k] = out
    if any(
        v["fixed"][j] != v["typed"][j]
        for j in ("family_hits", "side_hits", "family", "direction")
    ):
        raise ValueError("Fixed labels differ")
    return v


def decision(official, focus):
    execute = int(official["joint"] > max(official[k] for k in ARMS if k != "joint"))
    return {
        "execute": execute,
        "recovered": focus,
        "next": "project" if execute else "construct" if focus >= 3 else "stop",
    }


def tables(rows):
    raw = []
    for s, n in (("all", 500), ("exact", 177), ("miss", 49), ("type_fail", 21)):
        g = [r["scores"] for r in rows if s == "all" or s in r["tags"]]
        if len(g) != n:
            raise ValueError("Wrong subset")
        for name in ARMS:
            fields = (
                (
                    "changed",
                    "matched",
                    "family_hits",
                    "side_hits",
                    "hits",
                    "complete",
                    "family",
                    "direction",
                    "program",
                )
                if s == "all"
                else ("changed", "signed_family", "signed_direction", "signed_program")
            )
            record = {f: sum(z[name][f] for z in g) for f in fields}
            delta = [z[name][fields[-1]] - z["typed"][fields[-1]] for z in g]
            if s == "all":
                if name == "typed" and [
                    record[k] for k in ("program", "matched", "hits", "complete")
                ] != [94, 10138, 8594, 181]:
                    raise ValueError("Wrong control")
            else:
                record = {k.removeprefix("signed_"): v for k, v in record.items()}
                if name == "typed" and s == "exact" and record["program"] != 70:
                    raise ValueError("Wrong structural control")
            raw.append(
                {
                    "support": s,
                    "arm": name,
                    "n": n,
                    **record,
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
    official = {r["arm"]: r["program"] for r in raw[:4]}
    focus = next(
        r["program"] for r in raw if r["support"] == "type_fail" and r["arm"] == "joint"
    )
    return {
        "bundle_neighbor_geometric.csv": raw[:4],
        "bundle_neighbor_signed.csv": raw[4:],
        "bundle_neighbor_decision.csv": [decision(official, focus)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    neutral = src["neutral_grade"][0]
    if not (
        h["bundle_neighbors"] == PRED
        and h["signed_amounts"] == AMOUNTS
        and h["neutral_grade"] == CONTROL
        and neutral["paired"] == digest(paired / "paired.json")
        and neutral["refs"] == digest(refs)
        and src["bundle_neighbors"][0]["plan"]
        == digest(Path("docs/bundle-neighbors.md"))
        and src["signed_amounts"][0]["sources"]["signed_options"] == h["signed_options"]
        and src["bundle_neighbors"][0]["sources"]["draw"] == h["draw"]
    ):
        raise ValueError("Different sources")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": src["bundle_neighbors"][0]["plan"],
        "helpers": {
            **src["bundle_neighbors"][0]["helpers"],
            **src["signed_amounts"][0]["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "verify_typed_transfer",
                    "score_rule_recovery",
                    "signed_lengths",
                    "ordered_maps",
                )
            ),
        },
    }
    out = root / "bundle_neighbor_grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed scores")
        print("Verified image neighbors")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        b, a, d, n, s = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            a["input"]["signed_options"] == sig["signed_options"]
            and b["input"]["draw"] == sig["draw"] == n["input"]["draw"]
            and b["input"]["typed_draw"] == s["input"]["typed_draw"]
            and s["tags"] == a["tags"]
        ):
            raise ValueError("Wrong design")
        rows.append(
            {
                "rank": i,
                "input": sig,
                "tags": s["tags"],
                "scores": evaluate(b, a, d, n, s, truth[i - 1]),
            }
        )
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["bundle_neighbor_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
