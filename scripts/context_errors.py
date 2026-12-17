"""Attribute the matched-request gain without refitting or reassigning any relation."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from context_kernel import ARMS
from draw_port_stream import checked
from grade_context_kernel import CONTROL, PRED
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from verify_context_kernel import BLIND

from sewable.gen.stitch_program import expand

FILES = {
    "context_kernel": "context_kernel",
    "context_grade": "grade_context_kernel",
    "draw": "draw_conditional_links",
    "neutral_grade": "grade_neutral_joint",
}
FAMILIES = ("seam_equal", "ease", "default", "nonmodal")
STATES = ("family", "side", "amount", "ok")


def label(kind, value):
    if kind != "gather":
        return kind
    return "default" if abs(value - 1.1) <= 1e-6 else "nonmodal"


def state(kind, value, length, op, direction):
    v = agreement(kind, value, length, op, direction)
    return next(
        (
            s
            for s, k in zip(STATES[:3], ("kind", "side", "three"), strict=True)
            if not v.get(k)
        ),
        "ok",
    )


def evaluate(b, g, d, n, ref):
    obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
    truth = expected(*reference(ref))
    trace = n["proof"]["initial"]["correspondence"]
    ops = {k: {pair(*v[1:3]): v for v in expand(obj, b["rules"][k])} for k in ARMS}
    result = []
    for (a, z, _), link in zip(obj["stitches"], trace, strict=True):
        if link["source"] == "unmatched":
            continue
        if link["source"] != "gt_match":
            raise ValueError("Untrusted map")
        l, r = link["gt"]
        kind, donor, value, length = truth[pair(l, r)]
        direction = tuple(a if tuple(l) == donor else z)
        key = pair(a, z)
        row = {"kind": label(kind, value)}
        for arm in ARMS:
            op = ops[arm][key]
            row[arm] = state(kind, value, length, op, direction)
            row[arm + "_pred"] = label(op[0], op[3] if len(op) > 3 else None)
        result.append(row)
    for arm in ARMS:
        counts = Counter(r[arm] for r in result)
        z = g["scores"][arm]
        if not (
            z["matched"] == len(result)
            and counts["ok"] == z["hits"]
            and z["side_hits"] == z["hits"] + counts["amount"]
            and z["family_hits"] == len(result) - counts["family"]
            and sum(r["kind"] == "nonmodal" and r[arm] == "ok" for r in result)
            == z["other_hits"]
        ):
            raise ValueError("Changed score")
    return result


def tables(rows):
    result = []
    transitions = []
    allocation = []
    for tag in ("all", "complete", "unseen"):
        selected = [r for r in rows if tag in r["tags"]]
        if len(selected) != {"all": 500, "complete": 181, "unseen": 111}[tag]:
            raise ValueError("Denominator drift")
        flat = [z for r in selected for z in r["fields"]]
        for kind in FAMILIES:
            group = [z for z in flat if z["kind"] == kind]
            for arm in ARMS:
                counts = Counter(z[arm] for z in group)
                gain = sum(z[arm] == "ok" and z["typed"] != "ok" for z in group)
                loss = sum(z[arm] != "ok" and z["typed"] == "ok" for z in group)
                result.append(
                    {
                        "support": tag,
                        "kind": kind,
                        "arm": arm,
                        "targets": len(group),
                        "predicted": sum(z[arm + "_pred"] == kind for z in flat),
                        **{s: counts[s] for s in STATES},
                        "gain": gain,
                        "loss": loss,
                    }
                )
            for before in STATES:
                sub = [z["joint"] for z in group if z["typed"] == before]
                transitions.append(
                    {
                        "support": tag,
                        "kind": kind,
                        "typed": before,
                        "n": len(sub),
                        **{s: sub.count(s) for s in STATES},
                    }
                )
        for arm in ARMS:
            net = [
                sum(int(z[arm] == "ok") - int(z["typed"] == "ok") for z in r["fields"])
                for r in selected
            ]
            allocation.append(
                {
                    "support": tag,
                    "arm": arm,
                    "designs": len(selected),
                    "matched": len(flat),
                    "gained_designs": sum(v > 0 for v in net),
                    "lost_designs": sum(v < 0 for v in net),
                    "net": sum(net),
                }
            )
    return {
        "context_families.csv": result,
        "context_transitions.csv": transitions,
        "context_allocation.csv": allocation,
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    old = src["neutral_grade"][0]
    if not (
        h["context_kernel"] == PRED
        and h["context_grade"] == BLIND
        and h["neutral_grade"] == CONTROL
        and old["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
    ):
        raise ValueError("Wrong input")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {
            **src["context_grade"][0]["helpers"],
            **signature(
                (*FILES.values(), "verify_context_kernel", "score_rule_recovery")
            ),
        },
    }
    out = root / "context_errors"
    if published:
        meta, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if meta != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed table")
        print("Verified attribution")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        b, g, d, n = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(g["input"][k] != sig[k] for k in src if k != "context_grade"):
            raise ValueError("Wrong rank")
        fields = evaluate(b, g, d, n, truth[i - 1])
        tags = n["tags"] + (["complete"] if n["scores"]["raw"]["complete"] else [])
        rows.append({"rank": i, "input": sig, "fields": fields, "tags": tags})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
