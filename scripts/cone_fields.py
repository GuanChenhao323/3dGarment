"""Paired losses and reference-field headroom on verified Erase coordinates."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ease_loss import category, solved
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_cone import matching
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from screen_panel_edits import accepts
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def correct(op, ref, mask):
    if op[0] == "gather" or ref[0] == "gather":
        return ref if mask & 8 else op
    if op[0] != ref[0]:
        return ref if mask & 1 else op
    if op[0] == "seam_equal":
        return op
    return ["ease", *(ref if mask & 2 else op)[1:3], ref[3] if mask & 4 else op[3]]


def setup(e, tr, truth):
    obj = e["drawing"]["geometry"]
    ops = expand(obj, e["rules"])
    addr = {tuple(u) for op in ops for u in op[1:3]}
    lens = solved(e, addr)
    items = []
    seen = set()
    for i, (st, op, m) in enumerate(zip(obj["stitches"], ops, tr, strict=True)):
        if i != m["stitch"] or m["source"] != "gt_match":
            raise ValueError("Incomplete correspondence")
        a, b = map(tuple, st[:2])
        x, y = map(tuple, m["gt"])
        k = pair(x, y)
        kind, side, val, length = truth[k]
        if k in seen or side not in (x, y) or kind != m["type"]:
            raise ValueError("Wrong correspondence")
        seen.add(k)
        if side == y:
            a, b = b, a
        ref = [kind, a, b] if kind == "seam_equal" else [kind, a, b, val]
        items.append((op, ref, val, length))
    if seen != set(truth) or not seen:
        raise ValueError("Lost references")
    return items, lens


def assess(items, lens, mask):
    hits = own = True
    for op, ref, val, length in items:
        pred = correct(op, ref, mask)
        hits &= bool(agreement(ref[0], val, length, pred, ref[1]).get("three"))
        own &= accepts([pred], lens)
    return int(hits), int(own), int(hits and own)


def inspect(z, c, loss, ref):
    a, b = [z["scores"][k] for k in ("erase", "interval")]
    ea, eb = [c["entries"][c["owners"][k]] for k in ("erase", "interval")]
    if ea["rules"] != eb["rules"]:
        raise ValueError("Different rules")
    lost = a["verified"] > b["verified"]
    gained = a["verified"] < b["verified"]
    same = matching(z, "erase") == matching(z, "interval")
    label = "none"
    if loss:
        label = (
            "_".join(sorted(k for k, v in loss["categories"].items() if v["necessary"]))
            or "ambiguous"
        )
    fields = []
    reason = "none"
    if gained:
        if same or a["complete"] or not b["complete"] or not b["joint"]:
            raise ValueError("Unexplained gain")
        reason = "assignment"
    if a["verified"]:
        truth = expected(*reference(ref))
        tr = z["proof"]["erase"]["initial"]["correspondence"]
        items, lens = setup(ea, tr, truth)
        fields = [assess(items, lens, m) for m in range(16)]
        if fields[0] != (a["full_rule"], a["self_pass"], a["joint"]) or fields[-1] != (
            1,
            1,
            1,
        ):
            raise ValueError("Failed reference or baseline replay")
        if lost:
            if not same or not b["complete"]:
                raise ValueError("Changed matching")
            other, actual = setup(
                eb, z["proof"]["interval"]["initial"]["correspondence"], truth
            )
            if items != other:
                raise ValueError("Different reference programs")
            failed = []
            for (op, r, val, length), u, v in zip(
                items, ea["goal"], eb["goal"], strict=True
            ):
                if not accepts([r], lens):
                    raise ValueError("Invalid control")
                if not accepts([r], actual):
                    failed.append(
                        category(
                            op, u != v, r[0], agreement(r[0], val, length, op, r[1])
                        )
                    )
            if len(failed) != b["over"]:
                raise ValueError("Residual mismatch")
            reason = "_".join(sorted(set(failed))) or (
                "cut" if b["t1_fail"] else "post"
            )
    return {
        "structural": label,
        "change": "loss" if lost else "gain" if gained else "same",
        "reason": reason,
        "fields": fields,
        "unseen": int("unseen" in z["tags"]),
    }


def select(arms):
    need = (arms[0]["verified"] - arms[0]["joint"] + 1) // 2
    ok = [r for r in arms if r["joint"] - arms[0]["joint"] >= need]
    return min(ok, key=lambda r: (r["mask"].bit_count(), -r["joint"], r["mask"]))[
        "mask"
    ]


def tables(rows):
    counts = Counter((r["structural"], r["change"], r["reason"]) for r in rows)
    losses = [
        {"structural": s, "change": c, "reason": k, "n": v}
        for (s, c, k), v in sorted(counts.items())
    ]
    if len(rows) == 500 and (
        sum(x["n"] for x in losses if x["structural"] != "none") != 20
        or sum(x["n"] for x in losses if x["change"] == "loss") != 18
    ):
        raise ValueError("Changed losses")
    summary = []
    for tag in ("all", "unseen"):
        g = [x for x in rows if tag == "all" or x[tag]]
        sub = [x["fields"] for x in g if x["fields"]]
        if not g:
            continue
        arms = []
        for m in range(16):
            arms.append(
                dict(
                    support=tag,
                    n=len(g),
                    verified=len(sub),
                    mask=m,
                    **{
                        k: sum(v[m][i] for v in sub)
                        for i, k in enumerate(("rule", "own", "joint"))
                    },
                    gain=sum(v[m][2] > v[0][2] for v in sub),
                    loss=sum(v[m][2] < v[0][2] for v in sub),
                )
            )
        chosen = select(arms)
        summary.extend({**v, "chosen": int(v["mask"] == chosen)} for v in arms)
    return {"cone_fields.csv": summary, "cone_overlap.csv": losses}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "cone_fields"
    sources = {
        "cone_grade": "grade_cone",
        "cone_draw": "draw_cone",
        "ease_loss": "audit_ease_loss",
        "order_allocation": "audit_order_allocation",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    (m, f), (_, g), (el, h), (_, j) = src.values()
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        m["sources"]["cone_draw"] != hashes["cone_draw"]
        or el["inputs"] != hashes["order_allocation"]
        or m["refs"] != digest(refs)
        or m["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed cohort")
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/cone-field-audit.md")),
        "sources": hashes,
        "helpers": {
            **m["helpers"],
            **el["helpers"],
            **signature(
                (*sources.values(), "screen_panel_edits", "score_rule_recovery")
            ),
        },
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Changed protocol")
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for name, data in tables(rows).items():
            if (
                render(data) != (out / "all" / name).read_bytes()
                or render(data) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed counts")
        print("Verified field replay")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        z, c, loss, order = [checked(root / k, idx, i) for k, (_, idx) in src.items()]
        if (
            z["input"]["cone_draw"] != g[name]
            or order["input"]["cone_draw"] != g[name]
            or loss["input"] != j[name]
        ):
            raise ValueError("Unpaired")
        result = inspect(z, c, loss["loss"], truth[i - 1])
        rows.append(
            {"rank": i, "input": [f[name], g[name], h[name], j[name]], **result}
        )
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for row in rows:
        i = row["rank"]
        name = f"case_{i:03d}.json"
        row["source"] = digest(out / "protocol.json")
        row = json.loads(compact(row))
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["cone_overlap.csv"]).decode())
    if not first:
        print(render(data["cone_fields.csv"][:16]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
