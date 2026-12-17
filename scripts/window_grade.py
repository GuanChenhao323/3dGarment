"""Independent program checks at the original and extended receiver length."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ease_loss import solved
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from screen_panel_edits import accepts
from seam_fragments import signature
from summarize_visual_mates import interval
from window_draw import METHODS

from sewable.gen.stitch_program import compact, expand


def evaluate(z, c, w, ref):
    item = c["entries"][c["owners"]["erase"]]
    parent = z["scores"]["erase"]
    if (
        item["rules"] != w["rules"]["median"]
        or not parent["valid"]
        or set(w["rules"]) != set(METHODS)
    ):
        raise ValueError("Wrong parent")
    obj = item["drawing"]["geometry"]
    lens = solved(item, {tuple(a) for s in obj["stitches"] for a in s[:2]})
    tr = z["proof"]["erase"]["initial"]["correspondence"]
    target = expected(*reference(ref))
    s = {}
    for k in METHODS:
        codes = w["rules"][k]
        pairs = list(zip(item["rules"], codes, strict=True))
        if any(
            x != y and any(o and o[0] == "gather" for o in (x, y)) for x, y in pairs
        ):
            raise ValueError("Modified gather")
        ops = expand(obj, codes)
        hits = score(target, obj["stitches"], ops, tr)["all"]
        own = int(accepts(ops, lens))
        joint = parent["verified"] * own * hits["full_rule"]
        longer = joint * int(hits["longer"] == len(target))
        s[k] = {
            "verified": parent["verified"],
            "changed": sum(x != y for x, y in pairs),
            "hits": hits["three"],
            "full_rule": hits["full_rule"],
            "self_pass": own,
            "joint": joint,
            "longer": longer,
        }
    if any(
        parent[k] != v for k, v in s["median"].items() if k not in ("changed", "longer")
    ):
        raise ValueError("Baseline drift")
    return {"scores": s, "unseen": int("unseen" in z["tags"]), "exact": z["exact"]}


def tables(rows):
    summary = []
    paired = []
    for tag in ("all", "unseen"):
        g = [x["scores"] for x in rows if tag == "all" or x[tag]]
        if not g:
            continue
        for k in METHODS:
            summary.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(g),
                    **{key: sum(v[k][key] for v in g) for key in g[0][k]},
                }
            )
        if tag == "all" and len(rows) == 500:
            for method in METHODS[1:]:
                keys = ("joint", "self_pass", "longer")
                delta = np.array(
                    [[v[method][k] - v["median"][k] for k in keys] for v in g]
                )
                ci = interval(delta)
                bygraph = cluster([r["exact"] for r in rows], delta)
                for k, d, (mean, lo, hi), t in zip(
                    keys, delta.T, ci, bygraph, strict=True
                ):
                    if mean != t["delta_ppm"]:
                        raise ValueError("Pairing error")
                    paired.append(
                        {
                            "method": method,
                            "metric": k,
                            "gain": int(sum(d > 0)),
                            "loss": int(sum(d < 0)),
                            "delta_ppm": mean,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                            "groups": t["groups"],
                            "graph_lo": t["lo_ppm"],
                            "graph_hi": t["hi_ppm"],
                        }
                    )
    return {
        "window_scores.csv": summary,
        **({"window_pairs.csv": paired} if paired else {}),
    }


def run(root, paired, refs, first, published):
    private(root)
    out = root / "window_grade"
    sources = {
        "cone_grade": "grade_cone",
        "cone_draw": "draw_cone",
        "window_draw": "window_draw",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    (m, f), (_, g), (el, h) = src.values()
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        m["sources"]["cone_draw"] != hashes["cone_draw"]
        or el["sources"]["cone_draw"] != hashes["cone_draw"]
        or el["plan"] != digest(Path("docs/window-reader.md"))
        or m["refs"] != digest(refs)
        or m["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed cohort")
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/window-reader.md")),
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
        print("Verified posterior decisions")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        z, c, w = [checked(root / k, idx, i) for k, (_, idx) in src.items()]
        if z["input"]["cone_draw"] != g[name] or w["input"] != [
            c["input"]["plans"],
            g[name],
        ]:
            raise ValueError("Unpaired")
        result = evaluate(z, c, w, truth[i - 1])
        rows.append({"rank": i, "input": [f[name], g[name], h[name]], **result})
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
    print(render(data["window_scores.csv"]).decode())
    if not first:
        print(render(data["window_pairs.csv"][:16]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
