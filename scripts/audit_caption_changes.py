"""Decompose exact topology turnover without selecting a prediction."""

import argparse
import json
from pathlib import Path

from audit_sewn_order import levels
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from replay_sewn_inventory import LOCK, added, restored
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import structure

SOURCE = "ac5e2f54710931931e96edc72f2b9e34159c8f7891218230fa74b37c9cc2d5ef"
PARENTS = {
    "caption_topology_grade_v2": "grade_caption_topology",
    "caption_topology_plans": "decode_caption_topology",
    "native_flip_audit": "audit_native_flip",
    "topology": "grade_conditional_links",
}
N = {
    "all": 500,
    "available": 337,
    "seen": 389,
    "unseen": 111,
    "novel": 42,
    "close": 371,
}
ORDER = ("both", "incidence", "sewn_order", "oriented", "collapsed", "exact")
ARMS = ("joint", "caption")
LABELS = ("archive", "replay")


def compare(a, b):
    if any(not (0 <= v <= 1) for row in (a, b) for v in row) or any(
        list(row) != sorted(row, reverse=True) for row in (a, b)
    ):
        raise ValueError("Non-nested structure")
    if a[-1] == b[-1]:
        return "same"
    return ("gain_" if b[-1] else "loss_") + ORDER[list(a if b[-1] else b).index(0)]


def assess(items, sig, ref):
    g, p, a, t = items
    if (
        g["input"]["caption_topology_plans"] != sig["caption_topology_plans"]
        or g["input"]["topology"] != sig["topology"]
        or p["input"] != t["input"][0]
    ):
        raise ValueError("Changed inputs")
    old = structure(json.loads(ref["geometry_text"]))
    extra = added(ref, a, old)
    _, _, full = restored(*old, a["different"], extra)
    tags = [*g["tags"], a["status"]]
    if "unseen" not in tags:
        tags.append("seen")
    out = {"tags": tags}
    for k in ARMS:
        act = p["plans"][k].get("actions")
        pred = shape(act) if act else None
        for name, target in zip(LABELS, (old, full), strict=True):
            v = levels(pred, target)
            if name == "archive" and any(
                v[s] != g["scores"][k][s]
                for s in ("both", "incidence", "oriented", "exact")
            ):
                raise ValueError("Changed evaluation")
            out.setdefault(name, {})[k] = [v[s] for s in ORDER]
    return out


def tables(rows):
    result = []
    for tag, n in N.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Wrong support")
        for label in LABELS:
            pairs = [(r[label]["joint"], r[label]["caption"]) for r in part]
            change = [compare(*pair) for pair in pairs]
            for i, k in enumerate(ORDER):
                result.append(
                    {
                        "support": tag,
                        "reference": label,
                        "level": k,
                        "n": n,
                        "joint": sum(a[i] for a, b in pairs),
                        "caption": sum(b[i] for a, b in pairs),
                        "gained": sum(b[i] > a[i] for a, b in pairs),
                        "lost": sum(b[i] < a[i] for a, b in pairs),
                        "first_gain": change.count("gain_" + k),
                        "first_loss": change.count("loss_" + k),
                    }
                )
    return {"caption_turnover.csv": result}


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in PARENTS.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    parent = src["caption_topology_grade_v2"][0]
    a = src["native_flip_audit"][0]
    if not (
        hashes["caption_topology_grade_v2"] == SOURCE
        and hashes["native_flip_audit"] == LOCK
        and all(
            hashes[k] == parent["sources"][k]
            for k in ("topology", "caption_topology_plans")
        )
        and digest(paired / "paired.json") == src["caption_topology_plans"][0]["paired"]
        and digest(refs) == src["topology"][0]["refs"]
        and all(digest(Path(k)) == v for k, v in a["modules"].items())
    ):
        raise ValueError("Changed evidence")
    out = root / "caption_turnover"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **a["helpers"],
            **parent["helpers"],
            **signature(
                (*PARENTS.values(), "audit_sewn_order", "replay_sewn_inventory")
            ),
        },
        "sources": hashes,
    }
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != meta or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed breakdown")
        print("Verified breakdown")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        h = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": h, **assess(items, h, truth[i - 1])})
    seal(out, meta, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
