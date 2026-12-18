"""Separate seam loss during closure from replacement of the independent match."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_edge_balance import METHODS
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_program_balance import GRADED, SEALED
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SCORED = "05c31b21092a23e9f7871019ef07e941a78deb4c3f6499addddf758bbb7abc1c"


def attribution(keys, base, proof, stat):
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate stitch")
    old_links = base["links"]
    new_links = proof["links"]
    old = set(proof["fixed"])
    new = set(proof["valid"])
    out = {
        "lost_address": 0,
        "lost_replaced": 0,
        "new_address": 0,
        "new_replaced": 0,
        "kept_replaced": 0,
        "retained": 0,
    }
    for j, (key, a, b) in enumerate(zip(keys, old_links, new_links, strict=True)):
        if a["stitch"] != j or b["stitch"] != j:
            raise ValueError("Different order")
        first = a["gt"]
        last = b["gt"]
        if first == last:
            if (key in old) != (key in new):
                raise ValueError("Stable assignment changed outcome")
            out["retained"] += int(key in old)
        elif key in old and key in new:
            out["kept_replaced"] += 1
        elif key in old:
            out["lost_address" if last is None else "lost_replaced"] += 1
        elif key in new:
            out["new_address" if first is None else "new_replaced"] += 1
    both = out["retained"] + out["kept_replaced"]
    if (
        stat["fixed_hit"] != both + out["lost_address"] + out["lost_replaced"]
        or stat["hit"] != both + out["new_address"] + out["new_replaced"]
    ):
        raise ValueError("Incomplete decomposition")
    return out


def transitions(base, m, proof, stats):
    groups = {}
    fixed = set(proof["fixed"])
    for v in base["items"]:
        a = v["scores"][m]["hit"]
        b = int(v["key"] in fixed)
        label = "both" if a and b else "lost" if a else "new" if b else "neither"
        for tag in (v["kind"], "all"):
            z = groups.setdefault(
                tag,
                dict.fromkeys(
                    ("both", "lost", "new", "neither", "lost_correct", "lost_wrong"), 0
                ),
            )
            z[label] += 1
            if label == "lost":
                z["lost_correct" if v["correct"] else "lost_wrong"] += 1
    all_ = groups.get("all", {})
    if (
        all_.get("lost", 0) != stats["fixed_loss"]
        or all_.get("new", 0) != stats["fixed_gain"]
    ):
        raise ValueError("Changed fixed correspondence")
    return groups


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    flow = []
    by = []
    for m in METHODS:
        g = [r["trace"][m] for r in rows if m in r["trace"]]
        if len(g) != 468:
            raise ValueError("Construction failures need separate treatment")
        flow.append(
            {
                "method": m,
                "n": len(g),
                **{k: sum(r["changes"][k] for r in g) for k in g[0]["changes"]},
            }
        )
        for tag in ("all", "seam_equal", "ease", "gather"):
            seq = [r["groups"][tag] for r in g if tag in r["groups"]]
            vals = {k: sum(v[k] for v in seq) for k in seq[0]}
            by.append(
                {
                    "method": m,
                    "kind": tag,
                    "parents": len(seq),
                    "parents_losing": sum(v["lost"] > 0 for v in seq),
                    **vals,
                }
            )
    return {"balance_closure_map.csv": flow, "balance_closure_seams.csv": by}


def run(val, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    b = root / "edge_balance"
    src = b / "closure/grade"
    a, f = inputs(src, "all", "score_program_balance")
    _, g = inputs(b / "grade", "all", "grade_edge_balance")
    if (
        digest(src / "all/done.json") != SCORED
        or digest(b / "grade/all/done.json") != GRADED
        or a["pred"] != SEALED
    ):
        raise ValueError("Different closure study")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "score": SCORED,
        "lengths": GRADED,
        "helpers": {
            **a["helpers"],
            **signature(("score_program_balance", "project_stitch_addresses")),
        },
    }
    out = b / "closure/trace"
    if published:
        prev, ff = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, ff, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed trace")
        print("Verified closure attribution")
        return
    _, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        done = checked(src, f, i)
        base = checked(b / "grade", g, i)
        if done["input"][-1] != g[name]:
            raise ValueError("Wrong address study")
        trace = {}
        if not base["rejected"]:
            keys = [
                compact(pair(*s[:2]))
                for s in json.loads(texts["program"][i - 1])["stitches"]
            ]
            for m in METHODS:
                proof = done["proofs"][m]
                z = done["stats"][m]
                trace[m] = {
                    "changes": attribution(keys, done["proofs"]["raw"], proof, z),
                    "groups": transitions(base, m, proof, z),
                }
        return {"input": [f[name], g[name]], "trace": trace}

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
