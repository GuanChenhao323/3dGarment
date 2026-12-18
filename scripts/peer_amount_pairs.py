"""Localize failures in incompatible pairs after both complete type and side sets pass."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_peer_fields import PREVIOUS
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_stitch_program import digest
from program_peer_tables import conflict
from project_stitch_addresses import answers
from read_paired_amounts import proposals
from score_rule_recovery import agreement
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

METHODS = ("original", "typed", "read_gather", "read_ease")


def measure(ops, requests):
    data = {}
    for op in ops:
        k = compact(pair(*op[1:3]))
        kind, d, v, l = requests[k]
        hits = agreement(kind, v, l, op, tuple(d) if d else None)
        if not hits.get("side"):
            raise ValueError("Incorrect donor")
        data[k] = [int(hits["three"]), op[3] if len(op) > 3 else None]
    if data.keys() != requests.keys():
        raise ValueError("Missing requests")
    return data


def compare(a, b, m):
    ra, rb = a["target"], b["target"]
    if ra.keys() != rb.keys():
        raise ValueError("Different addresses")
    overlap = {k for k, x in ra.items() if conflict(x, rb[k])}
    if not overlap:
        return None
    out = Counter(pairs=1)
    bad = {k for k in ra if not (a[m][k][0] and b[m][k][0])}
    out["conflict_failed"] = int(bool(bad & overlap))
    out["outside_failed"] = int(bool(bad - overlap))
    out["both_failed"] = int(bool(bad & overlap) and bool(bad - overlap))
    out["full"] = int(not bad)
    for reason in ("kind", "donor", "value"):
        group = {k for k in overlap if conflict(ra[k], rb[k]) == reason}
        out[reason + "_pairs"] = int(bool(group))
        out[reason + "_failed"] = int(bool(group & bad))
    for k in overlap:
        # Both predictions can be right on their own design even when
        # the two reference roles or sides differ across the pair.
        if conflict(ra[k], rb[k]) != "value":
            continue
        kind = ra[k][0]
        out[kind] += 1
        x, y = a[m][k], b[m][k]
        product = (x[1] - y[1]) * (ra[k][2] - rb[k][2])
        out["ties" if product == 0 else "ordered" if product > 0 else "reversed"] += 1
        out["hits_" + str(x[0] + y[0])] += 1
    return out


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing ranks")
    groups = defaultdict(list)
    for r in rows:
        if r["data"]:
            groups[r["key"]].append(r)
    result = []
    for m in METHODS:
        used = set()
        keys = set()
        addresses = set()
        z = Counter()
        for group, g in groups.items():
            for a, b in combinations(g, 2):
                stats = compare(a["data"], b["data"], m)
                if stats is None:
                    continue
                z.update(stats)
                keys.add(group)
                for r in (a, b):
                    used.add(r["rank"])
                    for k, x in a["data"]["target"].items():
                        if conflict(x, b["data"]["target"][k]):
                            addresses.add((r["rank"], k))
        if z["pairs"] != 41 or (m == "original" and z["full"]):
            raise ValueError("Wrong pairs")
        hits = sum(rows[i - 1]["data"][m][k][0] for i, k in addresses)
        result.append(
            {
                "method": m,
                "keys": len(keys),
                "designs": len(used),
                "positions": len(addresses),
                "hits": hits,
                **{
                    k: z[k]
                    for k in (
                        "pairs",
                        "full",
                        "conflict_failed",
                        "outside_failed",
                        "both_failed",
                        "kind_pairs",
                        "donor_pairs",
                        "value_pairs",
                        "kind_failed",
                        "donor_failed",
                        "value_failed",
                        "gather",
                        "ease",
                        "ordered",
                        "ties",
                        "reversed",
                        "hits_0",
                        "hits_1",
                        "hits_2",
                    )
                },
            }
        )
    return {"peer_amount_pairs.csv": result}


def run(val, draw, peers, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    meta, f = inputs(peers / "grade", "all", "grade_program_peers")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    if (
        digest(peers / "grade/all/done.json") != PREVIOUS
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Different study")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "grade": PREVIOUS,
        "draw": DRAW,
        "helpers": {
            **meta["helpers"],
            **signature(
                ("grade_program_peers", "read_paired_amounts", "program_peer_tables")
            ),
        },
    }
    out = peers / "amounts"
    if published:
        old, ii = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, ii, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different results")
        print("Verified disjoint amount intervals")
        return
    cases, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        item = checked(draw, df, i)
        old = checked(peers / "grade", f, i)
        if old["input"][0] != df[name] or item["design"] != cases[i - 1]["design_id"]:
            raise ValueError("Different source")
        data = {}
        req = old["requests"]
        own = old["scores"]["emitted"]
        if req and old["owners"] and own["side"] == len(req):
            p = parse_output(texts["program"][i - 1], "program")[0]
            ops = operations(item["drawings"]["program"], "emitted")
            offered = proposals(p, ops)
            data = {"target": req, **{m: measure(offered[m], req) for m in METHODS}}
            if sum(v[0] for v in data["original"].values()) != own["correct"]:
                raise ValueError("Changed original")
        return {"input": f[name], "key": old["key"], "data": data}

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "peers"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
