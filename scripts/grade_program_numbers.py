"""Measure how much missing numerical intent is available and physically reachable."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_peer_fields import PREVIOUS
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_stitch_program import digest
from program_number_sources import PLAN
from project_stitch_addresses import answers
from score_rule_recovery import agreement
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import bound
from seam_reach import locked as pins

from sewable.gen.stitch_program import compact

NUM = "eea0ccff9736942820a37398bf48748dd0aee4aa2a99592e935225ee8f6d3d20"
EXCHANGE = "cda39dbdee079d2e93dccc904e49b9f201b1487ecdda4da945f70ce581595c3d"
SETS = ("own", "local", "drawing", "peer", "tenths", "hundredths", "thousandths")
STAGES = ("blocked", "residual", "cut", "t2", "rematch", "success")


def support(v, target):
    kind, side, value, length = target
    op = v["op"]
    if op[0] != kind or op[1] != side:
        raise ValueError("Changed role")

    def hit(x):
        return agreement(kind, value, length, [*op[:3], x], tuple(side))["three"]

    if op[3] != v["local"]["own"]:
        raise ValueError("Missing generated value")
    a = set(v["local"].values())
    b = a | set(v["drawing"])
    c = b | set(v["peer"])
    options = [[op[3]], a, b, c, *([round(value, i)] for i in (1, 2, 3))]
    return {
        k: int(any(hit(x) for x in values))
        for k, values in zip(SETS, options, strict=True)
    }


def proof(block, m):
    p = block["proof"][m]
    return block["proof"][p["owner"]] if "owner" in p else p


def stage(blocked, s):
    if s["failed"] or not s["full_rule"]:
        raise ValueError("Invalid diagnostic")
    if blocked and s["directed"]:
        raise ValueError("Inconsistent bound")
    status = next(
        (
            k
            for k, x in zip(
                STAGES,
                (blocked, s["over"], s["t1_fail"], not s["t2"], not s["stable"], True),
                strict=True,
            )
            if x
        ),
        None,
    )
    if int(status == "success") != s["joint"]:
        raise ValueError("Endpoint mismatch")
    return status


def audit(text, src, prev, block):
    r = prev["scores"]["emitted"]
    req = prev["requests"]
    if bool(req) != (block is not None) or bool(req) != bool(r["complete"]):
        raise ValueError("Complete split changed")
    if not req:
        return {"tags": ["all"], "info": None}
    pred = block["scores"]["predicted"]
    if any(
        r[k] != pred[k] for k in ("correct", "full_rule", "verified", "joint", "t2")
    ):
        raise ValueError("Prior scores disagree")
    p, ops, _ = parse_output(text, "program")
    if (
        ops != proof(block, "predicted")["ops"]
        or req.keys() != src.keys()
        or any(src[compact(pair(*x[1:3]))]["op"] != x for x in ops)
    ):
        raise ValueError("Different addresses")
    if r["side"] != len(req):
        return {"tags": ["all", "role_miss"], "info": None}
    truth = proof(block, "declared")["ops"]
    pinned = pins(p)
    scores = block["scores"]["declared"]
    records = []
    for op in truth:
        key = compact(pair(*op[1:3]))
        kind, side, value, _length = req[key]
        item = src[key]
        if (
            op[0] != kind
            or item["op"][0] != kind
            or (kind != "seam_equal" and (op[1] != side or op[3] != value))
        ):
            raise ValueError("Request drift")
        lower = bound(p, op, pinned)
        evidence = {
            "key": key,
            "kind": kind,
            "blocked": int(lower > 3.000001),
            "floor": float(lower),
        }
        if kind != "seam_equal":
            evidence["hits"] = support(item, req[key])
        records.append(evidence)
    if len({v["key"] for v in records}) != len(req):
        raise ValueError("Lost reference")
    missing = [v for v in records if "hits" in v and not v["hits"]["own"]]
    if len(req) - len(missing) != r["correct"] or int(not missing) != r["full_rule"]:
        raise ValueError("Changed amount hit")
    status = stage(any(v["blocked"] for v in records), scores)
    tags = ["all", "roles"]
    if missing:
        tags += ["miss", "solved" if status == "success" else "not_solved"]
        if status == "blocked":
            tags += ["unreachable"]
        if prev["owners"]:
            tags += ["repeat_miss"]
    else:
        tags += ["hit"]
    info = {
        "status": status,
        "parts": records,
        "own_joint": r["joint"],
        "own_verified": r["verified"],
        "value_joint": block["scores"]["values"]["joint"],
    }
    return {"tags": tags, "info": info}


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing design")
    totals = []
    seam = []
    for tag in (
        "all",
        "roles",
        "hit",
        "miss",
        "solved",
        "not_solved",
        "unreachable",
        "repeat_miss",
    ):
        group = [r for r in rows if tag in r["tags"]]
        active = [r["info"] for r in group if r["info"]]
        by = [[v for v in z["parts"] if "hits" in v] for z in active]
        z = {
            "support": tag,
            "n": len(group),
            "eligible": len(active),
            **{k: sum(all(v["hits"][k] for v in d) for d in by) for k in SETS},
            **{k: sum(s["status"] == k for s in active) for k in STAGES},
            **{
                k: sum(s[k] for s in active)
                for k in ("own_joint", "own_verified", "value_joint")
            },
            "blocked_miss": sum(
                any(v["blocked"] and not v["hits"]["own"] for v in d) for d in by
            ),
        }
        totals.append(z)
        for kind in ("gather", "ease"):
            items = [v for d in by for v in d if v["kind"] == kind]
            seam.append(
                {
                    "support": tag,
                    "kind": kind,
                    "n": len(items),
                    "blocked": sum(v["blocked"] for v in items),
                    **{k: sum(v["hits"][k] for v in items) for k in SETS},
                }
            )
    if [r["n"] for r in totals[:4]] != [500, 96, 67, 29] or totals[0][
        "own_joint"
    ] != 64:
        raise ValueError("Wrong split")
    solved = totals[4]
    return {
        "number_support.csv": totals,
        "number_support_seams.csv": seam,
        "number_support_gate.csv": [
            {
                "selector": int(
                    solved["local"] > 0 and 2 * solved["local"] >= solved["n"]
                ),
                "geometry": int(2 * solved["n"] < 29),
            }
        ],
    }


def run(val, peers, exchange, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    src = {
        "numbers": (peers / "numbers", "program_number_sources", NUM),
        "peers": (peers / "grade", "grade_program_peers", PREVIOUS),
        "exchange": (exchange, "exchange_generated_instructions", EXCHANGE),
    }
    m = {k: inputs(path, "all", s) for k, (path, s, h) in src.items()}
    if (
        any(digest(path / "all/done.json") != h for path, s, h in src.values())
        or m["numbers"][0]["plan"] != digest(PLAN)
        or m["peers"][0]["refs"] != m["exchange"][0]["refs"]
    ):
        raise ValueError("Different development study")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": {k: v[2] for k, v in src.items()},
        "plan": digest(PLAN),
        "helpers": {
            **m["numbers"][0]["helpers"],
            **signature(
                (
                    "program_number_sources",
                    "grade_program_peers",
                    "seam_reach",
                    "score_rule_recovery",
                    "exchange_generated_instructions",
                    "solve_local_seam_graph",
                )
            ),
        },
    }
    out = peers / "numbers/grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed scores")
        print("Verified numerical support")
        return
    _, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        cand, prev, old = [checked(path, m[k][1], i) for k, (path, s, h) in src.items()]
        if cand["input"] != prev["input"][::2]:
            raise ValueError("Mismatched drawing")
        detail = audit(texts["program"][i - 1], cand["options"], prev, old["program"])
        return {"input": [f[name] for a, f in m.values()], **detail}

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "peers", "exchange"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
