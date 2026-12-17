"""Grade sealed common-support choices using the independent request audit."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from summarize_amount_selector import AUDIT, PROJECTION

SEALED = "289bb69919f5d8f66ca4a65162176e73402af46796a978319ffec9a2fe709db5"
METHODS = ("frequency", "marginal", "coincident")


def grade(c, a):
    if a["input"]["number_projection"] != c["input"] or a["rank"] != c["rank"]:
        raise ValueError("Mixed drawings")
    fields = {}
    groups = c["groups"]
    for g in groups:
        if len(g["fields"]) > 1 and g["n"] < 32:
            raise ValueError("Insufficient support")
        for i, j in enumerate(g["fields"]):
            if j in fields:
                raise ValueError("Repeated field")
            fields[j] = {k: g[k][i] for k in METHODS}
    base = a["summary"]["frequency"]
    outcomes = {}
    for k in METHODS:
        changes = win = loss = 0
        for e in a["events"]:
            x = fields[e["field"]]
            if x["frequency"] != e["indices"]["frequency"]:
                raise ValueError("Changed control")
            changes += int(x[k] != x["frequency"])
            if e["hits"]:
                t = e["hits"][x[k]] - e["hits"][x["frequency"]]
                win += int(t == 1)
                loss += int(t == -1)
        hits = base["hits"] + win - loss
        full = int(a["available"] and hits == base["match"])
        outcomes[k] = {
            "changed_fields": changes,
            "changed_designs": int(changes > 0),
            "added": win,
            "lost": loss,
            "hits": hits,
            "full_rule": full,
            "gain": int(full > base["full_rule"]),
            "loss": int(full < base["full_rule"]),
        }
    if (
        len(fields) != len(a["events"])
        or outcomes["frequency"]["full_rule"] != base["full_rule"]
    ):
        raise ValueError("Invalid reconstruction")
    return {
        "rank": c["rank"],
        "blocked": a["blocked"],
        "scores": outcomes,
        "usage": {
            "single": sum(len(g["fields"]) == 1 for g in groups),
            "multi": sum(len(g["fields"]) > 1 for g in groups),
            "fields": len(fields),
            "distinct": sum(g["optimum"] > g["baseline"] for g in groups),
            "different": int(any(g["optimum"] > g["baseline"] for g in groups)),
        },
    }


def tables(rows):
    scores = []
    check = True
    for tag in ("all", "blocked"):
        subset = [r for r in rows if tag == "all" or r[tag]]
        counts = {}
        for k in METHODS:
            vals = [r["scores"][k] for r in subset]

            def total(items):
                return {m: sum(v[m] for v in items) for m in items[0]} if items else {}

            scores.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(vals),
                    **total([r["usage"] for r in subset]),
                    **total(vals),
                }
            )
            counts[k] = sum(v["full_rule"] for v in vals)
        check &= counts["coincident"] >= max(
            counts["frequency"], counts["marginal"]
        ) + (3 if tag == "all" else 0)
    return {
        "number_coincident.csv": scores,
        "number_screen.csv": [{"solve": int(check)}],
    }


def run(root, first, published):
    private(root)
    x = root / "coincident_choices"
    y = root / "number_audit"
    m, mi = inputs(x, "all", "coincident_amounts")
    a, ai = inputs(y, "all", "audit_amount_selector")
    if not (
        digest(x / "all/done.json") == SEALED
        and m["plan"] == digest(Path("docs/coincident-amounts.md"))
        and digest(y / "all/done.json") == AUDIT
        and m["projection"] == a["sources"]["number_projection"] == PROJECTION
    ):
        raise ValueError("Wrong inputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **a["helpers"],
            **signature(
                (
                    "audit_amount_selector",
                    "coincident_amounts",
                    "summarize_amount_selector",
                )
            ),
        },
        "choices": SEALED,
        "audit": AUDIT,
        "plan": m["plan"],
    }
    out = root / "coincident_grade"
    rows = [
        grade(checked(x, mi, i), checked(y, ai, i))
        for i in (PILOT if first else range(1, 501))
    ]
    t = {} if first else tables(rows)
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if (
            prev != meta
            or any(
                {**r, "source": digest(out / "protocol.json")}
                != checked(out, idx, r["rank"])
                for r in rows
            )
            or any(
                render(v) != (Path("reports") / k).read_bytes()
                or render(v) != (out / "all" / k).read_bytes()
                for k, v in t.items()
            )
        ):
            raise ValueError("Changed results")
        print("Verified coincident training decisions")
        return
    seal(out, meta, rows, first, t)
    for v in t.values():
        print(render(v).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
