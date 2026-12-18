"""Check continuous numerical requests with the original addresses and receivers."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from check_program_number_fit import GRADE
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_program_peers import LOOK
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from reachable_amount_decoder import METHODS, NUM, PLAN
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from seam_reach import floor_error

from sewable.gen.stitch_program import compact

PRED = "554700337239e46e2a89e9f97e057c84d4bc930cebdbfe971ba236d1de096e3a"
COUNTS = (
    "kind",
    "side",
    "correct",
    "full",
    "ease",
    "gather",
    "other",
    "changed",
    "impossible",
    "empty",
    "unchanged_impossible",
    "better",
    "worse",
)


def grade(i, text, v, c, old, tag, ref):
    saved = old["results"]["program_emitted"]
    pred = v["pred"]
    options = c["options"]
    z = {m: dict.fromkeys(COUNTS, 0) for m in METHODS}
    header = {
        "rejected": saved["generation_rejected"],
        "matched": saved["matched"],
        "complete": saved["complete"],
        "numeric": len(pred),
        "different": sum(r["other"] != i for r in pred.values()),
    }
    if saved["generation_rejected"]:
        if options or pred:
            raise ValueError("Rejected design had rules")
        return {"tags": tag["tags"], "counts": header, "scores": z}
    links = old["proof"]["program"]["initial"]
    obj = json.loads(text)
    truth = expected(*reference(ref))
    ops = [x["op"] for x in options.values()]
    if {compact(pair(*x[1:3])) for x in ops if x[0] != "seam_equal"} != pred.keys():
        raise ValueError("Missing directed prediction")
    for m in METHODS:
        changed = []
        for op in ops:
            if op[0] == "seam_equal":
                changed.append(op)
                continue
            data = pred[compact(pair(*op[1:3]))]
            x = data["values"][m]
            if data["values"]["emitted"] != op[3] or not (
                x >= 1.1 if op[0] == "gather" else 0 <= x <= 0.5
            ):
                raise ValueError("Out of domain")
            now = [*op[:3], x]
            changed.append(now)
            blocked = int(floor_error(now, *data["bands"]) > 3.000001)
            z[m]["changed"] += int(x != op[3])
            z[m]["empty"] += int(m in data["empty"])
            z[m]["impossible"] += blocked
            z[m]["unchanged_impossible"] += blocked * int(x == op[3])
        acc = score(truth, obj["stitches"], changed, links)
        s = acc["all"]
        if (
            any(s[k] != saved[k] for k in ("kind", "side", "complete"))
            or s["match"] != saved["matched"]
        ):
            raise ValueError("Non-numerical change")
        z[m].update(
            kind=s["kind"],
            side=s["side"],
            correct=s["three"],
            full=s["full_rule"],
            ease=acc["ease"]["three"],
            gather=acc["gather"]["three"],
            other=acc["other_gather"]["three"],
            better=int(s["three"] > saved["correct"]),
            worse=int(s["three"] < saved["correct"]),
        )
    if any(
        z["emitted"][k] != saved["full_rule" if k == "full" else k]
        for k in ("correct", "full", "ease", "gather", "other")
    ):
        raise ValueError("Wrong original grade")
    return {
        "tags": tag["tags"]
        + (["repeat"] if any(r["other"] != i for r in pred.values()) else []),
        "counts": header,
        "scores": z,
    }


def gate(z):
    a = z["reach"]
    return int(
        a["full"] > max(z[m]["full"] for m in ("prior", "shift", "emitted"))
        and a["correct"] >= z["emitted"]["correct"]
    )


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed cohort")
    out = []
    for tag in ("all", "repeat", "roles", "miss", "solved", "unreachable", "hit"):
        g = [r for r in rows if tag in r["tags"]]
        common = {k: sum(r["counts"][k] for r in g) for k in rows[0]["counts"]}
        z = {m: {k: sum(r["scores"][m][k] for r in g) for k in COUNTS} for m in METHODS}
        if tag == "all":
            decision = gate(z)
            if (
                z["emitted"]["correct"] != 6557
                or z["emitted"]["full"] != 67
                or common["matched"] != 7632
                or common["rejected"] != 32
            ):
                raise ValueError("Different baseline")
        for m in METHODS:
            delta = [r["scores"][m]["full"] - r["scores"]["emitted"]["full"] for r in g]
            out.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(g),
                    **common,
                    **z[m],
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
    return {
        "reachable_amount_scores.csv": out,
        "reachable_amount_gate.csv": [{"advance": decision}],
    }


def run(val, refs, lookup, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    b = root / "number_decode"
    src = [
        (b, "reachable_amount_decoder", PRED),
        (root / "numbers", "program_number_sources", NUM),
        (lookup, "grade_stitch_addresses", LOOK),
        (root / "numbers/grade", "grade_program_numbers", GRADE),
    ]
    idx = [inputs(p, "all", s) for p, s, h in src]
    if (
        any(digest(p / "all/done.json") != h for p, s, h in src)
        or digest(refs) != idx[2][0]["refs"]
        or idx[0][0]["plan"] != digest(PLAN)
    ):
        raise ValueError("Changed study")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": [h for p, s, h in src],
        "plan": digest(PLAN),
        "helpers": {
            **idx[0][0]["helpers"],
            **signature(
                (
                    "reachable_amount_decoder",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "paired_controls",
                    "grade_stitch_addresses",
                )
            ),
        },
    }
    out = b / "grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed scores")
        print("Verified reachable amount decoding")
        return
    cases, texts, _ = answers(val.parent / "paired", val, False)
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        sig = [f[name] for a, f in idx]
        v, c, old, tag = [
            checked(p, f, i) for (p, s, h), (a, f) in zip(src, idx, strict=True)
        ]
        if (
            v["input"] != sig[1]
            or c["input"][0] != old["input"]
            or tag["input"][0] != sig[1]
        ):
            raise ValueError("Changed case")
        return {
            "input": sig,
            **grade(
                i,
                texts["program"][i - 1],
                v,
                c,
                old,
                tag,
                targets[cases[i - 1]["garment_id"]],
            ),
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
