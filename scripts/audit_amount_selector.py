"""Measure independently matched amount changes before assessing executed geometry."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_amount_selector import METHODS, load, source_row
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected, pair, score
from score_stitch_program import reference
from seam_fragments import signature
from train_amount_selector import POLICIES, select

from sewable.gen.stitch_program import expand

PROJECTION = "e57988dff40829e1d7f114e8724ab57e558aec0d980c7f2e9596b69db5915f38"
VARIABLE = (
    "issued",
    "changed",
    "matched",
    "correct_role",
    "possible",
    "discriminating",
    "correct",
    "gain",
    "loss",
    "new_in_available",
    "lost_in_available",
)


def status(truth, pred, link, stitch, choices):
    if link["source"] == "unmatched":
        return None
    if link["source"] != "gt_match":
        raise ValueError("Invalid correspondence")
    a, b = link["gt"]
    kind, donor, v, length = truth[pair(a, b)]
    side = tuple(stitch[int(tuple(a) != donor)])
    if pred[0] != kind or tuple(pred[1]) != side:
        return []
    return [
        int(agreement(kind, v, length, [*pred[:3], z], side)["three"]) for z in choices
    ]


def audit(items, records, ref):
    pred, old, orig, prior, b, _, cap = items
    obj = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]["geometry"]
    truth = expected(*reference(ref))
    links = prior["proof"]["initial"]["correspondence"]
    rules = {"median": old["rules"]["typed"], **pred["rules"]}
    ops = expand(obj, rules["median"])
    reports = {
        k: score(truth, obj["stitches"], expand(obj, r), links)["all"]
        for k, r in rules.items()
    }
    if reports["median"]["three"] != orig["scores"]["typed"]["hits"]:
        raise ValueError("Changed control")
    events = []
    sums = {k: {t: Counter() for t in ("ease", "gather")} for k in METHODS}
    available = cap["wins"]["typed"][3]
    for key, d in pred["detail"].items():
        j = int(key)
        field = records[d["field"]]
        values = field["values"]
        hits = status(truth, ops[j], links[j], obj["stitches"][j], values)
        t = ops[j][0]
        mid = field["middle"]
        selected = {"median": mid}
        for k in POLICIES:
            x = d["evidence"][k]
            selected[k] = select(field, x["scores"])
            if selected[k] != x["choice"] or (
                k == "frequency" and x["scores"] != field["hits"]
            ):
                raise ValueError("Wrong argmax")
        for k, s in selected.items():
            if rules[k][j] != [t, rules["median"][j][1], values[s]]:
                raise ValueError("Changed request")
            z = sums[k][t]
            z.update(
                issued=1,
                changed=int(s != mid),
                matched=int(hits is not None),
                correct_role=int(bool(hits)),
            )
            if hits:
                gain = int(hits[s] > hits[mid])
                loss = int(hits[s] < hits[mid])
                z.update(
                    possible=max(hits),
                    discriminating=max(hits) - min(hits),
                    correct=hits[s],
                    gain=gain,
                    loss=loss,
                    new_in_available=gain * available,
                    lost_in_available=loss * available,
                )
        events.append(
            {"j": j, "field": d["field"], "kind": t, "indices": selected, "hits": hits}
        )
    summary = {}
    for k, r in reports.items():
        cells = {t: {q: v[q] for q in VARIABLE} for t, v in sums[k].items()}
        if (
            r["three"] - reports["median"]["three"]
            != sum(v["gain"] - v["loss"] for v in cells.values())
            or r["full_rule"] > available
        ):
            raise ValueError("Unexplained hit change")
        summary[k] = {
            "fields": cells,
            "hits": r["three"],
            "full_rule": r["full_rule"],
            "match": r["match"],
        }
    possible = reports["median"]["three"] + sum(
        v["possible"] - v["correct"] for v in sums["median"].values()
    )
    if int(reports["median"]["complete"] and possible == len(truth)) != available:
        raise ValueError("Candidate set differs from the frozen bound")
    return {
        "events": events,
        "summary": summary,
        "available": available,
        "blocked": cap["blocked"],
    }


def tables(rows):
    fields = []
    designs = []
    for k in METHODS:
        for t in ("ease", "gather"):
            fields.append(
                {
                    "method": k,
                    "kind": t,
                    **{
                        u: sum(r["summary"][k]["fields"][t][u] for r in rows)
                        for u in VARIABLE
                    },
                }
            )
        for tag in ("all", "available", "blocked"):
            g = [r for r in rows if tag == "all" or r[tag]]
            delta = [
                r["summary"][k]["full_rule"] - r["summary"]["median"]["full_rule"]
                for r in g
            ]
            designs.append(
                {
                    "method": k,
                    "support": tag,
                    "n": len(g),
                    **{
                        m: sum(r["summary"][k][m] for r in g)
                        for m in ("match", "hits", "full_rule")
                    },
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
    return {"number_fields.csv": fields, "number_programs.csv": designs}


def run(root, paired, refs, first, published):
    private(root)
    stamp, src = load(root, paired, refs)
    if stamp["sources"]["number_projection"] != PROJECTION:
        raise ValueError("Changed outputs")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {**stamp["helpers"], **signature(("grade_amount_selector",))},
        "sources": stamp["sources"],
        "plan": stamp["plan"],
    }
    out = root / "number_audit"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, idx, i) for i in range(1, 501)])
        if prev != meta or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed evidence")
        print("Verified amount choices")
        return
    records = read(root / "number_fit/all/done.json")["records"]
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig, items = source_row(src, root, i)
        rows.append({"rank": i, "input": sig, **audit(items, records, truth[i - 1])})
    data = tables(rows)
    seal(out, meta, rows, first, data)
    if not first:
        for t in data.values():
            print(render(t).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
