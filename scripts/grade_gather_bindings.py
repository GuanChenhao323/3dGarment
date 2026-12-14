"""Check shared gather parameters against independent declarations after blind inference."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from gather_parameter_groups import band, feasible, minimum
from learn_gather_bindings import CUTS, load, propose, resolve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

METHODS = (*CUTS, "independent", "donor", "pair", "garment", "bipartite")


def audit(plans, targets, obj=None, truth=None, trace=None):
    v = [band(r, l) for j, r, l in targets]
    k = len(minimum(v)["indices"])
    result = {"seams": len(v), "minimum": k, "methods": {}}
    original = resolve(plans["independent"]) if plans else []

    def hits(codes):
        return [abs(codes[j][2] - r) * l / r <= 3 for j, r, l in targets]

    base = hits(original)
    for m in METHODS:
        plan = plans[m] if plans else {"values": [], "slots": []}
        codes = resolve(plan)
        if any(
            (a[:2] if a and a[0] == "gather" else a)
            != (b[:2] if b and b[0] == "gather" else b)
            for a, b in zip(codes, original, strict=True)
        ):
            raise ValueError("Role changed")
        groups = [plan["slots"][j][2] for j, r, l in targets]
        num = len(set(groups))
        possible = int(bool(v) and feasible(groups, v))
        if possible and num < k:
            raise ValueError("Lower bound violated")
        row = {
            "groups": num,
            "possible": possible,
            "variables": len(plan["values"]),
            "joined": int(num < len(v)),
        }
        if truth is not None:
            ok = hits(codes)
            totals = (
                score(truth, obj["stitches"], expand(obj, codes), trace)
                if obj
                else None
            )
            if totals and (
                totals["gather"]["side"] != len(v)
                or totals["gather"]["three"] != sum(ok)
            ):
                raise ValueError("Unstable agreement")
            row.update(
                changed=int(codes != original),
                edits=sum(a != b for a, b in zip(codes, original, strict=True)),
                correct=sum(ok),
                won=sum(x and not y for x, y in zip(ok, base, strict=True)),
                lost=sum(y and not x for x, y in zip(ok, base, strict=True)),
                satisfied=int(bool(v) and all(ok)),
                full_rule=totals["all"]["full_rule"] if totals else 0,
                full_gathers=totals["all"]["full_gathers"] if totals else 0,
            )
        result["methods"][m] = row
    if truth is not None:
        for row in result["methods"].values():
            for key in ("satisfied", "full_rule", "full_gathers"):
                diff = row[key] - result["methods"]["independent"][key]
                row[key + "_gain"] = int(diff > 0)
                row[key + "_drop"] = int(diff < 0)
    return result


def assess(ref, d, g, b, net):
    truth = expected(*reference(ref))
    geom = json.loads(ref["geometry_text"])
    labels = []
    active = []
    for j, (a, z, *_) in enumerate(geom["stitches"]):
        kind, donor, r, l = truth[pair(a, z)]
        if kind == "gather":
            labels.append(["gather", int(tuple(a) != donor), r])
            active.append((j, r, l))
        else:
            labels.append(0)
    reference_view = audit(propose(net, geom, labels), active)
    e = d["entry"]
    obj = trace = None
    visible = []
    if e["status"] == "ok":
        m = e["owners"]["learned"]
        obj = e["drafts"][m]["geometry"]
        trace = g["proof"][m]["initial"]["correspondence"]
        codes = e["rules"]["learned"]
        if resolve(b["plans"]["independent"]) != codes:
            raise ValueError("Changed predictions")
        for j, (link, t) in enumerate(zip(trace, codes, strict=True)):
            if link["source"] != "gt_match" or not t or t[0] != "gather":
                continue
            a, z = link["gt"]
            kind, donor, r, l = truth[pair(a, z)]
            if kind == "gather" and int(tuple(a) != donor) == t[1]:
                visible.append((j, r, l))
    elif b["plans"]:
        raise ValueError("Unexpected prediction")
    return {
        "reference": reference_view,
        "matched": audit(b["plans"], visible, obj, truth, trace),
    }


def tables(rows):
    table = []
    for stage in ("reference", "matched"):
        for tag in ("all", "seen", "unseen", "other", "multi"):
            seq = [
                r[stage]
                for r in rows
                if tag in ("all", r["support"], r["gathers"])
                or (tag == "multi" and r[stage]["minimum"] > 1)
            ]
            if not seq:
                continue
            for m in METHODS:
                entries = [r["methods"][m] for r in seq]
                table.append(
                    dict(
                        support=tag,
                        stage=stage,
                        method=m,
                        n=len(seq),
                        active=sum(r["seams"] > 0 for r in seq),
                        seams=sum(r["seams"] for r in seq),
                        **{k: sum(z[k] for z in entries) for k in entries[0]},
                    )
                )
    for r in table:
        for k in table[-1]:
            r.setdefault(k, "")
    return {"scores.csv": table}


def run(paired, trained, refs, draw, grade, bound, out, first):
    dm, df = inputs(draw, "all", "draw_role_amount")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    bm, bf = inputs(bound, "all", "bind_generated_gathers")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and gm["refs"] == digest(refs)
        and dm["paired"] == digest(paired / "paired.json")
        and gm["source"] == bm["draw"] == digest(draw / "all/done.json")
        and bm["trained"] == digest(trained / "all/done.json")
    ):
        raise ValueError("Unpaired evidence")
    torch.set_num_threads(1)
    net = load(trained, paired)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "learn_gather_bindings",
                    "gather_parameter_groups",
                    "stitch_topology",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_coupled_images",
                    "draw_port_stream",
                )
            ),
            "grade": digest(grade / "all/done.json"),
            "bound": digest(bound / "all/done.json"),
            "refs": gm["refs"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_gather_bindings")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot, i)
        else:
            d, g, b = checked(draw, df, i), checked(grade, gf, i), checked(bound, bf, i)
            if not (
                g["design"] == ref["design_id"] and g["input"] == b["input"] == df[name]
            ):
                raise ValueError("Wrong source")
            row = dict(
                rank=i,
                source=stamp,
                support=g["support"],
                gathers=g["gathers"],
                **assess(ref, d, g, b, net),
            )
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "trained", "refs", "draw", "grade", "bound", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
