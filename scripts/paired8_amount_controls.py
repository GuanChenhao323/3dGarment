"""Compare same-address amount sources without requiring successful instruction recovery."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from paired8_assembly import EDIT
from paired8_edit import failures, solve_local
from paired8_precision import SOURCE
from paired8_transfer import (
    displacement,
    flags,
    load_sources,
    parse_output,
    private,
    reconstruct,
    residual,
    survivors,
)
from predict_stitch_program import digest, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact

ARMS = ("measured", "minimum", "default", "procedure", "emitted")


def offer(parent, lookup, j, sides, ratio):
    # The caller supplies the oriented edit handles. No reference value is accepted.
    if len(sides) != 3 or sides[0] != "gather" or ratio <= 0:
        raise ValueError("Invalid edit")
    minimum = max(ratio, 1.1)
    choices = {"measured": ratio, "minimum": minimum, "default": 1.1}
    fallback = dict.fromkeys(ARMS, 0)
    for name, ops in (("procedure", lookup), ("emitted", parent)):
        v = ops[j]
        if pair(*v[1:3]) != pair(*sides[1:3]):
            raise ValueError("Address drift")
        if compact(v[:3]) == compact(sides):
            choices[name] = v[3]
        else:
            choices[name] = minimum
            fallback[name] = 1
    return choices, fallback


def execute(p, parent, j, sides, values):
    cache = {}
    result = {}
    for k, r in values.items():
        if r not in cache:
            ops = parent.copy()
            ops[j] = [*sides, 1.05 * r]
            try:
                q = solve_local(p, ops)
                if displacement(p, q) > 10.00001:
                    raise ValueError("Movement budget")
            except (ArithmeticError, RuntimeError, np.linalg.LinAlgError):
                q = None
            cache[r] = q
        result[k] = cache[r]
    return result


def grade(q, truth, j):
    if q is None:
        return {"failed": 1, "target": 0, "whole": 0, "harm": 0, "cut": 0, "um": 0}
    vals = [residual(q, v) for v in truth]
    harm = int(any(x > 3 for i, x in enumerate(vals) if i != j))
    cut = int(bool(failures(q)))
    target = int(vals[j] <= 3)
    return {
        "failed": 0,
        "target": target,
        "whole": target * (1 - harm) * (1 - cut),
        "harm": harm,
        "cut": cut,
        "um": round(1000 * vals[j]),
    }


def trial(shape, lookup, j):
    p, ops, t, _ = shape
    sides = t[j][:3]
    a, b = (p.edge(tuple(x)).length() for x in sides[1:3])
    values, fallback = offer(ops, lookup, j, sides, a / b)
    revised = execute(p, ops, j, sides, values)
    truth = t.copy()
    truth[j] = [*sides, 1.05 * t[j][3]]
    scores = {}
    for k, q in revised.items():
        scores[k] = {
            **grade(q, truth, j),
            "fallback": fallback[k],
            "same": int(abs(values[k] - values["emitted"]) < 1e-10),
        }
    return {
        "target": j,
        "needed": int(residual(p, truth[j]) > 3),
        "amounts": values,
        "scores": scores,
    }


def tables(rows):
    out = []
    pairs = []
    for tag, part in (
        ("all", rows),
        ("needed", [r for r in rows if r["needed"]]),
        ("old_gain", [r for r in rows if r["gain"]]),
    ):
        for k in ARMS:
            v = [r["scores"][k] for r in part]
            out.append(
                {
                    "support": tag,
                    "arm": k,
                    "scheduled": 500,
                    "verified": 76,
                    "eligible": len(rows),
                    "n": len(v),
                    "earlier": sum(r["same_target"] for r in part),
                    **{m: sum(x[m] for x in v) for m in rows[0]["scores"][k]},
                }
            )
            if k != "emitted":
                x = [
                    (r["scores"]["emitted"]["whole"], r["scores"][k]["whole"])
                    for r in part
                ]
                pairs.append(
                    {
                        "support": tag,
                        "vs": k,
                        "both": x.count((1, 1)),
                        "gain": x.count((1, 0)),
                        "loss": x.count((0, 1)),
                        "neither": x.count((0, 0)),
                    }
                )
    s = {z["arm"]: z["whole"] for z in out if z["support"] == "all"}
    decision = int(
        all(s["emitted"] > s[k] for k in ("procedure", "minimum", "default"))
    )
    return {
        "amount_control_scores.csv": out,
        "amount_control_pairs.csv": pairs,
        "amount_control_gate.csv": [{"advance": decision}],
    }


def run(val, adr, refs, root, first, published):
    private(root)
    transfer = root / "paired8_transfer"
    edit = root / "paired8_edit_json"
    m, f = inputs(transfer, "all", "paired8_transfer")
    e, h = inputs(edit, "all", "paired8_edit")
    hashes, get, raw, cases, texts, truth = load_sources(val, adr, refs)
    if (
        digest(transfer / "all/done.json") != SOURCE
        or digest(edit / "all/done.json") != EDIT
        or hashes != m["sources"]
        or any(
            digest(Path("sewable") / (k + ".py")) != v for k, v in m["modules"].items()
        )
    ):
        raise ValueError("Input drift")
    eligible = []
    verified = 0
    for i in range(1, 501):
        r = checked(transfer, f, i)["outputs"].get("program_emitted")
        if flags(r)["retained"]:
            verified += 1
            if "gather" in r["types"]:
                eligible.append(i)
    if verified != 76 or not set(e["selected"]) <= set(eligible):
        raise ValueError("Wrong parents")
    old = {r["parent"]: r for r in (checked(edit, h, i) for i in range(1, 15))}
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(Path("docs/paired8-edit-controls.md")),
        "source": EDIT,
        "helpers": {**e["helpers"], **signature(("paired8_edit", "paired8_assembly"))},
        "eligible": eligible,
    }
    out = root / "paired8_controls"
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, idx, j + 1) for j in range(len(eligible))])
        if prev != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published controls changed")
        print("Verified same-address edit controls")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    files = {}
    rows = []
    for rank, i in enumerate(eligible[:1] if first else eligible, 1):
        d, g, sig = get(i)
        src = checked(transfer, f, i)
        if sig != src["input"]:
            raise ValueError("Parent drift")
        shape = survivors(i, d, g, raw, cases[i - 1], texts, truth[i - 1])[
            "program_emitted"
        ]
        base = parse_output(texts["program"][i - 1], "program")[0]
        _, lookup = reconstruct(base, d["drawings"]["program"]["variants"], "procedure")
        j = next(z for z, t in enumerate(shape[2]) if t[0] == "gather")
        row = trial(shape, lookup, j)
        same = int(i in old and old[i]["target"] == j)
        gain = 0
        if same:
            for k in ("emitted", "measured"):
                previous = old[i]["methods"][k]["values"]
                z = row["scores"][k]
                if (
                    z["whole"] != previous["analytic"]
                    or z["um"] != previous["target_um"]
                ):
                    raise ValueError("Changed edit")
            gain = int(
                row["scores"]["emitted"]["whole"] > row["scores"]["measured"]["whole"]
            )
        row.update(
            parent=i,
            rank=rank,
            same_target=same,
            gain=gain,
            source=digest(out / "protocol.json"),
            input=f[f"case_{i:03d}.json"],
        )
        if pilot and rank == 1 and row != checked(out, pilot, rank):
            raise ValueError("Pilot changed")
        name = f"case_{rank:03d}.json"
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
