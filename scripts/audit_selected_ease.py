"""Disentangle collateral damage and direct rule errors in the confidence gate."""

import argparse
import csv
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_selected_ease import report
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from select_ease import CUT
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def kind(a, b):
    if a[0] != b[0]:
        return "type"
    if a[0] == "seam_equal":
        return "same"
    if tuple(a[1]) != tuple(b[1]):
        return "side"
    if abs(a[3] - b[3]) > 1e-9:
        return "amount"
    return "same"


def explain(m, p, d, r, s, g):
    a, b = [g["values"][m + "_" + key] for key in ("zero", "gate")]
    out = {
        "gain": int(b["verified"] > a["verified"]),
        "loss": int(b["verified"] < a["verified"]),
        "exact_gain": int(b["verified"] > a["verified"] and b["exact_verified"]),
        "gain_with_new_use": int(b["verified"] > a["verified"] and b["new_use"] > 0),
        "gain_repaired": int(b["verified"] > a["verified"] and b["fix"] > 0),
    }
    harms = []
    if b["harm"]:
        z = d["entries"][d["owners"][m]]
        obj = z["free"]["geometry"]
        base = parse_output(compact(obj), "geometry")[0]
        x = restore(base, **z["solutions"]["program"]["step"])
        y = restore(base, **s["arms"][m]["solutions"]["gate"]["step"])
        proof = r["proof"][m]
        if "reuse" in proof:
            proof = r["proof"][proof["reuse"]]
        conf = s["arms"][m]["confidence"]
        ops = expand(obj, p["pair"][m])
        calls = {pair(*o[1:3]): (o, c) for o, c in zip(ops, conf, strict=True)}
        changed = {
            e[0]
            for o, c in calls.values()
            if o[0] == "ease" and c >= CUT
            for e in o[1:3]
        }
        for j, ref in enumerate(proof["initial"]["ops"]):
            if not residual(x, ref) <= 3 < residual(y, ref):
                continue
            guess, prob = calls[pair(*ref[1:3])]
            group = "other"
            active = guess
            if guess[0] == "ease":
                group = "accepted" if prob >= CUT else "rejected"
                if group == "rejected":
                    active = ["seam_equal", *guess[1:3]]
            harms.append(
                {
                    "index": j,
                    "subset": group,
                    "disagreement": kind(active, ref),
                    "gather": int(active[0] == "gather"),
                    "true_gather": int(ref[0] == "gather"),
                    "shared_panel": int(any(k[0] in changed for k in ref[1:3])),
                    "from_pass": int(residual(x, active) <= 3),
                    "to_pass": int(residual(y, active) <= 3),
                    "already_failing": int(
                        residual(x, active) > 3 and residual(y, active) > 3
                    ),
                }
            )
    if (
        len(harms) != b["harm"]
        or sum(h["subset"] == "other" for h in harms) != b["collateral"]
    ):
        raise ValueError("Not all harms attributed")
    return {"decisions": out, "harms": harms}


def tables(rows):
    data = []
    effects = []
    for m in ARMS:
        seq = [r[m] for r in rows]
        effects.append(
            {
                "support": "total",
                "method": m,
                "n": len(rows),
                **{k: sum(r["decisions"][k] for r in seq) for k in seq[0]["decisions"]},
            }
        )
        for group in ("other", "accepted", "rejected"):
            issues = [h for v in seq for h in v["harms"] if h["subset"] == group]
            data.append(
                {
                    "support": "total",
                    "method": m,
                    "subset": group,
                    "n": len(rows),
                    "harms": len(issues),
                    **{
                        k: sum(h["disagreement"] == k for h in issues)
                        for k in ("type", "side", "amount", "same")
                    },
                    **{
                        k: sum(h[k] for h in issues)
                        for k in (
                            "gather",
                            "true_gather",
                            "shared_panel",
                            "from_pass",
                            "to_pass",
                            "already_failing",
                        )
                    },
                }
            )
    return {"harm.csv": data, "decisions.csv": effects}


def run(pred, draw, endpoint, selected, grade, out, first):
    part = "first" if first else "all"
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (endpoint, "check_completed_pairs"),
        (selected, "select_ease"),
        (grade, "grade_selected_ease"),
    ]
    meta, files = zip(*(inputs(z, part, m) for z, m in args), strict=True)
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[-1]["helpers"], **signature(tuple(m for _, m in args))},
            "source": digest(grade / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    sealed = {}
    rows = []
    evidence = []
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        records = [checked(z, h, i) for (z, _), h in zip(args, files, strict=True)]
        g = records[-1]
        if [g["input"][j] for j in (0, 1, 3, 4)] != [h[f.name] for h in files[:-1]]:
            raise ValueError("Different inputs")
        results = {m: explain(m, *records) for m in ARMS}
        record_json(
            f,
            {
                "rank": i,
                "source": stamp,
                "input": files[-1][f.name],
                "results": results,
            },
        )
        sealed[f.name] = digest(f)
        evidence.append(results)
        del g["proof"]
        rows.append(g)
    for name, table in report(rows).items():
        with (grade / part / name).open() as stream:
            if list(csv.DictReader(stream)) != [
                {k: str(v) for k, v in r.items()} for r in table
            ]:
                raise ValueError("Wrong table")
    finish(out, part, sealed, tables(evidence))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "draw", "endpoint", "selected", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
