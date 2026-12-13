"""Trace threshold crossings between predicted lengths, realized donors and final curves."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

ARMS = ("base", "individual", "shared")


def evaluate(e, ops, before, old):
    geom = e["drawing"]["geometry"]
    q = restore(parse_output(compact(geom), "geometry")[0], **e["solution"]["step"])
    idx = {pair(*s[:2]): (i, s) for i, s in enumerate(geom["stitches"])}
    rows = []
    for j, o in enumerate(ops):
        i, s = idx[pair(*o[1:3])]
        r = e["rules"][i]
        if o[0] != "gather" or not r or tuple(s[r[1]]) != tuple(o[1]):
            continue
        diff = abs(1 / o[3] - 1 / r[2])
        x = before[i][r[1]] * diff
        y = q.edge(tuple(o[1])).length() * diff
        z = residual(q, o)
        rows.append(
            {
                "j": j,
                "modal": int(o[3] == 1.1),
                "started_modal": int(old[i][2] == 1.1),
                "draft": int(x > 3),
                "realized": int(y > 3),
                "actual": int(z > 3),
                "draft_nm": round(1e6 * x),
                "realized_nm": round(1e6 * y),
                "actual_nm": round(1e6 * z),
            }
        )
    return rows


def report(rows):
    table = []
    for m in ARMS:
        for subset in ("all", "modal", "other", "loss"):
            v = [
                s
                for r in rows
                if subset != "loss" or r["lost"][m]
                for s in r["values"][m]
                if subset in ("all", "loss") or s["modal"] == (subset == "modal")
            ]
            if not v:
                continue
            bad = [s for s in v if s["actual"]]
            table.append(
                {
                    "support": "total",
                    "n": len(rows),
                    "method": m,
                    "subset": subset,
                    "matched": len(v),
                    "draft": sum(s["draft"] for s in v),
                    "realized": sum(s["realized"] for s in v),
                    "actual": len(bad),
                    "bad_modal": sum(s["modal"] for s in bad),
                    "bad_started_modal": sum(s["started_modal"] for s in bad),
                    "min_bad_nm": min((s["actual_nm"] for s in bad), default=0),
                    "max_bad_nm": max((s["actual_nm"] for s in bad), default=0),
                    **{
                        a + "_new": sum(not s[a] and s[b] for s in v)
                        for a, b in (("draft", "realized"), ("realized", "actual"))
                    },
                    **{
                        a + "_gone": sum(s[a] and not s[b] for s in v)
                        for a, b in (("draft", "realized"), ("realized", "actual"))
                    },
                }
            )
    return {"motion.csv": table}


def run(draw, grade, vec, base, before, original, out, first):
    roots = (draw, grade, vec, base, before, original)
    names = (
        "draw_feed_interval",
        "grade_feed_interval",
        "draw_panel_vectors",
        "draw_signed_feed",
        "grade_panel_vectors",
        "grade_signed_feed",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if not out.resolve().is_relative_to(Path.home().resolve()) or meta[1]["inputs"] != [
        digest(p / "protocol.json") for p in (draw, base, before, original)
    ]:
        raise ValueError("Wrong study")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "score_stitch_program",
                    "compare_visible_repairs",
                    "free_boundary_lengths",
                    "solve_local_seam_graph",
                )
            ),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        d, g, v, b, t, o = [
            checked(root, k, i) for root, k in zip(roots, h, strict=True)
        ]
        hashes = [a[name] for a in h]
        if g["input"] != [hashes[0], *hashes[3:]] or d["input"][1:3] != [
            hashes[2],
            hashes[3],
        ]:
            raise ValueError("Unpaired case")
        sc = g["scores"]
        vals = {}
        if sc["base"]["valid"]:
            block = b["paths"]["plain"]
            key = block["owners"]["separate"]
            e = block["entries"][key]
            anchor = t["proof"]["late"] if key == "prior" else o["proof"]["plain"][key]
            ops = anchor["initial"]["ops"]
            for m in ARMS:
                k = d["owners"].get(m, "base")
                if k != m:
                    vals[m] = vals[k]
                    continue
                a = e if m == "base" else d["entries"][m]
                vals[m] = evaluate(a, ops, v["drafts"]["free"]["before"], e["rules"])
                if [x["j"] for x in vals[m]] != [x["j"] for x in vals["base"]] or sum(
                    1 - s["actual"] for s in vals[m]
                ) != sc[m]["useful"]:
                    raise ValueError("Different matched gathers")
        else:
            vals = {m: [] for m in ARMS}
        lost = {m: sc["base"]["verified"] * (1 - sc[m]["verified"]) for m in ARMS}
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            "lost": lost,
            "values": vals,
        }
        rows.append(row)
        record_json(out / name, row)
        files[name] = digest(out / name)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "grade", "vec", "base", "before", "original", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
