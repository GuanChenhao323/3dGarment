"""Grade additional resize permissions on fixed, independently checked proposals."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import PILOT, private
from predict_edit_mass import CAPS, READERS
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from screen_panel_edits import METRICS, accepts, counts, keys, lengths, resize
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "panel_screen": "screen_panel_edits",
    "permission_mass": "predict_edit_mass",
    "draw": "draw_conditional_links",
    "joint_ease": "attach_joint_ease",
}
MODES = {"main": 0.05, "strict": 0.01, "loose": 0.20, "side": 0.05}
METHODS = ("separate", *READERS, *(r + "_" + m for r in READERS for m in MODES))


def demands(base, lens, cut):
    if cut:
        return None
    required = []
    for i, op in enumerate(base):
        if accepts([op], lens):
            continue
        if op[0] == "gather":
            return None
        if op[0] != "seam_equal":
            raise ValueError("Invalid base")
        a, b = (lens[tuple(ref)] for ref in op[1:3])
        required.append((i, int(b > a), max(a, b), min(a, b)))
    return required


def support(mass, req):
    if req is None:
        return {k: 0 for k in MODES}
    amount = side = 0.0
    for i, j, d, r in req:
        bins = mass[i][j]
        if not 0 <= sum(bins) <= 1 + 1e-9 or min(bins) < 0:
            raise ValueError("Invalid support")
        side += max(0.0, 1 - sum(bins))
        amount += max(
            0.0,
            1 - sum(v for c, v in zip(CAPS, bins, strict=True) if d / (1 + c) - r <= 3),
        )
    return {k: int((side if k == "side" else amount) <= v) for k, v in MODES.items()}


def replay(d, sig):
    old = d["panel_screen"]
    pred = d["permission_mass"]
    if any(
        old["input"][k] != sig[k] or pred["input"][k] != sig[k]
        for k in ("draw", "joint_ease")
    ):
        raise ValueError("Unpaired parent")
    if not old["edits"]:
        return []
    b = d["draw"]
    entry = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = restore(parse_output(compact(obj), "geometry")[0], **entry["solution"]["step"])
    ops = {
        k: expand(obj, d["joint_ease"]["policies"][k]) for k in ("separate", *READERS)
    }
    base = ops["separate"]
    addresses = {v for t in keys(base) for v in t}
    out = []
    for item in old["edits"]:
        q = resize(p, item["panel"], item["axis"], item["sign"])
        lens = lengths(q, addresses)
        req = demands(base, lens, item["cut"])
        decisions = {
            k: int(not item["cut"] and accepts(v, lens)) for k, v in ops.items()
        }
        if any(v != item["approvals"][k] for k, v in decisions.items()) or decisions[
            "separate"
        ] != int(req == []):
            raise ValueError("Changed point decision")
        for k in READERS:
            flags = support(pred["mass"][k], req)
            if (
                not decisions["separate"]
                <= flags["strict"]
                <= flags["main"]
                <= flags["loose"]
                <= decisions[k]
                or flags["main"] > flags["side"]
            ):
                raise ValueError("Inconsistent acceptance")
            decisions.update({k + "_" + m: v for m, v in flags.items()})
        out.append({"approvals": decisions, "allowed": item["allowed"]})
    return out


def tables(rows):
    group = [r for r in rows if r["edits"]]
    graphs = [r["graph"] for r in group]
    scores = []
    pairs = []
    n = np.array([len(r["edits"]) for r in group])
    legal = sum(e["allowed"] for r in group for e in r["edits"])
    if len(rows) == 500 and (len(group), sum(n), legal) != (115, 2432, 555):
        raise ValueError("Missing proposals")
    rates = {}
    for k in METHODS:
        z = np.array([counts(r["edits"], k) for r in group])
        a, b, c = z.sum(axis=0)
        rates[k] = z / n[:, None]
        scores.append(
            {
                "method": k,
                "inputs": len(rows),
                "parents": len(n),
                "edits": int(sum(n)),
                "allowed": legal,
                "correct": legal - b,
                "false": a,
                "miss": b,
                "error": c,
                "mean_error_ppm": round(1e6 * rates[k][:, 2].mean()),
            }
        )
    for control in (
        "separate",
        "interval",
        "ease_count_main",
        "categorical_main",
        "interval_side",
        "measured_main",
        "histogram_main",
    ):
        v = rates["interval_main"] - rates[control]
        ci = interval(v)
        c = cluster(graphs, v) if len(set(graphs)) > 1 else None
        for j, m in enumerate(METRICS):
            pairs.append(
                {
                    "method": "interval_main",
                    "control": control,
                    "metric": m,
                    "parents": len(group),
                    "groups": len(set(graphs)),
                    "delta_ppm": ci[j, 0],
                    "lo_ppm": ci[j, 1],
                    "hi_ppm": ci[j, 2],
                    "graph_lo_ppm": c[j]["lo_ppm"] if c else "",
                    "graph_hi_ppm": c[j]["hi_ppm"] if c else "",
                    "passes": int(
                        c is not None
                        and ci[2, 2] < 0
                        and c[2]["hi_ppm"] < 0
                        and v[:, 0].sum() <= 0
                    ),
                }
            )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(root, first, published):
    private(root)
    out = root / "edit_support"
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    a, b = src["permission_mass"][0], src["panel_screen"][0]
    hashes = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if (
        a["paired"] != b["paired"]
        or a["plan"] != digest(Path("docs/edit-permission.md"))
        or any(
            a["sources"][k] != hashes[k] or b["sources"][k] != hashes[k]
            for k in ("draw", "joint_ease")
        )
    ):
        raise ValueError("Changed sources")
    meta = {
        "code": digest(Path(__file__)),
        "plan": a["plan"],
        "sources": hashes,
        "helpers": {**a["helpers"], **b["helpers"], **signature(SOURCES.values())},
    }
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed grade")
        rows = [checked(out, f, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != Path("reports/edit_support_" + k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Verified support tables")
        return
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        d = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        rows.append(
            {
                "rank": i,
                "input": sig,
                "graph": d["panel_screen"]["graph"],
                "edits": replay(d, sig),
            }
        )
        if i % 100 == 0:
            print("graded", i, flush=True)
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    saved = {}
    h = digest(out / "protocol.json")
    for r in rows:
        r["source"] = h
        i = r["rank"]
        if old and i in PILOT and checked(out, old, i) != r:
            raise ValueError("Changed pilot")
        name = f"case_{i:03d}.json"
        record_json(out / name, r)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["scores.csv"][:10]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
