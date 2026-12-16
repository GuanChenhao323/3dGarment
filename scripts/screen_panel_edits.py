"""Screen identical panel edits using the sealed programs and a ratio control."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from attach_joint_ease import ARMS
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "audit_ease": "audit_joint_ease",
    "draw": "draw_conditional_links",
    "garments": "verify_conditional_links",
    "joint_ease": "attach_joint_ease",
}
METHODS = (*ARMS, "proportional", "reject", "cuttable")
CONTROLS = ("separate", "proportional", "ease_count", "categorical", "lookup")
METRICS = ("false", "miss", "error")


def resize(p, name, axis, sign):
    q = p.copy()
    panel = q.panels[name]
    x = panel.vertices[:, axis]
    span = float(np.ptp(x))
    if span <= 0 or sign not in (-1, 1):
        raise ValueError("Invalid size edit")
    x[:] += sign * min(0.05, 20 / span) * (x - (x.min() + x.max()) / 2)
    panel.sync_edges()
    if not 0 < displacement(p, q) <= 10.00001:
        raise ValueError("Invalid budget")
    return q


def lengths(p, addresses):
    return {ref: float(p.edge(ref).length()) for ref in addresses}


def accepts(ops, lens):
    return all(
        seam_line_residual(
            o[0], lens[tuple(o[1])], lens[tuple(o[2])], o[3] if len(o) > 3 else None
        )
        <= 3
        for o in ops
    )


def ratios(keys, lens):
    ops = []
    for a, b in keys:
        if lens[a] < lens[b]:
            a, b = b, a
        ops.append(["gather", a, b, lens[a] / lens[b]])
    return ops


def keys(ops):
    return sorted(pair(*o[1:3]) for o in ops)


def proposals(p, programs):
    graph = sorted(pair(s.a, s.b) for s in p.stitches)
    if not graph or any(keys(ops) != graph for ops in programs.values()):
        raise ValueError("Different addresses")
    addresses = sorted({v for k in graph for v in k})
    base = lengths(p, addresses)
    policies = {**programs, "proportional": ratios(graph, base)}
    for name in sorted({a[0] for a in addresses}):
        for axis in (0, 1):
            for sign in (-1, 1):
                q = resize(p, name, axis, sign)
                cut = int(bool(failures(q, [name])))
                lens = lengths(q, addresses)
                approvals = {
                    k: int(not cut and accepts(ops, lens))
                    for k, ops in policies.items()
                }
                approvals.update(reject=0, cuttable=1 - cut)
                yield (
                    {
                        "panel": name,
                        "axis": axis,
                        "sign": sign,
                        "cut": cut,
                        "approvals": approvals,
                    },
                    lens,
                )


def verify(p, programs, oracle):
    # Materialize the full proposal list before scoring it.
    edits = list(proposals(p, programs))
    if (
        keys(oracle) != keys(programs["separate"])
        or failures(p)
        or not accepts(oracle, lengths(p, {v for k in keys(oracle) for v in k}))
    ):
        raise ValueError("Parent was not verified")
    return [
        dict(item, allowed=int(not item["cut"] and accepts(oracle, lens)))
        for item, lens in edits
    ]


def measure(d, sig):
    a = d["audit_ease"]
    g = d["garments"]
    if any(a["input"][k] != sig[k] for k in sig if k != "audit_ease"):
        raise ValueError("Different parents")
    ev = g["scores"]["joint"]
    if any(v["verified"] != ev["verified"] for v in a["scores"].values()):
        raise ValueError("Different eligibility")
    if not ev["verified"]:
        return []
    owner = d["draw"]["owners"]["joint"]
    entry = d["draw"]["drawings"][owner]["entries"]["separate"]
    obj = entry["drawing"]["geometry"]
    p = restore(parse_output(compact(obj), "geometry")[0], **entry["solution"]["step"])
    programs = {k: expand(obj, d["joint_ease"]["policies"][k]) for k in ARMS}
    oracle = g["proof"][owner]["initial"]["ops"]
    return verify(p, programs, oracle)


def counts(edits, k):
    false = sum(e["approvals"][k] and not e["allowed"] for e in edits)
    miss = sum(e["allowed"] and not e["approvals"][k] for e in edits)
    return [false, miss, false + miss]


def tables(rows):
    good = [r for r in rows if r["edits"]]
    if len(rows) == 500 and len(good) != 115:
        raise ValueError("Changed cohort")
    if not good:
        raise ValueError("No verified parent")
    scores = []
    pairs = []
    n = np.array([len(r["edits"]) for r in good])
    total = int(sum(n))
    legal = sum(e["allowed"] for r in good for e in r["edits"])
    cut = sum(e["cut"] for r in good for e in r["edits"])
    rates = {}
    for k in METHODS:
        z = np.array([counts(r["edits"], k) for r in good])
        rates[k] = z / n[:, None]
        approved = legal - int(z[:, 1].sum())
        scores.append(
            dict(
                method=k,
                inputs=len(rows),
                parents=len(good),
                edits=total,
                cut=cut,
                allowed=legal,
                correct_approvals=approved,
                **dict(zip(METRICS, z.sum(axis=0), strict=True)),
                **{
                    f + "_ppm": round(1e6 * t)
                    for f, t in zip(METRICS, rates[k].mean(axis=0), strict=True)
                },
            )
        )
    labels = [r["graph"] for r in good]
    for b in CONTROLS:
        v = rates["interval"] - rates[b]
        ci = interval(v)
        cl = cluster(labels, v) if len(set(labels)) > 1 else None
        for j, m in enumerate(METRICS):
            pairs.append(
                {
                    "method": "interval",
                    "control": b,
                    "metric": m,
                    "parents": len(good),
                    "better": int(sum(v[:, j] < 0)),
                    "worse": int(sum(v[:, j] > 0)),
                    "groups": len(set(labels)),
                    "delta_ppm": ci[j, 0],
                    "lo_ppm": ci[j, 1],
                    "hi_ppm": ci[j, 2],
                    "graph_lo_ppm": cl[j]["lo_ppm"] if cl else "",
                    "graph_hi_ppm": cl[j]["hi_ppm"] if cl else "",
                    "gate": int(
                        cl is not None
                        and v[:, 0].sum() <= 0
                        and ci[2, 2] < 0
                        and cl[2]["hi_ppm"] < 0
                    ),
                }
            )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(root, paired, refs, first, published):
    private(root)
    out = root / "panel_screen"
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    a = src["audit_ease"][0]
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    if (
        a["paired"] != digest(paired / "paired.json")
        or a["refs"] != digest(refs)
        or any(a["sources"][k] != v for k, v in hashes.items() if k != "audit_ease")
    ):
        raise ValueError("Mixed sources")
    meta = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/panel-edit-screen.md")),
        "sources": hashes,
        "paired": a["paired"],
        "refs": a["refs"],
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "guard_cut_geometry",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                )
            ),
        },
    }
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Changed inputs")
        rows = [checked(out, f, i) for i in range(1, 501)]
        for k, v in tables(rows).items():
            if (
                render(v) != (out / "all" / k).read_bytes()
                or render(v) != Path("reports/panel_screen_" + k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Verified panel screen")
        return
    truth = cohort(paired, refs)
    old = None if first else inputs(out, "first", Path(__file__).stem)[1]
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        d = {k: checked(root / k, f, i) for k, (_, f) in src.items()}
        edits = measure(d, sig)
        graph = structure(json.loads(truth[i - 1]["geometry_text"]))
        rows.append(
            {
                "rank": i,
                "input": sig,
                "edits": edits,
                "graph": hashlib.sha256(repr(contour_key(*graph)).encode()).hexdigest(),
            }
        )
        if i % 50 == 0:
            print("checked", i, flush=True)
    data = tables(rows)
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    saved = {}
    for r in rows:
        r["source"] = h
        i = r["rank"]
        if old and i in PILOT and checked(out, old, i) != r:
            raise ValueError("Changed pilot")
        name = f"case_{i:03d}.json"
        record_json(out / name, r)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, data)
    print(render(data["scores.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
