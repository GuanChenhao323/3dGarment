"""Inspect learned chord errors and reference lengths without reassigning a panel."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_visible_repairs import pair
from guard_cut_geometry import failures
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import boundary_swaps as swap
from experiments.structure import draw_chord_frame as src
from experiments.structure import draw_novel_counts as model
from sewable.gen.stitch_program import compact

SPEC = Path("docs/chord-transfer.md")
STUDY = "chord_transfer"
ARCHIVES = {
    src.STUDY: "6f2273bc412437c2881f227edc28282b80f878146dcadaaeab0c96ed7dbdf213",
    swap.STUDY: "616dcc81b9514f36f3e7eb7eb27a63ca6f9406c33a4f64ca41b237b4fdea3c5f",
    "draw": swap.ARCHIVES["draw"],
}
MEASURES = ("axial", "cross", "frame", "chord", "vertex")


def errors(p, g, table):
    starts = []
    truth = []
    nxt = []
    for name, panel in p.panels.items():
        a = swap.points(panel)
        b = np.array([g.edge(table[name, j]).pts[0] for j in range(len(a))])
        start = len(nxt)
        nxt.extend([start + (i + 1) % len(a) for i in range(len(a))])
        starts.extend(a - a.mean(0))
        truth.extend(b - b.mean(0))
    x, y = (torch.from_numpy(np.asarray(arr)) for arr in (starts, truth))
    cost = src.fit_frame.penalties(x, (y / 120).asinh(), torch.tensor(nxt))
    delta = x - y
    result = {k: float(v) for k, v in cost.items()}
    result.update(
        chord=float((delta[nxt] - delta).norm(dim=1).mean()),
        vertex=float(delta.norm(dim=1).mean()),
    )
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Invalid distances")
    return result


def measure(p, g, table, ops):
    flags = [int(residual(p, o) > 3.0) for o in ops]
    cut = int(bool(failures(p)))
    return {
        **errors(p, g, table),
        "flags": flags,
        "over": sum(flags),
        "length": int(not any(flags)),
        "ready": int(not cut and not any(flags)),
        "cut": cut,
    }


def fixed(stitches, table, truth):
    ops = []
    seen = set()
    for s in stitches:
        a, b = tuple(s.a), tuple(s.b)
        x, y = table[a], table[b]
        key = pair(x, y)
        kind, donor, value, _ = truth[key]
        if key in seen or donor not in key:
            raise ValueError("Invalid directed match")
        seen.add(key)
        if y == donor:
            a, b = b, a
        ops.append([kind, a, b] + ([] if kind == "seam_equal" else [value]))
    if not seen or seen != set(truth):
        raise ValueError("Incomplete witness")
    return ops


def evaluate(items, sig, ref):
    new, swaprow, b = items
    if new["input"][2] != sig[2] or swaprow["input"][1] != sig[2]:
        raise ValueError("Changed parent")
    if "image" not in swaprow["results"]:
        return {"eligible": 0}
    witness = swaprow["results"]["image"]
    table = {tuple(a): tuple(b) for a, b in witness["witness"]}
    base = b["drawings"][b["owners"]["joint"]]["entries"]["separate"]
    p = parse_output(compact(base["drawing"]["geometry"]), "geometry")[0]
    g, commands = reference(ref)
    ops = fixed(p.stitches, table, expected(g, commands))
    stages = {"initial": {}, "solved": {}}
    for k, e in {"free": base, **new["entries"]}.items():
        src.unchanged(base["drawing"], e["drawing"])
        if e["rules"] != base["rules"]:
            raise ValueError("Request drift")
        if e["drawing"]["status"] != "ok":
            continue
        z = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
        stages["initial"][k] = measure(z, g, table, ops)
        if e["solution"].get("step") is not None:
            q = model.match.restore(z, **e["solution"]["step"])
            stages["solved"][k] = measure(q, g, table, ops)
    return {
        "eligible": 1,
        "image": swaprow["novel"],
        "miss": 1 - witness["scores"]["raw"]["complete"],
        "stages": stages,
    }


def tables(rows):
    results = []
    pairs = []
    for group, n in (("eligible", 177), ("miss", 59), ("image", 4)):
        for stage in ("initial", "solved"):
            sub = [r["stages"][stage] for r in rows if r.get(group)]
            common = [z for z in sub if set(z) == set(src.ARMS)]
            if len(sub) != n or not common:
                raise ValueError("Bad population")
            for k in src.ARMS:
                head = {
                    "group": group,
                    "stage": stage,
                    "n": n,
                    "common": len(common),
                    "arm": k,
                }
                available = [z[k] for z in sub if k in z]
                values = [z[k] for z in common]
                means = {
                    m + "_micro": round(1e6 * np.mean([z[m] for z in values]))
                    for m in MEASURES
                }
                totals = {
                    m: sum(z[m] for z in available)
                    for m in ("over", "length", "ready", "cut")
                }
                results.append(
                    {
                        **head,
                        "valid": len(available),
                        "seams": sum(len(z["flags"]) for z in available),
                        **means,
                        **totals,
                    }
                )
                if k == "free":
                    continue
                y = np.array(
                    [
                        [r[k][m] - r["free"][m] for m in ("frame", "over")]
                        for r in common
                    ]
                )
                ci = interval(y) if len(common) >= 10 else None
                changes = [
                    a - b
                    for r in common
                    for a, b in zip(r[k]["flags"], r["free"]["flags"], strict=True)
                ]
                for j, m in enumerate(("frame", "over")):
                    pairs.append(
                        {
                            **head,
                            "metric": m,
                            "delta_micro": round(y[:, j].mean() * 1e6),
                            "low": ci[j, 1] if ci is not None else "na",
                            "high": ci[j, 2] if ci is not None else "na",
                            "fixed": changes.count(-1),
                            "broken": changes.count(1),
                        }
                    )
    return {"chord_transfer.csv": results, "chord_transfer_pairs.csv": pairs}


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    arc = [(root / k, old.bind(root / k, h)) for k, h in ARCHIVES.items()]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "fit": old.digest(Path(src.fit_frame.__file__)),
        "swap": old.digest(Path(swap.__file__)),
        "draw": old.digest(Path(src.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Stale protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [f[f"case_{i:03d}.json"] for _, f in arc]
            items = [old.checked(path, f, i) for path, f in arc]
            z = evaluate(items, sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
