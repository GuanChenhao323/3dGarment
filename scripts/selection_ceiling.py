"""Bound gains from picking one of the frozen schedules for each design."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_cone import matching
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from select_construction import SETS, fallback
from summarize_supported import SOURCES as MERGE
from summarize_supported import join

SOURCES = {**MERGE, "construction_choice": "select_construction"}
FIELDS = (
    "complete",
    "directed",
    "verified",
    "joint",
    "full_rule",
    "self_pass",
    "t1_fail",
    "t2",
    "strict",
    "iou_ppm",
    "f1_ppm",
)
METRICS = (
    "complete",
    "directed",
    "verified",
    "joint",
    "full_rule",
    "self_pass",
    "t2",
    "strict",
)


def evaluate(fresh, old, s, p, c, sig):
    if any(sig[k] != v for k, v in c["input"].items()):
        raise ValueError("Wrong drawing")
    row = join(fresh, old, s, p, sig)
    result = {}
    for k in SETS["all"]:
        if k not in row["scores"]:
            row["scores"][k] = old["scores"][k]
            row["proof"][k] = old["proof"][k]
        z = row["scores"][k]
        q = c["checks"][k]
        if (q["valid"], q["clean"], q["own"]) != (
            z["valid"],
            z["valid"] * (1 - z["t1_fail"]),
            z["self_pass"],
        ) or q["eligible"] < z["joint"]:
            raise ValueError("Different geometry")
        result[k] = {m: z[m] for m in FIELDS}
    maps = {k: matching(row, k) for k in result}
    info = {}
    for t, arms in SETS.items():
        k = c["choice"][t]
        if (
            fallback(arms, c["checks"]) != k
            or result[k]["joint"] < result["no_ease"]["joint"]
        ):
            raise ValueError("Incorrect fallback")
        same = any(result[m]["joint"] and maps[m] == maps[k] for m in arms)
        info[t] = {"choice": k, "same": int(same)}
    return {"tags": old["tags"], "scores": result, "sets": info}


def summarize(group, tag, name, arms):
    picked = [r["sets"][name]["choice"] for r in group]
    data = [r["scores"] for r in group]
    selected = [z[k] for z, k in zip(data, picked, strict=True)]
    ceilings = []
    for m in METRICS:
        counts = {k: sum(z[k][m] for z in data) for k in arms}
        best = max(counts, key=counts.get)
        union = sum(any(z[k][m] for k in arms) for z in data)
        common = sum(all(z[k][m] for k in arms) for z in data)
        score = sum(z[m] for z in selected)
        if not common <= score <= union:
            raise ValueError("Invalid bound")
        ceilings.append(
            {
                "support": tag,
                "menu": name,
                "metric": m,
                "n": len(group),
                "common": common,
                "no_ease": counts["no_ease"],
                "best": best,
                "best_count": counts[best],
                "fallback": score,
                "union": union,
                "beyond_best": union - counts[best],
                "beyond_fallback": union - score,
            }
        )
    a = next(x for x in ceilings if x["metric"] == "joint")
    same = sum(
        r["sets"][name]["same"] and not z["joint"]
        for z, r in zip(selected, group, strict=True)
    )
    if same > a["beyond_fallback"]:
        raise ValueError("Wrong opportunity")
    f = {
        "support": tag,
        "menu": name,
        "n": len(group),
        "changed": sum(k != "no_ease" for k in picked),
        "same_available": same,
        "different_only": a["beyond_fallback"] - same,
        **{m: sum(z[m] for z in selected) for m in FIELDS},
    }
    for m in ("iou_ppm", "f1_ppm"):
        f[m] = round(f[m] / len(group))
    return ceilings, f


def tables(rows):
    bounds = []
    choices = []
    for tag, n in (("all", 500), ("unseen", 111)):
        group = [r for r in rows if tag in r["tags"]]
        if len(group) != n:
            raise ValueError("Missing images")
        for name, arms in SETS.items():
            b, c = summarize(group, tag, name, arms)
            bounds.extend(b)
            choices.append(c)
    a = next(
        z
        for z in bounds
        if z["support"] == z["menu"] == "all" and z["metric"] == "joint"
    )
    gate = {"gap_best": a["beyond_best"], "gap_fallback": a["beyond_fallback"]}
    gate["consider"] = int(min(gate.values()) >= 5)
    return {
        "selection_bounds.csv": bounds,
        "selection_choices.csv": choices,
        "selection_gate.csv": [gate],
    }


def run(root, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in SOURCES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["construction_choice"][0]
    if (
        m["plan"] != digest(Path("docs/selection-ceiling.md"))
        or any(h[k] != v for k, v in m["sources"].items())
        or h["supported_rematch"]
        != "4d834e5aa83d7d2836802efe6a5b4a5d7328dca4500ed314993f5dfbcdd046a5"
    ):
        raise ValueError("Wrong study")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": m["plan"],
        "sources": h,
        "helpers": {
            **m["helpers"],
            **src["supported_rematch"][0]["helpers"],
            **signature((*SOURCES.values(), "summarize_supported", "grade_cone")),
        },
    }
    out = root / "selection_ceiling"
    if published:
        old, files = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, files, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed bounds")
        print("Verified schedule ceilings")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        rows.append({"rank": i, "input": sig, **evaluate(*items, sig)})
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    if not first:
        print(render(t["selection_gate.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
