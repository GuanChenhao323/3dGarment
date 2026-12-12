"""Locate conflicts between a predicted rule and a reference gather within the projection budget."""

import argparse
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from direct_vertex_control import signatures
from draw_port_stream import archive, checked
from free_boundary_lengths import restore
from grade_port_stream import score_archive
from grade_stitch_vertex import sealed
from metric_policy_factorial import restrict
from minimum_seam_radius import individual
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from solve_stitch_vertex import RULES
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand

ROLES = ("plain", "reverse", "forward")
CAUSES = ("geometry", "prediction", "conflict", "overlap")
KEYS = (
    "n",
    "raw_over",
    "over",
    "fixed",
    "harmed",
    "self_over",
    "self_only",
    "reference_only",
    "gained_equal",
    "lost_equal",
    *CAUSES,
)


def strip(op, a):
    """Write the allowed interval of the receiving edge as slope times A plus or minus width."""
    if op[0] == "seam_equal":
        return "plain", (1.0, 3.0)
    if op[0] != "gather" or op[3] <= 0:
        raise ValueError("Unexpected operation")
    if tuple(a) == tuple(op[1]):
        return "forward", (1 / op[3], 3.0)
    if tuple(a) == tuple(op[2]):
        return "reverse", (op[3], 3.0 * op[3])
    raise ValueError("Wrong address")


def possible(a, b, *bands):
    # Every lower line in B must be below every upper line at one common A.
    low, high = a
    lower = [(0, b[0])] + [(s, -w) for s, w in bands]
    upper = [(0, b[1])] + [(s, w) for s, w in bands]
    for m, c in lower:
        for n, d in upper:
            slope = m - n
            room = d - c + 1e-6
            if slope > 0:
                high = min(high, room / slope)
            elif slope < 0:
                low = max(low, room / slope)
            elif room < 0:
                return False
    return bool(low <= high)


def classify(a, b, ref, pred):
    if not possible(a, b, ref):
        return "geometry"
    if not possible(a, b, pred):
        return "prediction"
    if not possible(a, b, ref, pred):
        return "conflict"
    return "overlap"


def outcome(raw, bad, own, equal, category):
    if (
        (category == "geometry" and not bad)
        or (category == "prediction" and not own)
        or (category == "conflict" and not bad and not own)
    ):
        raise ValueError("Contradicted interval certificate")
    return {
        "n": 1,
        "raw_over": int(raw),
        "over": int(bad),
        "fixed": int(raw and not bad),
        "harmed": int(bad and not raw),
        "self_over": int(own),
        "self_only": int(bad and not own),
        "reference_only": int(own and not bad),
        "gained_equal": int(equal and not bad),
        "lost_equal": int(not equal and bad),
        **{k: int(k == category and bad) for k in CAUSES},
    }


def audit(entry, rules, r):
    tr = r["proof"]["direct"]["initial"]
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = tr["ops"]
    z = r["direct"]
    if (
        not z["valid"]
        or len(ops) != z["matched"]
        or sorted(compare(p, ops)) != tr["bad"]
    ):
        raise ValueError("Raw match changed")
    active = {
        k: {pair(*op[1:3]): op for op in expand(obj, restrict(rules[k]))}
        for k in ("program", "measured")
    }
    outputs = {k: restore(p, **entry["solutions"][k]["step"]) for k in RULES}
    if len(compare(outputs["program"], ops)) != z["over"]:
        raise ValueError("Replayed output differs")
    rows = []
    for j, op in enumerate(ops):
        if op[0] != "gather":
            continue
        a, b = (individual(p.edge(tuple(h)), 10.0)[1] for h in op[1:3])
        _, ref = strip(op, op[1])
        key = pair(*op[1:3])
        equal = residual(outputs["equal"], op) > 3
        for k, q in outputs.items():
            policy = ["seam_equal", *key] if k == "equal" else active[k][key]
            role, band = strip(policy, op[1])
            category = classify(a, b, ref, band)
            counts = outcome(
                j in tr["bad"],
                residual(q, op) > 3,
                residual(q, policy) > 3,
                equal,
                category,
            )
            rows.append(
                {"index": j, "rule": k, "role": role, "category": category, **counts}
            )
    return rows


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for subset in ("all", "complete"):
            cases = [r for r in g if subset == "all" or r["complete"]]
            for k in RULES:
                for role in ("all", *ROLES):
                    if k == "equal" and role != "all":
                        continue
                    counts = Counter()
                    designs = 0
                    for r in cases:
                        events = [
                            e
                            for e in r["events"]
                            if e["rule"] == k and (role == "all" or role == e["role"])
                        ]
                        designs += int(bool(events))
                        for e in events:
                            counts.update({j: e[j] for j in KEYS})
                    if (
                        counts["over"] != sum(counts[j] for j in CAUSES)
                        or counts["over"]
                        != counts["raw_over"] - counts["fixed"] + counts["harmed"]
                    ):
                        raise ValueError("Dropped failures")
                    table.append(
                        {
                            "support": tag,
                            "subset": subset,
                            "rule": k,
                            "role": role,
                            "inputs": len(cases),
                            "designs": designs,
                            **{j: counts[j] for j in KEYS},
                        }
                    )
    return table


def run(old, prev, pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, of = archive(old, "predict_stitch_vertex")
    ctrl, pf = archive(prev, "predict_reachable_vertex")
    cfg = read(pred / "protocol.json")
    df = sealed(pred, "all")
    score, gf = score_archive(grade, "grade_reachable_vertex")
    if (
        ctrl["vertex"] != digest(old / "all/done.json")
        or ctrl["small"]
        or cfg["prev"] != digest(prev / "all/done.json")
        or cfg["code"] != digest(Path(__file__).with_name("direct_vertex_control.py"))
        or cfg["sources"] != signatures()
        or score["input"] != digest(prev / "protocol.json")
        or len(df) != 500
    ):
        raise ValueError("Unpaired runs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "draw_port_stream",
                    "direct_vertex_control",
                    "minimum_seam_radius",
                    "shared_lengths",
                    "free_boundary_lengths",
                    "score_stitch_vertex",
                    "score_stitch_program",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
            "pred": digest(pred / "all/done.json"),
            "grade": digest(grade / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        a = checked(old, of, i)
        b = checked(prev, pf, i)
        d = checked(pred, df, i)
        g = checked(grade, gf, i)
        if (
            b["vertex"] != of[name]
            or d["previous"] != pf[name]
            or g["input"] != pf[name]
            or d["direct"]["drawing"] != b["direct"]["drawing"]
            or d["direct"]["solutions"]["program"] != b["direct"]["solution"]
        ):
            raise ValueError("Different projection")
        path = out / name
        if not path.exists():
            record_json(
                path,
                {
                    "source": stamp,
                    "rank": i,
                    "unseen": g["unseen"],
                    "complete": g["direct"]["complete"],
                    "events": audit(d["direct"], a["rules"], g),
                },
            )
        row = read(path)
        if row["source"] != stamp or row["rank"] != i:
            raise ValueError("Changed case")
        rows.append(row)
        files[name] = digest(path)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", summarize(rows))
    record_json(
        folder / "done.json",
        {"source": stamp, "files": files, "summary": digest(folder / "summary.csv")},
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "prev", "pred", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
