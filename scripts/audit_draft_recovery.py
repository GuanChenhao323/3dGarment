"""Where do additional recovered instructions go on the same generated drawings?"""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature

BUCKETS = ("gained", "lost", "both", "neither")


def compare(left, right, mixed, other):
    if any(
        left[k] != right[k]
        for k in ("generation_rejected", "matched", "complete", "n_gt", "n_pred")
    ):
        raise ValueError("Different drawing")
    if any(left[k] or right[k] for k in ("solver_failed", "relation_rejected")):
        raise ValueError("Need explicit failure mapping")
    state = (left["full_rule"], right["full_rule"])
    tag = {(1, 0): "gained", (0, 1): "lost", (1, 1): "both", (0, 0): "neither"}[state]
    counts = {
        "n": 1,
        "complete": left["complete"],
        "rejected": left["generation_rejected"],
    }
    if counts["rejected"]:
        same = False
    else:
        if mixed["status"] != "ok" or other["status"] != "ok":
            raise ValueError("Unusable projection")
        same = mixed["vertices"] == other["vertices"]
    counts.update(
        same_vertices=int(same),
        changed_vertices=int(not same and not counts["rejected"]),
    )
    for key in ("t2", "verified", "joint"):
        a, b = left[key], right[key]
        if same and key != "joint" and a != b:
            raise ValueError("Different independent check on unchanged vertices")
        counts[key + "_gain"] = int(a > b)
        counts[key + "_loss"] = int(a < b)
        counts[key + "_both"] = a * b
        counts[key + "_neither"] = (1 - a) * (1 - b)
    counts.update(
        own_fail=int(left["full_rule"] and not left["own"]),
        verified_same=int(same and left["verified"]),
    )
    return {"bucket": tag, "counts": counts}


def tables(rows):
    scores = []
    for method in rows[0]:
        for bucket in BUCKETS:
            g = [v[method]["counts"] for v in rows if v[method]["bucket"] == bucket]
            scores.append(
                dict(
                    support="all",
                    method=method,
                    bucket=bucket,
                    **{f: sum(r[f] for r in g) for f in rows[0][method]["counts"]},
                )
            )
    return {"scores.csv": scores}


def run(root, first):
    part = "first" if first else "all"
    out = root / "recovery"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    proof = {}
    files = {}
    for k, script in (
        ("project", "solve_draft_amounts"),
        ("execution", "check_draft_execution"),
        ("mix_grade", "grade_draft_amounts"),
    ):
        m, files[k] = inputs(root / k, "all", script)
        proof[k] = digest(root / k / "all/done.json")
        if k == "execution":
            execution = m
    if (
        execution["project"] != proof["project"]
        or execution["grade"] != proof["mix_grade"]
    ):
        raise ValueError("Archives differ")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": proof,
            "helpers": signature(
                (
                    "check_draft_execution",
                    "grade_draft_amounts",
                    "solve_draft_amounts",
                    "draw_port_stream",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "audit_draft_recovery")[1]
    saved = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        x = {k: checked(root / k, f, i) for k, f in files.items()}
        g = x["execution"]
        if (
            g["input"] != files["project"][name]
            or g["grade"] != files["mix_grade"][name]
        ):
            raise ValueError("Mixed rows")
        result = {}
        for arm in ("geometry", "program"):
            d = x["project"]["drawings"][arm].get("variants", {})
            for k in ("reader", "procedure"):
                a, b = arm + "_mixed", arm + "_" + k
                for t in (a, b):
                    if (
                        g["results"][t]["full_rule"]
                        != x["mix_grade"]["results"][t]["full_rule"]
                    ):
                        raise ValueError("Changed amounts")
                result[b] = compare(
                    g["results"][a], g["results"][b], d.get("mixed"), d.get(k)
                )
        obj = {
            "rank": i,
            "source": h,
            "input": files["execution"][name],
            "results": result,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        saved[name] = digest(out / name)
        rows.append(result)
    finish(out, part, saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
