"""Grade sealed role projections and keep every generated input in the comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from check_role_gains import LOCK as CROSS
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_continued_roles import SYMMETRIC
from grade_stitch_addresses import assess
from grade_symmetric_execution import small
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive
from predict_stitch_program import digest
from program_peer_tables import FIELDS
from project_stitch_addresses import ARMS, answers
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval
from symmetric_tables import METRICS
from trace_paired_policy_disagreement import LOOK, study
from train_masked_seams import MODELS, SPEC

from sewable.gen.stitch_program import compact

LOCK = "5d7825810138525d15407861783c63b37e6ace2257ca5756f7d7d93b8993403b"
ALL = ("lookup", "model", *MODELS)


def evaluate(text, arm, item, old, prior, proj, ref):
    a, b = ("G", "C") if arm == "geometry" else ("P", "E")
    scores = {"lookup": prior[a], "model": prior[b]}
    proof = {}
    if proj["rejected"]:
        if "invalid" not in item or not (
            prior[a]["generation_rejected"] and prior[b]["generation_rejected"]
        ):
            raise ValueError("Different rejection")
        scores.update(dict.fromkeys(MODELS, prior[a]))
        return scores, proof
    if "invalid" in item or proj["source_arm"] != arm:
        raise ValueError("Changed source")
    obj = json.loads(text)
    obj.pop("relations", None)
    links = old["proof"][arm]["initial"]
    equal = item["variants"]["equal"]
    names = list(proj["solutions"])
    for j in range(0, len(names), 2):
        variants = dict.fromkeys(("equal", "length", "procedure"), equal)
        slots = dict(zip(("length", "procedure"), names[j : j + 2]))
        for slot, k in slots.items():
            solution = proj["solutions"][k]
            v = solution["update"] or solution["before"]
            if v["operations"] != proj["requests"][k]:
                raise ValueError("Wrong program")
            variants[slot] = v
        z, records = assess(
            compact(obj),
            "geometry",
            {"coverage": item["coverage"], "variants": variants},
            ref,
        )
        if z["equal"] != old["results"][arm + "_equal"] or records["initial"] != links:
            raise ValueError("Reassignment before execution")
        for slot, k in slots.items():
            scores[k] = small(z[slot])
            record = records["post"].get(slot)
            if record and "owner" in record:
                record = records["post"][record["owner"]]
            proof[k] = record
    labels = expected(*ref)
    for k in MODELS:
        owner = proj["owners"][k]
        v = scores[k] = scores[owner]
        if owner in MODELS and proj["requests"][owner] != proj["requests"][k]:
            raise ValueError("Different operations for reused result")
        replay = score(labels, obj["stitches"], proj["requests"][k], links)["all"]
        if not v["solver_failed"] and any(
            v[f] != replay[g]
            for f, g in (
                ("kind", "kind"),
                ("side", "side"),
                ("correct", "three"),
                ("matched", "match"),
                ("full_rule", "full_rule"),
                ("complete", "complete"),
            )
        ):
            raise ValueError("Role recovery drift")
        if (
            v["complete"] != scores["lookup"]["complete"]
            or v["matched"] != scores["lookup"]["matched"]
        ):
            raise ValueError("Different support")
    return scores, proof


def tables(rows):
    main = []
    contrasts = []
    for arm in ARMS:
        for tag in ("all", "unseen", "complete", "incomplete"):
            group = [
                r[arm]
                for r in rows
                if tag == "all"
                or tag == "unseen"
                and r["unseen"]
                or tag in ("complete", "incomplete")
                and bool(r[arm]["lookup"]["complete"]) == (tag == "complete")
            ]
            n = len(group)
            if tag == "unseen" and n != 111:
                raise ValueError("Unseen input drift")
            for k in ALL:
                seq = [v[k] for v in group]
                if any(
                    v["joint"] != v["own"] * v["verified"] * v["full_rule"] for v in seq
                ):
                    raise ValueError("Different endpoint")
                main.append(
                    {
                        "drawing": arm,
                        "subset": tag,
                        "method": k,
                        "n": n,
                        **{f: sum(v[f] for v in seq) for f in FIELDS},
                        "joint_missing_own": sum(
                            v["full_rule"] and not v["own"] for v in seq
                        ),
                        "joint_missing_verify": sum(
                            v["full_rule"] and v["own"] and not v["verified"]
                            for v in seq
                        ),
                    }
                )
            if tag != "all":
                continue
            for k in ALL:
                if k == "context":
                    continue
                d = np.array(
                    [[v["context"][f] - v[k][f] for f in METRICS] for v in group]
                )
                scale = np.array([1e6 if f.endswith("_ppm") else 1 for f in METRICS])
                for f, z, (mean, l, h) in zip(
                    METRICS, d.T, interval(d / scale), strict=True
                ):
                    contrasts.append(
                        {
                            "drawing": arm,
                            "control": k,
                            "metric": f,
                            "higher": int((z > 0).sum()),
                            "lower": int((z < 0).sum()),
                            "ppm": mean,
                            "lo": l,
                            "hi": h,
                        }
                    )
    return {"masked_context_scores.csv": main, "masked_context_pairs.csv": contrasts}


def gates(t):
    v = {(r["drawing"], r["method"]): r for r in t if r["subset"] == "all"}
    a = v["geometry", "context"]
    b = v["geometry", "lookup"]
    return (
        a["joint"]
        > max(
            v["geometry", k]["joint"]
            for k in ("lookup", "visible", "structure", "measured")
        )
        and a["verified"] > b["verified"]
        and a["t2"] >= b["t2"]
        and a["t1_fail"] <= b["t1_fail"]
        and all(a[k] > b[k] - 1000 * a["n"] for k in ("iou_ppm", "f1_ppm")),
        v["program", "context"]["joint"] > v["program", "lookup"]["joint"],
    )


def run(val, refs, draw, look, root, first, published):
    cases, texts, seal = answers(val.parent / "paired", val, False)
    cohort, prior, df, lf = study(val, refs, draw, look)
    sym = root / "symmetric"
    cross = root / "continued_cross"
    src = root / "masked_seam_draw"
    p, pf = inputs(src, "all", "project_masked_seams")
    m, ms = inputs(sym, "all", "grade_symmetric_execution")
    c, cs = inputs(cross, "all", "grade_continued_roles")
    if not (
        cases == cohort
        and seal == DEVELOPMENT
        and texts["program"] == prior
        and digest(src / "all/done.json") == LOCK
        and digest(sym / "all/done.json") == SYMMETRIC == c["sources"][0]
        and digest(cross / "all/done.json") == CROSS
        and p["plan"] == digest(SPEC)
        and m["refs"] == digest(refs)
    ):
        raise ValueError("Drift")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": [LOCK, LOOK, CROSS, SYMMETRIC],
        "spec": digest(SPEC),
        "refs": digest(refs),
        "helpers": {
            **p["helpers"],
            **m["helpers"],
            **signature(
                (
                    "project_masked_seams",
                    "grade_continued_roles",
                    "grade_symmetric_execution",
                    "grade_stitch_addresses",
                    "program_peer_tables",
                )
            ),
        },
    }
    out = root / "masked_seam_grade"
    if published:
        meta, idx = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, idx, i) for i in range(1, 501)]
        if stamp != meta or any(
            r["input"] != [f[f"case_{i:03d}.json"] for f in (df, lf, pf, cs)]
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Changed grades")
    else:
        targets = references(cases[:8] if first else cases, "val", refs)

        def one(i, name):
            d = checked(draw, df, i)
            old = checked(look, lf, i)
            pred = checked(src, pf, i)
            prev = checked(cross, cs, i)
            if not (
                d["design"] == cases[i - 1]["design_id"]
                and old["input"] == pred["input"][0] == df[name]
                and prev["input"][0] == ms[name]
                and checked(sym, ms, i)["input"][:2] == [df[name], lf[name]]
            ):
                raise ValueError("Unpaired input")
            ref = reference(targets[cases[i - 1]["garment_id"]])
            result = {
                "input": [f[name] for f in (df, lf, pf, cs)],
                "unseen": prev["unseen"],
                "proof": {},
            }
            for arm in ARMS:
                result[arm], result["proof"][arm] = evaluate(
                    texts[arm][i - 1],
                    arm,
                    d["drawings"][arm],
                    old,
                    prev["scores"],
                    pred[arm],
                    ref,
                )
            return result

        rows = archive(out, stamp, first, one, tables)
    if not first:
        t = tables(rows)
        for k, z in t.items():
            path = out / "all" / k
            if (
                render(z) != path.read_bytes()
                or published
                and (Path("reports") / k).read_bytes() != path.read_bytes()
            ):
                raise ValueError("Different aggregate")
            print(k, digest(path))
        print(gates(t["masked_context_scores.csv"]))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "look", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
