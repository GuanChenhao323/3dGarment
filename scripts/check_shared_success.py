"""Check every possible stable success, including exact-graph and non-equality subsets."""

import argparse
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit
from replay_t2_sources import read_inputs
from score_coupled_images import cohort
from score_stitch_program import checked, matched_ops, parse_output, reference
from seam_fragments import signature
from shared_lengths import materialize
from solve_local_seam_graph import residual
from solve_shared_lengths import MODES, control, groups
from summarize_visual_mates import interval, write

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

FIELDS = (
    "cut_directed",
    "stable_cut",
    "verified",
    "exact_verified",
    "non_equal",
    "gather",
    "plain",
)


def counts(cut, stable, t2, exact, kinds):
    verified = stable * t2
    return {
        "cut_directed": cut,
        "stable_cut": stable,
        "verified": verified,
        "exact_verified": exact * verified,
        "non_equal": int(bool(kinds - {"seam_equal"})) * verified,
        "gather": int("gather" in kinds) * verified,
        "plain": int(kinds == {"seam_equal"}) * verified,
    }


def check(i, d, c, src, ref):
    if not i == c["rank"] == d["rank"] == src["rank"] or src["unseen"] != c["unseen"]:
        raise ValueError("Misaligned input")
    row = {"rank": i, "unseen": src["unseen"], "evidence": {}}
    if not any(src[m]["cut_directed"] for m in MODES):
        for m in MODES:
            row[m] = dict.fromkeys(FIELDS, 0)
        return row
    tr = control(c)
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    gt, truth = reference(ref)
    mapping, info = intent_transfer(p, gt, truth, matching=panel_iou_cd(p, gt))
    ops = matched_ops(mapping)
    if not (
        len(ops) == len(p.stitches) == len(gt.stitches) > 0
        and compact(ops) == compact(tr["oracle"])
        and info["per_stitch"] == tr["correspondence"]
        and not info["n_declared"]
    ):
        raise ValueError("Not a full transfer")
    kinds = {t[0] for t in ops}
    for m in MODES:
        row[m] = dict.fromkeys(FIELDS, 0)
        if not src[m]["cut_directed"]:
            continue
        q = materialize(p, **src["paths"][m]["step"])
        report, _, seen = checked(q, mapping)
        if (
            any(residual(q, t) > 3 for t in ops)
            or report["summary"]["T1"]["status"] == "fail"
        ):
            raise ValueError("Changed directed result")
        t2 = int(
            seen == {pair(s.a, s.b) for s in p.stitches} and t2_from_report(report)
        )
        stats, evidence = audit(q, gt, truth, tr["correspondence"])
        stable = int(stats["post_directed"] and stats["same_match"] == len(ops))
        row[m] = counts(1, stable, t2, src[m]["exact"], kinds)
        row["evidence"][m] = {"after": evidence, "t2": t2, "stats": stats}
    return row


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for m in MODES:
            values = np.array(
                [[r["visual_program"][k] - r[m][k] for k in FIELDS] for r in g]
            )
            for k, z, (avg, lo, hi) in zip(
                FIELDS, values.T, interval(values), strict=True
            ):
                table.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "control": m,
                        "metric": k,
                        "program": sum(r["visual_program"][k] for r in g),
                        "baseline": sum(r[m][k] for r in g),
                        "higher": int(sum(z > 0)),
                        "lower": int(sum(z < 0)),
                        "tied": int(sum(z == 0)),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return table


def run(paired, refs, pred, grade, solved, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs("serial", pred, grade, first)
    cases = cohort(paired, refs)
    old = read(grade / "protocol.json")
    meta = read(solved / "protocol.json")
    subset = "first" if first else "all"
    seal = read(solved / subset / "done.json")
    if (
        n != (8 if first else 500)
        or old["refs"] != digest(refs)
        or old["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or old["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or read(pred / "protocol.json")["paired"] != digest(paired / "paired.json")
        or meta["source"] != digest(pred / "protocol.json")
        or meta["grade"] != digest(grade / "protocol.json")
        or meta["code"] != digest(Path(__file__).with_name("solve_shared_lengths.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or meta["geometry"] != digest(Path("sewable/core/geometry.py"))
        or seal["source"] != digest(solved / "protocol.json")
        or len(seal["files"]) != n
    ):
        raise ValueError("Changed study")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": seal["source"],
            "refs": digest(refs),
            "helpers": signature(
                (
                    "rematch_coupled_images",
                    "score_coupled_images",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    rows = []
    for i, (d, _) in enumerate(tables["program"][:n], 1):
        name = f"case_{i:03d}.json"
        src = read(solved / name)
        if src["source"] != digest(grade / name) or seal["files"][name] != digest(
            solved / name
        ):
            raise ValueError("Wrong source")
        for m in MODES:
            v = src[m]
            if v["cut_directed"] != int(
                v["valid"] and v["complete"] and not v["over"] and not v["t1_fail"]
            ):
                raise ValueError("Bad gate")
        path = out / name
        if not path.exists():
            r = check(i, d, read(grade / name), src, cases[i - 1])
            r["source"] = seal["files"][name]
            record_json(path, r)
        r = read(path)
        if not r["source"] == seal["files"][name] or r["rank"] != i:
            raise ValueError("Changed resume")
        r.pop("evidence")
        rows.append(r)
        if i % 100 == 0:
            print(i, flush=True)
    table = summarize(rows)
    write(out / (subset + ".csv"), table)
    print("complete", n, len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "grade", "solved", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
