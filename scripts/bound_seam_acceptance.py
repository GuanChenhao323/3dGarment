"""Optimistic whole-design ceiling when every previously passing prediction must survive."""

import argparse
from pathlib import Path

from audit_gather_conflicts import merge
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_inverse_gather import prior
from predict_seam_hits import ARMS, policy
from predict_stitch_program import digest, record_json
from probe_free_boundary import radius
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def within(sol):
    return sol is not None and sol["radius"] <= 10.00001


def ceiling(p, q, truth, ops):
    keep = [x for x in ops if residual(q, x) <= 3]
    failed = [i for i, x in enumerate(ops) if residual(q, x) > 3]
    protected = merge(truth, keep)
    solution = radius(p, protected, True)
    result = {
        "protected": int(within(solution)),
        "failed": len(failed),
        "gain": 0,
        "proof": solution,
        "extra": [],
    }
    if not within(solution):
        return result
    for i in failed:
        trial = radius(p, merge(protected, [ops[i]]), True)
        result["extra"].append({"i": i, "solution": trial})
        if within(trial):
            result["gain"] = 1
            break
    return result


def row(base, old, src, score, loss):
    other = score["other"]
    ref = old["diag"]["independent"]["reference"]
    if ref > other or (other and any(score["stats"][m]["verified"] for m in ARMS)):
        raise ValueError("Wrong initial population")
    if other:
        obj = base["independent"]["drawing"]["geometry"]
        p = parse_output(compact(obj), "geometry")[0]
        truth = old["proof"]["independent"]["initial"]["ops"]
        if len(truth) != len(p.stitches) or within(radius(p, truth, True)) != bool(ref):
            raise ValueError("Wrong reference feasibility")
    by = {}
    for m in ARMS:
        lost = loss["result"][m]["drops"] if m in ("independent", "within") else []
        info = {"lost": len(lost), "local": sum(v["block"] == "witness" for v in lost)}
        if ref:
            codes, ev = policy(base, src, m)
            q = restore(p, **ev["step"])
            info.update(ceiling(p, q, truth, expand(obj, codes)))
        by[m] = info
    return {"other": other, "ref": ref, "by": by}


def summary(rows):
    out = []
    for m in ARMS:
        for stage in ("all", "other", "ref", "protected", "gain"):
            group = [
                r["by"][m]
                for r in rows
                if stage == "all" or r.get(stage) or r["by"][m].get(stage)
            ]
            out.append(
                {
                    "method": m,
                    "scope": stage,
                    "n": len(rows),
                    "designs": len(group),
                    "lost": sum(v["lost"] for v in group),
                    "local": sum(v["local"] for v in group),
                    "has_losses": sum(bool(v["lost"]) for v in group),
                }
            )
    if len(rows) == 500 and [v["designs"] for v in out[:3]] != [500, 57, 21]:
        raise ValueError("Wrong population")
    return out


def run(base, baseline, pred, grade, audit, loss, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, pf = inputs(pred, part, "predict_gather_contrast")
    gm, cf = inputs(grade, part, "grade_gather_contrast")
    am, af = inputs(audit, part, "audit_contrast_transfer")
    lm, lf = inputs(loss, part, "trace_gather_losses")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or am["grade"] != digest(grade / "protocol.json")
        or lm["audit"] != digest(audit / "protocol.json")
        or gm["pred"] != digest(pred / "protocol.json")
        or gm["baseline"] != digest(baseline / "all/done.json")
    ):
        raise ValueError("Wrong input")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "trace_gather_losses",
                    "probe_free_boundary",
                    "free_boundary_lengths",
                    "predict_seam_hits",
                    "audit_gather_conflicts",
                )
            ),
            "grade": digest(grade / "protocol.json"),
            "loss": digest(loss / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "grade": digest(grade / part / "done.json"),
            "loss": digest(loss / part / "done.json"),
        },
    )
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        key = path.name
        old, s, c, l = [
            checked(root, seal, i)
            for root, seal in ((baseline, gf), (pred, pf), (grade, cf), (loss, lf))
        ]
        if (
            not old["input"] == s["base"] == bf[key]
            or c["input"] != pf[key]
            or c["unseen"] != l["unseen"]
            or l["input"] != af[key]
            or checked(audit, af, i)["input"] != cf[key]
        ):
            raise ValueError("Unpaired")
        result = row(checked(base, bf, i), old, s, c, l)
        record_json(
            path,
            {"rank": i, "source": stamp, "input": cf[key], "loss": lf[key], **result},
        )
        rows.append(result)
        files[key] = digest(path)
    finish(out, part, files, {"summary.csv": summary(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "pred", "grade", "audit", "loss", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
