"""Sensitivity of the original 8B verification to leaving free edges unassigned."""

import argparse
from pathlib import Path
from unittest.mock import patch

import grade_stitch_addresses as grade
import numpy as np
import paired_fidelity as fidelity
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from match_witness import assign
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature

from experiments.structure import free_competition as src
from sewable.eval import metrics

STUDY = "sewn_verification"
SPEC = Path("docs/sewn-verification.md")
SOURCE = "d3c1413181e1e462a2699809d404b7345f58c30b3c5f20a251c846da3eaaa735"
DRAW = "31c9ba51db699c016a9cdd43bcf3fbdc1a6bbe408788bf33a446d0708c48a6bd"
FIELDS = ("complete", "strict", "verified", "full_rule", "joint")
CONTROLS = ("geometry_procedure", "program_procedure", "program_equal")
FAILS = ("incomplete", "t2", "cut", "length", "rematch", "verified")


def restrict(pred, ref):
    def ports(p):
        used = {k: set() for k in p.panels}
        for s in p.stitches:
            for k, j in (s.a, s.b):
                used[k].add(j)
        return used

    left, right = ports(pred), ports(ref)

    def samples(p, ids):
        c = metrics.polygon_centroid(metrics.panel_outline(p))
        all_points = metrics._edge_samples(p, c)
        return [all_points[i] for i in ids]

    def match(p, g, align="centroid", max_cost_mm=None):
        if align != "centroid" or max_cost_mm is not None:
            raise ValueError("Unknown scoring rule")
        a, b = sorted(left[p.name]), sorted(right[g.name])
        if not a or not b:
            return {}
        x, y = samples(p, a), samples(g, b)
        d = np.array([[metrics.chamfer_2d(u, v) for v in y] for u in x])
        return {a[i]: b[j] for i, j in assign(d)}

    return match


def status(v):
    if not v["complete"]:
        return "incomplete"
    if not v["strict"]:
        return "t2"
    if v["t1_fail"]:
        return "cut"
    if v["over"]:
        return "length"
    return "verified" if v["verified"] else "rematch"


def project(v):
    reason = status(v)
    if (
        int(reason == "verified") != v["verified"]
        or not v["joint"] <= v["verified"] <= v["strict"] <= v["complete"]
        or v["full_rule"] > v["complete"]
        or v["solver_failed"]
        or v["relation_rejected"]
    ):
        raise ValueError("Inconsistent outcome")
    return {**{k: v[k] for k in FIELDS}, "reason": reason}


def one(parent, old, draw, texts, truth):
    results = {}
    for k in src.ARMS:
        controls = parent[k]["results"]
        selected = controls["sewn"]
        valid = selected["complete"]
        if valid:
            p = grade.parse_output(texts[k], k)[0]
            with patch.object(metrics, "match_edges", restrict(p, truth[0])):
                alt, _ = grade.assess(texts[k], k, draw[k], truth)
        for method in (
            (*grade.POLICIES, "emitted") if k == "program" else grade.POLICIES
        ):
            name = k + "_" + method
            v = old[name]
            if any(v[t] != controls["original"][t] for t in ("matched", "complete")):
                raise ValueError("Original replay mismatch")
            if valid:
                w = alt[method]
                if (
                    not w["complete"]
                    or w["matched"] != selected["matched"]
                    or w["iou_ppm"] != v["iou_ppm"]
                    or w["own"] != v["own"]
                ):
                    raise ValueError("Inconsistent secondary grade")
                sewn = project(w)
            else:
                sewn = {**dict.fromkeys(FIELDS, 0), "reason": "incomplete"}
            results[name] = {
                "original": project(v),
                "sewn": sewn,
                "lost": parent[k]["lost"],
                "lost_order": parent[k]["lost_order"],
            }
    return results


def counts(pairs):
    return {
        "n": len(pairs),
        "left": sum(a for a, b in pairs),
        "right": sum(b for a, b in pairs),
        "gain": sum(a > b for a, b in pairs),
        "loss": sum(a < b for a, b in pairs),
    }


def tables(rows):
    changes = []
    failures = []
    contrasts = []
    for name in rows[0]["scores"]:
        for sub in ("all", "unseen", "new", "lost", "lost_order"):
            data = []
            for r in rows:
                s = r["scores"][name]
                if (
                    sub == "all"
                    or (sub == "unseen" and r["unseen"])
                    or (
                        sub == "new"
                        and s["sewn"]["complete"] > s["original"]["complete"]
                    )
                    or s.get(sub, False)
                ):
                    data.append(s)
            meta = {"method": name, "subset": sub}
            for f in FIELDS:
                changes.append(
                    {
                        **meta,
                        "metric": f,
                        **counts([(d["sewn"][f], d["original"][f]) for d in data]),
                    }
                )
            for k in ("original", "sewn"):
                failures.append(
                    {
                        **meta,
                        "matching": k,
                        "n": len(data),
                        **{f: sum(d[k]["reason"] == f for d in data) for f in FAILS},
                    }
                )
    for k in ("original", "sewn"):
        for m in CONTROLS:
            for f in ("verified", "joint"):
                contrasts.append(
                    {
                        "matching": k,
                        "control": m,
                        "metric": f,
                        **counts(
                            [
                                (
                                    r["scores"]["program_emitted"][k][f],
                                    r["scores"][m][k][f],
                                )
                                for r in rows
                            ]
                        ),
                    }
                )
    return {
        "sewn_verification.csv": changes,
        "sewn_failures.csv": failures,
        "sewn_contrasts.csv": contrasts,
    }


def run(root, paired, refs, validation, address, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    parent = root / src.STUDY
    gradepath = address / "grade/generated"
    drawpath = address / "inputs/generated"
    ff = locked(parent / "all/done.json", SOURCE)["files"]
    gf = locked(gradepath / "all/done.json", fidelity.SEALS[1])["files"]
    df = locked(drawpath / "all/done.json", DRAW)["files"]
    if digest(validation / "graded.json") != fidelity.SEALS[0] or read(
        gradepath / "protocol.json"
    )["refs"] != digest(refs):
        raise ValueError("Wrong reference")
    cases, texts, seal = answers(paired, validation, False)
    targets = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": SOURCE,
        "validation": seal,
        "reference": digest(refs),
        "draw": DRAW,
        "grade": fidelity.SEALS[1],
        "helpers": signature(
            (
                "project_stitch_addresses",
                "score_stitch_program",
                "grade_stitch_addresses",
                "match_witness",
                "rematch_coupled_images",
                "score_rule_recovery",
            )
        ),
        "metrics": digest(Path("sewable/eval/metrics.py")),
        "transfer": digest(Path("sewable/eval/sewability.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed study")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            src.base.check(out, part)
        if part == "all":
            src.base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            r = checked(parent, ff, i)
            old = checked(gradepath, gf, i)
            draw = checked(drawpath, df, i)
            ref = targets[i - 1]
            if (
                old["input"] != df[f.name]
                or draw["design"] != ref["design_id"]
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("images", "design_id", "garment_id")
                )
            ):
                raise ValueError("Changed pairing")
            scores = one(
                r,
                old["results"],
                draw["drawings"],
                {k: v[i - 1] for k, v in texts.items()},
                reference(ref),
            )
            obj = {
                "rank": i,
                "input": [ff[f.name], gf[f.name], df[f.name]],
                "source": digest(out / "protocol.json"),
                "unseen": r["unseen"],
                "scores": scores,
            }
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Grade drift")
            rows.append(obj)
            files[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if reports:
            for name, v, j in (
                ("geometry_procedure", 76, 63),
                ("program_emitted", 76, 64),
                ("program_procedure", 73, 58),
                ("program_equal", 59, 32),
            ):
                if [
                    sum(r["scores"][name]["original"][k] for r in rows)
                    for k in ("verified", "joint")
                ] != [v, j]:
                    raise ValueError("Original scores changed")
        if not published:
            finish(out, part, files, reports)
        src.base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs", "validation", "address"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
