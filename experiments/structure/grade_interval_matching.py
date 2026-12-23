"""Regrade sealed 8B outputs with both free and sewn intervals retained."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference

from experiments.structure import free_intervals as gaps
from experiments.structure import interval_matching as alg
from experiments.structure import sewn_verification as grade
from sewable.gen.stitch_program import compact

STUDY = "interval_matching"
SPEC = Path("docs/interval-matching.md")
PREV = "df45b46bc23713e75b1e514d400e84bd1a2ee9b5ec245654ab1cadc2178be2e5"


def consistent(a, b, d):
    m = dict(d)
    return all(bool(a[u][0]) == bool(b[v][0]) for u, v in m.items())


def example(text, arm, truth, r, old, draw):
    gt = truth[0]
    original = r["results"]["original"]
    if r["reason"] == "rejected":
        fit = None
    else:
        p = parse_output(text, arm)[0]
        fit = alg.evaluate(p, gt, r["panels"])
    result = (
        {k: {"complete": 0, "signed": 0, "mapping": []} for k in alg.MODES}
        if fit is None
        else fit[0]
    )
    base = result["original"]
    if any(original[k] != base[k] for k in ("complete", "signed")) or (
        fit is not None
        and json.loads(compact(base["mapping"])) != r["maps"]["original"]
    ):
        raise ValueError("Different initial assignment")
    if any(v["signed"] for v in result.values()):
        left, _ = gaps.gaps(p, alg.geom.system(p))
        right, _ = gaps.gaps(gt, alg.geom.system(gt))
    for z in result.values():
        z["present"] = int(z["signed"] and consistent(left, right, z["mapping"]))
    full = result["runs"]["complete"]
    if full:
        with patch.object(grade.metrics, "match_edges", fit[1]):
            after, _ = grade.grade.assess(text, arm, draw, truth)
    scores = {}
    for m in (
        (*grade.grade.POLICIES, "emitted") if arm == "program" else grade.grade.POLICIES
    ):
        name = arm + "_" + m
        v = old[name]
        if full:
            w = after[m]
            if (
                w["complete"] != full
                or w["iou_ppm"] != v["iou_ppm"]
                or w["own"] != v["own"]
            ):
                raise ValueError("Changed solve or assignment")
            z = grade.project(w)
        else:
            z = {**dict.fromkeys(grade.FIELDS, 0), "reason": "incomplete"}
        scores[name] = {"original": grade.project(v), "runs": z}
    return result, scores, fit is not None


def tables(rows):
    matches = []
    scores = []
    pairs = []
    for arm in gaps.ARMS:
        for sub in ("all", "unseen", "original", "new", "new_verified"):
            subset = [
                r
                for r in rows
                if sub == "all"
                or (sub == "unseen" and r["unseen"])
                or r[arm]["subset"].get(sub, False)
            ]
            data = [r[arm]["matches"] for r in subset]
            for name in alg.MODES:
                row = {
                    "drawing": arm,
                    "subset": sub,
                    "mode": name,
                    "n": len(data),
                    "tested": sum(r[arm]["tested"] for r in subset),
                }
                for field in ("complete", "signed", "present"):
                    row[field] = sum(d[name][field] for d in data)
                for control in ("original", "arc", "runs"):
                    stats = grade.counts(
                        [(d[name]["complete"], d[control]["complete"]) for d in data]
                    )
                    for k in ("gain", "loss"):
                        row[control + "_" + k] = stats[k]
                    row[control + "_changed"] = sum(
                        d[name]["mapping"] != d[control]["mapping"] for d in data
                    )
                matches.append(row)
            for name in rows[0][arm]["scores"]:
                for k in grade.FIELDS:
                    vals = [r[arm]["scores"][name] for r in subset]
                    scores.append(
                        {
                            "method": name,
                            "subset": sub,
                            "metric": k,
                            **grade.counts(
                                [(s["runs"][k], s["original"][k]) for s in vals]
                            ),
                        }
                    )
    for k in ("verified", "joint"):
        for control in grade.CONTROLS:
            for mode in ("original", "runs"):
                pairs.append(
                    {
                        "control": control,
                        "metric": k,
                        "mode": mode,
                        **grade.counts(
                            [
                                (
                                    r["program"]["scores"]["program_emitted"][mode][k],
                                    r[control.split("_")[0]]["scores"][control][mode][
                                        k
                                    ],
                                )
                                for r in rows
                            ]
                        ),
                    }
                )
    return {
        "interval_matching.csv": matches,
        "interval_scores.csv": scores,
        "interval_contrasts.csv": pairs,
    }


def run(root, paired, refs, validation, address, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    raw = root / grade.src.STUDY
    prev = root / gaps.STUDY
    gradepath = address / "grade/generated"
    drawpath = address / "inputs/generated"
    ff = locked(raw / "all/done.json", grade.SOURCE)["files"]
    pf = locked(prev / "all/done.json", PREV)["files"]
    gf = locked(gradepath / "all/done.json", grade.fidelity.SEALS[1])["files"]
    df = locked(drawpath / "all/done.json", grade.DRAW)["files"]
    if digest(validation / "graded.json") != grade.fidelity.SEALS[0] or read(
        gradepath / "protocol.json"
    )["refs"] != digest(refs):
        raise ValueError("Wrong reference")
    cases, texts, seal = answers(paired, validation, False)
    targets = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": PREV,
        "validation": seal,
        "reference": digest(refs),
        "draw": grade.DRAW,
        "grade": grade.fidelity.SEALS[1],
        "modules": [
            digest(Path(x.__file__))
            for x in (alg, alg.geom, grade, gaps, grade.grade, grade.metrics)
        ],
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed study")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            grade.src.base.check(out, part)
        if part == "all":
            grade.src.base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            r = checked(raw, ff, i)
            z = checked(prev, pf, i)
            old = checked(gradepath, gf, i)
            draw = checked(drawpath, df, i)
            ref = targets[i - 1]
            if (
                z["input"][0] != ff[f.name]
                or old["input"] != df[f.name]
                or draw["design"] != ref["design_id"]
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("images", "design_id", "garment_id")
                )
            ):
                raise ValueError("Changed pairing")
            truth = reference(ref)
            data = {}
            for arm in gaps.ARMS:
                matches, scores, tested = example(
                    texts[arm][i - 1],
                    arm,
                    truth,
                    r[arm],
                    old["results"],
                    draw["drawings"][arm],
                )
                data[arm] = {
                    "matches": matches,
                    "scores": scores,
                    "tested": tested,
                    "subset": {
                        k: bool(gaps.selected(z[arm], k))
                        for k in ("original", "new", "new_verified")
                    },
                }
            obj = json.loads(
                compact(
                    {
                        "rank": i,
                        "input": [ff[f.name], pf[f.name], gf[f.name], df[f.name]],
                        "source": digest(out / "protocol.json"),
                        "unseen": r["unseen"],
                        **data,
                    }
                )
            )
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Grade drift")
            rows.append(obj)
            files[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        grade.src.base.check(out, part)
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
