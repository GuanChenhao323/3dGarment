"""Keep both the generated role and all ease caps when replacing gathers by 1.1."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from predict_stitch_program import batches, collect, digest, read, record_json
from read_paired_amounts import grade
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

METRICS = (
    "t2",
    "strict",
    "verified",
    "joint",
    "over",
    "correct",
    "gather",
    "repair",
    "harm",
    "iou_ppm",
    "f1_ppm",
)


def substitute(text):
    obj = json.loads(text)
    changes = 0
    for code in obj["relations"]:
        if code and code[0] == "gather" and code[2] != 1.1:
            code[2] = 1.1
            changes += 1
    return compact(obj), changes


def probe(text, ref, old):
    scores = old["rows"]["program"]
    original = scores["original"]
    result = {"original": original, "constant": original, "changes": 0}
    if original["generation_rejected"] or original["relation_rejected"]:
        return result
    altered, n = substitute(text)
    if not n:
        return result
    group, trace = grade(altered, "program", reference(ref))
    a = group["original"]
    for k in ("measured", "typed", "read_gather"):
        if scores[k] != group[k]:
            raise ValueError("Changed amount-independent control")
    if compact(trace["initial"]) != compact(old["proof"]["program"]["initial"]):
        raise ValueError("Different drawing or correspondence")
    if (
        not original["solver_failed"]
        and not a["solver_failed"]
        and any(
            original[k] != a[k] for k in ("kind", "side", "ease", "n_pred", "matched")
        )
    ):
        raise ValueError("Changed type, side or ease cap")
    return {"original": original, "constant": a, "changes": n, "trace": trace}


def summarize(group):
    scores = []
    for m in ("original", "constant"):
        v = {k: sum(r[m][k] for r in group) for k in group[0][m]}
        if sum(
            v[k]
            for k in (
                "generation_rejected",
                "relation_rejected",
                "solver_failed",
                "no_match",
                "ok",
            )
        ) != len(group):
            raise ValueError("Dropped designs")
        for k in ("iou_ppm", "f1_ppm"):
            v[k] = round(v[k] / len(group))
        scores.append(
            dict(
                method=m,
                n=len(group),
                changed=sum(bool(r["changes"]) for r in group),
                replaced=sum(r["changes"] for r in group),
                **v,
            )
        )
    z = np.array(
        [
            [
                (r["original"][k] - r["constant"][k])
                / (1e6 if k.endswith("_ppm") else 1)
                for k in METRICS
            ]
            for r in group
        ]
    )
    pairs = [
        effect("all", "original", "constant", k, x, ci)
        for k, x, ci in zip(METRICS, z.T, interval(z), strict=True)
    ]
    return {"scores.csv": scores, "effects.csv": pairs}


def run(pred, refs, prior, out, first, smoke):
    manifest = read(pred / "inputs.json")
    cases = manifest["cases"]
    n = 8 if smoke else 500
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or manifest["split"] != "val"
        or len(cases) != n
        or (smoke and not first)
    ):
        raise ValueError("Development only")
    cfg = read(prior / "protocol.json")
    seal = read(prior / ("first.json" if smoke else "all.json"))
    grade_dir = (pred.parent if smoke else pred) / "grade"
    if (
        seal["protocol"] != digest(prior / "protocol.json")
        or cfg["paired"]["short"] != smoke
        or cfg["paired"]["inputs"] != digest(pred / "inputs.json")
        or cfg["driver"]
        != digest(Path(__file__).with_name("read_generated_amounts.py"))
        or cfg["grade"] != digest(grade_dir / "protocol.json")
        or cfg["scores"] != digest(grade_dir / "scores.csv")
        or read(grade_dir / "protocol.json")["reference"] != digest(refs)
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["transfer"] != digest(Path("sewable/eval/sewability.py"))
        or cfg["metrics"] != digest(Path("sewable/eval/metrics.py"))
    ):
        raise ValueError("Changed paired sources")
    spec, texts = collect(pred, "program", manifest)
    actual = [
        digest(pred / "program" / f"batch_{g[0]['rank']:04d}.json")
        for g in batches(cases, spec["batch"])
    ]
    if actual != cfg["program_batches"] or cfg["paired"]["adapters"][
        "program"
    ] != digest(pred / "program/protocol.json"):
        raise ValueError("Changed model outputs")
    ids = {r["garment_id"] for r in cases}
    with refs.open() as stream:
        target = [r for r in map(json.loads, stream) if r["garment_id"] in ids]
    lookup = {r["garment_id"]: r for r in target}
    if len(lookup) != n or len(target) != n:
        raise ValueError("Reference mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": seal["protocol"],
            "inputs": digest(pred / "inputs.json"),
            "cases": digest(prior / ("first.json" if smoke else "all.json")),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = read(out / "first/done.json") if not first else None
    files = {}
    group = []
    for i, (case, text) in enumerate(zip(cases, texts, strict=True), 1):
        if first and i > 8:
            break
        name = f"case_{i:04d}.json"
        previous = read(prior / name)
        ref = lookup[case["garment_id"]]
        if (
            not previous["rank"] == i == case["rank"]
            or previous["protocol"] != seal["protocol"]
            or digest(prior / name) != seal["files"][name]
            or ref["split"] != "val"
            or not previous["design"] == case["design_id"] == ref["design_id"]
            or case["images"] != ref["images"]
        ):
            raise ValueError("Changed case")
        if (
            pilot
            and i <= 8
            and (pilot["source"] != stamp or pilot["files"][name] != digest(out / name))
        ):
            raise ValueError("Changed pilot")
        if not (out / name).exists():
            record_json(
                out / name,
                json.loads(
                    compact(
                        dict(
                            source=stamp,
                            rank=i,
                            input=seal["files"][name],
                            **probe(text, ref, previous),
                        )
                    )
                ),
            )
        row = read(out / name)
        if (
            row["rank"] != i
            or row["input"] != seal["files"][name]
            or row["source"] != stamp
        ):
            raise ValueError("Different run")
        group.append({k: row[k] for k in ("constant", "original", "changes")})
        files[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, summarize(group))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("pred", "refs", "prior", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    run(**vars(ap.parse_args()))
