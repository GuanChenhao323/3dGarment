"""Post-score audit of instruction recovery on target or generated validation drawings."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from compare_visible_repairs import length_relation
from direct_gather_mode import finish
from predict_stitch_program import collect, digest, read, record_json
from score_rule_recovery import KINDS, STEPS, expected, score
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def predictions(pred, grade, manifest):
    proof = read(grade / "protocol.json")
    if manifest["split"] != "val" or len(manifest["cases"]) not in (8, 500):
        raise ValueError("Validation only")
    out = {}
    for j, m in enumerate(("geometry", "program")):
        info, texts = collect(pred, m, manifest)
        if (
            proof[m] != info
            or hashlib.sha256(compact(texts).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Changed predictions")
        out[m] = texts
    return out


def compare(truth, arm, text, tr):
    # Use exactly the raw geometry and links seen by the independent evaluator.
    if "raw" in tr["arms"]:
        p, ops, error = parse_output(text, arm)
        if json.loads(compact(p.to_json())) != tr["arms"]["raw"]["pattern"]:
            raise ValueError("Changed scored output")
        links = tr["reference_map"]
        stitches = [[s.a, s.b, s.flip] for s in p.stitches]
        measured = [
            length_relation(a, b, p.edge(a).length(), p.edge(b).length())
            for a, b, _ in stitches
        ]
        if (
            arm == "program"
            and not error
            and "predicted" in tr["arms"]
            and compact(ops) != compact(tr["arms"]["predicted"]["operations"])
        ):
            raise ValueError("Changed program")
    else:
        if "invalid" not in tr:
            raise ValueError("Unexpected scoring failure")
        links, stitches, measured, ops = [], [], [], []
    methods = {
        "equal": [["seam_equal", a, b] for a, b, _ in stitches],
        "measured": measured,
    }
    if arm == "program":
        methods["embedded"] = ops or []
    return {m: score(truth, stitches, v, links) for m, v in methods.items()}


def report(rows):
    table = []
    for arm, methods in rows[0]["scores"].items():
        for m in methods:
            for kind in ("all", *KINDS):
                c = Counter()
                for x in rows:
                    c.update(x["scores"][arm][m][kind])
                table.append(
                    {
                        "source": rows[0]["mode"],
                        "arm": arm,
                        "method": m,
                        "subset": kind,
                        "n": len(rows),
                        **{k: c[k] for k in STEPS},
                        **{
                            k: c[k] if kind == "all" else ""
                            for k in (
                                "complete",
                                "full_side",
                                "full_rule",
                                "full_exact",
                            )
                        },
                    }
                )
    return {"summary.csv": table}


def run(study, refs, source, out, mode, first):
    original = read(study / "score_validation8/protocol.json")
    frozen = read(study / "paired/paired.json")
    d = study / "paired"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or original["reference"] != digest(refs)
        or digest(d / "paired.json") != read(study / "verified.json")["paired"]
        or frozen["smoke"]
        or original["score"]
        != signature(["score_stitch_program"])["score_stitch_program"]
    ):
        raise ValueError("Changed evaluation")
    if mode == "target":
        records = d / "program.val.jsonl"
        meta = read(source / "protocol.json")
        if (
            digest(records) != meta["source"]
            or meta["source"] != frozen["val"]["program"]["sha256"]
            or meta["refs"] != original["reference"]
        ):
            raise ValueError("Expected exact-target replay")
        with records.open() as f:
            cases = list(map(json.loads, f))
        texts = {"program": [target_of(c) for c in cases]}
        proof = digest(source / "protocol.json")
    else:
        pred = source / "pred" if mode == "pilot" else source
        grade = source / "grade"
        manifest = read(pred / "inputs.json")
        expected_root = study / ("smoke" if mode == "pilot" else "paired")
        if (
            manifest["paired"] != digest(expected_root / "paired.json")
            or manifest["source"] != digest(expected_root / "geometry.val.jsonl")
            or any(
                read(grade / "protocol.json")[k] != original[k]
                for k in ("reference", "score", "solver", "transfer")
            )
        ):
            raise ValueError("Wrong paired inputs")
        if mode == "development" and read(source / "graded.json")["scores"] != digest(
            grade / "scores.csv"
        ):
            raise ValueError("Unverified paired grading")
        cases = manifest["cases"]
        texts = predictions(pred, grade, manifest)
        proof = digest(grade / "protocol.json")
    if len(cases) != (8 if mode == "pilot" else 500):
        raise ValueError("Incomplete cohort")
    wanted = {x["garment_id"] for x in cases}
    with refs.open() as f:
        hits = [x for x in map(json.loads, f) if x["garment_id"] in wanted]
    by_id = {x["garment_id"]: x for x in hits}
    if len(hits) != len(cases) or len(by_id) != len(cases):
        raise ValueError("Bad reference ids")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "mode": mode,
            "source": proof,
            "refs": digest(refs),
            "helpers": signature(
                (
                    "compare_visible_repairs",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "predict_stitch_program",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, c in enumerate(cases[:8] if first else cases, 1):
        r = by_id[c["garment_id"]]
        if (
            r["split"] != "val"
            or r["design_id"] != c["design_id"]
            or r["images"] != c["images"]
            or c.get("rank", i) != i
        ):
            raise ValueError("Unpaired validation case")
        truth = expected(*reference(r))
        scores = {}
        checks = {}
        for arm, v in texts.items():
            if mode == "target":
                f = source / f"target_{i:04d}.json"
                raw = read(f)
                if raw["design"] != c["design_id"] or raw["rank"] != i:
                    raise ValueError("Wrong target replay")
                tr = raw["trace"]
            else:
                f = grade / f"{arm}_{i:04d}.json"
                tr = read(f)
            checks[arm] = digest(f)
            scores[arm] = compare(truth, arm, v[i - 1], tr)
        if mode == "target" and scores["program"]["embedded"]["all"]["full_exact"] != 1:
            raise ValueError("Target recovery failed")
        row = {
            "rank": i,
            "source": stamp,
            "mode": mode,
            "checks": checks,
            "scores": scores,
        }
        f = out / f"case_{i:03d}.json"
        record_json(f, json.loads(compact(row)))
        files[f.name] = digest(f)
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "refs", "source", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("mode", choices=("target", "pilot", "development"))
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
