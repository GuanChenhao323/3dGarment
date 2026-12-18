"""Independent whole-program grades and common-address reference requirements."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_stitch_addresses import assess
from paired_controls import references
from paired_program_peers import DRAW, PROTOCOL, archive
from predict_stitch_program import digest
from program_peer_tables import FIELDS, tables
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from trace_paired_policy_disagreement import LOOK, study

from sewable.gen.stitch_program import compact

LOCK = "dcfb201bda6c9b4c7f7e695306535bd3ead23cecec88246c22d284fe06da9eb5"
CONTROLS = ("equal", "procedure", "emitted")


def requests(stitches, links, truth):
    data = {}
    for i, (s, link) in enumerate(zip(stitches, links, strict=True)):
        if link["stitch"] != i or link["source"] != "gt_match":
            raise ValueError("Missing match")
        u, v = link["gt"]
        kind, donor, value, length = truth[pair(u, v)]
        a, b = s[:2]
        key = compact(pair(a, b))
        direction = None if kind == "seam_equal" else a if tuple(u) == donor else b
        data[key] = [kind, direction, value, length]
    if len(data) != len(stitches) or len(data) != len(truth):
        raise ValueError("Not bijective")
    return data


def grade(i, text, item, old, p, target):
    controls = {k: old["results"]["program_" + k] for k in CONTROLS}
    scores = {k: {m: s[m] for m in FIELDS} for k, s in controls.items()}
    if i <= 8:
        replay, _ = assess(text, "program", item, target)
        if any(replay[k] != v for k, v in controls.items()):
            raise ValueError("Changed control")
    answers = {}
    proofs = {}
    if "invalid" in item:
        if p["key"] or not controls["emitted"]["generation_rejected"]:
            raise ValueError("Different rejection")
    else:
        obj = json.loads(text)
        obj.pop("relations")
        links = old["proof"]["program"]["initial"]
        if controls["emitted"]["complete"]:
            answers = requests(obj["stitches"], links, expected(*target))
        # Reuse both general-purpose solver slots in the geometry grader. There
        # is no re-decoding. Ignore its lookup-coverage counters for these slots.
        names = list(p["solutions"])
        equal = item["variants"]["equal"]
        for j in range(0, len(names), 2):
            batch = names[j : j + 2]
            slots = dict(zip(("length", "procedure"), batch))
            variants = {"equal": equal, "length": equal, "procedure": equal}
            variants.update({k: p["solutions"][name] for k, name in slots.items()})
            grades, proof = assess(
                compact(obj),
                "geometry",
                {"coverage": item["coverage"], "variants": variants},
                target,
            )
            if grades["equal"] != controls["equal"] or proof["initial"] != links:
                raise ValueError("Geometry replay changed")
            for k, name in slots.items():
                scores[name] = {m: grades[k][m] for m in FIELDS}
                record = proof["post"].get(k)
                if record and "owner" in record:
                    record = proof["post"][record["owner"]]
                proofs[name] = record
    if not set(p["owners"].values()) <= scores.keys():
        raise ValueError("Unknown program")
    return {
        "key": p["key"],
        "owners": p["owners"],
        "scores": scores,
        "requests": answers,
        "proofs": proofs,
    }


def run(validation, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(validation, refs, draw, lookup)
    src, idx = inputs(root, "all", "paired_program_peers")
    if not (
        digest(root / "all/done.json") == LOCK
        and src["plan"] == digest(PROTOCOL)
        and src["draw"] == DRAW
        and src["codec"] == digest(Path("sewable/gen/stitch_program.py"))
    ):
        raise ValueError("Changed blind exchange")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "prediction": LOCK,
        "lookup": LOOK,
        "refs": digest(refs),
        "plan": src["plan"],
        "helpers": {
            **src["helpers"],
            **signature(
                (
                    "grade_stitch_addresses",
                    "paired_program_peers",
                    "program_peer_tables",
                    "paired_controls",
                    "score_rule_recovery",
                    "rematch_coupled_images",
                )
            ),
        },
    }
    out = root / "grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Wrong tables")
        print("Verified whole address exchange")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        case = cases[i - 1]
        p = checked(root, idx, i)
        d = checked(draw, df, i)
        old = checked(lookup, lf, i)
        if not (
            case["design_id"] == d["design"] and p["input"] == old["input"] == df[name]
        ):
            raise ValueError("Changed design")
        target = reference(targets[case["garment_id"]])
        z = grade(i, texts[i - 1], d["drawings"]["program"], old, p, target)
        return {"input": [df[name], lf[name], idx[name]], **z}

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
