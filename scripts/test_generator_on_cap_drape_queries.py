"""Evaluate the frozen generator on the exact same CAD with independently rendered target histories."""

import argparse
import json
from pathlib import Path

from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import program_twins
from probe_program_cap_ambiguity import canonical
from sewable.gen.data import build_messages
from sewable.gen.schema import constraints_text, geometry_text
from transfer_sleeve_witnesses import cap_edges


def read(path):
    return json.loads(path.read_text())


def prepare(a):
    renders = read(a.images / "summary.json")
    with a.template.open() as stream:
        template = json.loads(next(stream))
    if (
        template["task"] != "geo2con"
        or template["compact_mirror"]
        or template["meta"]["vocab"] != "sgsl-2"
    ):
        raise ValueError("Expected the frozen v2 geo2con prompt")
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    caps = {}
    for gid, group in renders.items():
        sid = gid.split("__")[-1]
        plain, pg, pos, gg, negative = program_twins(
            read(a.cohort / (sid + ".json")), a.dataset
        )
        source = pos if a.layout == "gathered" else negative
        geom = geometry_text(source, stitch_lengths=True, include_placement=True)
        obs = json.loads(geom)
        lengths = oriented_lengths(canonical(plain))
        caps[gid] = [
            {"long": list(long), "short": list(short), "short_mm": lengths[long, short][1]}
            for long, short in cap_edges(obs).values()
        ]
        for i in range(2):
            for kind, p, graph in (("plain", plain, pg), ("gather", pos, gg)):
                key = kind + str(i)
                image = a.images / sid / (key + ".png")
                if digest(image) != group["renders"][key]["image"]:
                    raise ValueError("Changed reference image")
                target = constraints_text(p, graph)
                true_ops = relations(target)
                for cap in caps[gid]:
                    c = true_ops[pair(cap["long"], cap["short"])]
                    if (
                        len(c) != 1
                        or (kind == "plain" and c[0][0] != "seam_equal")
                        or (
                            kind == "gather"
                            and (
                                c[0][0] != "gather"
                                or c[0][1] != cap["long"]
                                or abs(c[0][3] - 1.2) > 1e-4
                            )
                        )
                    ):
                        raise ValueError("Unexpected source-program relation")
                rid = sid + "_" + key
                msgs = build_messages(
                    "geo2con", image=str(image), geometry=geom, target=target
                )
                if msgs[0] != template["messages"][0] or msgs[1]["content"][1][
                    "text"
                ].replace(geom, "<CAD>") != template["messages"][1]["content"][1][
                    "text"
                ].replace(template["geometry_text"], "<CAD>"):
                    raise ValueError("Generator prompt differs from validation")
                rows.append(
                    dict(
                        id=rid,
                        garment_id=rid,
                        design_id=gid,
                        body_id="default_body",
                        split="test",
                        task="geo2con",
                        meta=template["meta"],
                        target_format="constraints",
                        geometry_text=geom,
                        compact_mirror=False,
                        images=[str(image)],
                        messages=msgs,
                    )
                )
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    file = a.out / "queries.jsonl"
    if file.exists():
        if file.read_text() != payload:
            raise ValueError("Existing query records differ")
    else:
        file.write_text(payload)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "records": digest(file),
            "images": digest(a.images / "summary.json"),
            "cohort": digest(a.cohort / "summary.json"),
            "caps": caps,
            "n": len(rows),
            "input": f"one fixed {a.layout}-twin CAD with native placement for every image of a template",
            "endpoint": "all four relations correct in each history including gather direction; separately require ratio residual <=3 mm",
        },
    )


def score(a):
    proto = read(a.out / "protocol.json")
    rows = [
        json.loads(line) for line in (a.out / "queries.jsonl").read_text().splitlines()
    ]
    raw = [json.loads(line) for line in (a.pred / "raw.jsonl").read_text().splitlines()]
    if [r["id"] for r in rows] != [r["id"] for r in raw] or read(
        a.pred / "batch_protocol.json"
    )["records_sha256"] != proto["records"]:
        raise ValueError("Different frozen inputs")
    cases = {}
    for row, pred in zip(rows, raw, strict=True):
        gid = row["design_id"]
        key = row["id"].rsplit("_", 1)[1]
        try:
            ops = relations(pred["text"])
        except (ValueError, TypeError, KeyError, IndexError):
            ops = {}
        passed, numeric, output = [], [], []
        for e in proto["caps"][gid]:
            long, short = map(tuple, (e["long"], e["short"]))
            op = ops.get(pair(long, short), [])
            got = op[0] if len(op) == 1 else []
            output.append(got)
            if key.startswith("gather"):
                ok = got[:3] == ["gather", list(long), list(short)]
                valid = (
                    ok
                    and isinstance(got[3], (int, float))
                    and abs(got[3] - 1.2) * e["short_mm"] <= 3
                )
            else:
                ok = got[:1] == ["seam_equal"]
                valid = ok
            passed.append(ok)
            numeric.append(valid)
        cases.setdefault(gid, {})[key] = {
            "correct": sum(passed),
            "numeric": sum(numeric),
            "ops": output,
        }
    record_json(
        a.out / "results.json",
        {
            "source": digest(Path(__file__)),
            "predictions": digest(a.pred / "raw.jsonl"),
            "registration": digest(a.out / "protocol.json"),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    for name, fields in (
        ("prepare", ("images", "cohort", "dataset", "template", "out")),
        ("score", ("pred", "out")),
    ):
        sp = sub.add_parser(name)
        if name == "prepare":
            sp.add_argument("--layout", choices=("gathered", "damaged"), default="gathered")
        for k in fields:
            sp.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    (prepare if a.phase == "prepare" else score)(a)
