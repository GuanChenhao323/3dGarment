"""Compare archived image recovery and new validation support against each arm's training inventory."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from audit_generated_correspondence import ARCHIVE
from predict_stitch_program import digest, read, record_json
from stitch_topology import Inventory, decoded, structure

from sewable.gen.schema import text_to_pattern
from sewable.gen.train import target_of

LEVELS = ("panels", "runs", "exact")


def records(path):
    with path.open() as f:
        yield from map(json.loads, f)


def index(path, limit=None):
    lut = Inventory()
    ids = set()
    for i, r in enumerate(records(path), 1):
        if r["split"] != "train" or r["task"] != "img2pat":
            raise ValueError("Unexpected training record")
        lut.add(structure(json.loads(target_of(r))))
        ids.add(r["design_id"])
        if i == limit:
            break
        if i % 2000 == 0:
            print("indexed", i, flush=True)
    return lut, ids


def support(flags):
    return ("new_panels", "new_runs", "new_exact", "seen")[sum(flags)]


def describe(lut, ids, rows):
    result = {
        "training_rows": sum(lut.counts[0].values()),
        "training_designs": len(ids),
        "unique": dict(zip(LEVELS, map(len, lut.counts), strict=True)),
        "n": len(rows),
        "groups": dict(Counter(x["group"] for x in rows)),
    }
    if "t2" in rows[0]:
        result["recovery"] = {}
        for label in ("all", "new_panels", "new_runs", "new_exact", "seen"):
            group = [x for x in rows if label == "all" or x["group"] == label]
            result["recovery"][label] = {
                "n": len(group),
                **{
                    k: sum(r[k] for r in group)
                    for k in (
                        "t2",
                        "complete",
                        "joint",
                        "valid",
                        "same_panels",
                        "same_runs",
                        "same_exact",
                        "pred_seen_panels",
                        "pred_seen_runs",
                        "pred_seen_exact",
                    )
                },
            }
    return result


def enrollment(lut, ids, rows):
    held = set()
    for rank, r in enumerate(rows, 1):
        if r["design_id"] in ids | held or r["task"] != "img2pat":
            raise ValueError("Design overlap or wrong task")
        held.add(r["design_id"])
        keys = lut.keys(structure(json.loads(target_of(r))))
        flags = lut.seen(keys)
        yield r, keys, {
            "rank": rank,
            "group": support(flags),
            **dict(zip(LEVELS, flags, strict=True)),
        }


def ordered(path):
    with path.open() as f:
        for i, r in enumerate(csv.DictReader(f), 1):
            if int(r["rank"]) != i:
                raise ValueError("Changed order")
            yield r


def recover(lut, ids, test, raw, base, topology, refs):
    results = []
    for (r, keys, row), x, b, t in zip(
        enrollment(lut, ids, test), raw, base, topology, strict=True
    ):
        gid = x["garment_id"]
        if (
            r["split"] != "test"
            or gid != r["garment_id"]
            or x["id"] != r["id"]
            or b["status"] != t["status"]
        ):
            raise ValueError("Changed cohort")
        if gid in refs:
            ref = refs[gid]
            # Old prompts use their own render. The v2 grading record can name
            # the other camera and encodes circular arcs by signed sagitta.
            old = json.loads(target_of(r))
            new = json.loads(ref["geometry_text"])
            row["view_changed"] = int(ref["images"] != r["images"])
            if (
                ref["design_id"] != r["design_id"]
                or ref["body_id"] != r["body_id"]
                or ref["split"] != "test"
                or old["stitches"] != [s[:3] for s in new["stitches"]]
                or any(
                    {k: v for k, v in x1.items() if k != "edges"}
                    != {k: v for k, v in x2.items() if k != "edges"}
                    for x1, x2 in zip(old["panels"], new["panels"], strict=True)
                )
                or lut.keys(structure(json.loads(ref["geometry_text"]))) != keys
            ):
                raise ValueError("Different reference panels or topology")
        else:
            row["view_changed"] = ""
        pred = text_to_pattern(x["text"])[0]
        valid = not pred.meta["rejected"]
        status = (
            "generation_rejected"
            if not valid
            else "missing_reference" if gid not in refs else "ok"
        )
        if status != b["status"]:
            raise ValueError("Changed status")
        pk = lut.keys(decoded(pred), prediction=True) if valid else (None,) * 3
        matches = tuple(int(k == p) for k, p in zip(keys, pk, strict=True))
        if status == "ok" and matches[2] != int(t["same_flip"]):
            raise ValueError(f"Disagreement with incidence graph at {row['rank']}")
        t2 = int(b["base_t2"]) if status == "ok" else 0
        complete = int(t["primary_complete"]) if status == "ok" else 0
        row.update(
            status=status,
            valid=int(valid),
            t2=t2,
            complete=complete,
            joint=matches[2] * complete * t2,
        )
        for k, m, seen in zip(LEVELS, matches, lut.seen(pk), strict=True):
            row["same_" + k] = m
            row["pred_seen_" + k] = seen
        results.append(row)
    return results


def size_table(test, path):
    with path.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["rank", "panels", "seams", "edges", "self_seams", "curved", "back"])
        for i, r in enumerate(test, 1):
            g = json.loads(target_of(r))
            edges = [e for p in g["panels"] for e in p["edges"]]
            (image,) = r["images"]
            if not image.endswith(("_front.png", "_back.png")):
                raise ValueError("Unexpected view")
            w.writerow(
                [
                    i,
                    len(g["panels"]),
                    len(g["stitches"]),
                    len(edges),
                    sum(s[0][0] == s[1][0] for s in g["stitches"]),
                    sum(e[0] != "line" for e in edges),
                    int(image.endswith("_back.png")),
                ]
            )


def run(root, paired, audit, out, pilot):
    old = root / "sft/geomonly"
    saved = read(root / "runs/e0_4b_geomonly/train_config.json")["data"]
    source = root / "pilot4b/geomonly/raw.jsonl"
    refs = root / "sft/freeze_v2_len/sft.test.jsonl"
    previous = read(audit / "all/protocol.json")
    base = audit / "all/scores.csv"
    topo = audit / "topology_4ebb862/all/topology.csv"
    manifest = read(paired / "paired.json")
    if (
        Path(saved["train"]) != old / "sft.train.jsonl"
        or saved.get("max_train_samples")
        or digest(source) != ARCHIVE
        or digest(refs) != previous["reference"]
        or previous["archive"] != ARCHIVE
        or digest(base) != read(topo.parent / "protocol.json")["geometry_audit"]
    ):
        raise ValueError("Archive changed")
    if manifest["smoke"] or any(
        digest(paired / f"geometry.{s}.jsonl") != manifest[s]["geometry"]["sha256"]
        for s in ("train", "val")
    ):
        raise ValueError("Unexpected paired inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "keys": digest(Path(__file__).with_name("stitch_topology.py")),
            "pilot": pilot,
            "archive": ARCHIVE,
            "paired": digest(paired / "paired.json"),
            "reference": previous["reference"],
            "train": digest(old / "sft.train.jsonl"),
            "test": digest(old / "sft.test.jsonl"),
            "scores": digest(base),
            "topology": digest(topo),
        },
    )
    for group in ("archive", "validation"):
        archive = group == "archive"
        lut, ids = index(
            old / "sft.train.jsonl" if archive else paired / "geometry.train.jsonl",
            128 if pilot else None,
        )
        if archive:
            test = list(records(old / "sft.test.jsonl"))
            size_table(test, out / "size.csv")
            wanted = {x["garment_id"] for x in test}
            truth = {
                x["garment_id"]: x for x in records(refs) if x["garment_id"] in wanted
            }
            rows = recover(
                lut, ids, test, records(source), ordered(base), ordered(topo), truth
            )
        else:
            val = list(records(paired / "geometry.val.jsonl"))
            if any(x["split"] != "val" for x in val):
                raise ValueError("Wrong split")
            rows = [x for _, _, x in enrollment(lut, ids, val)]
        if len(rows) != (453 if archive else 500):
            raise ValueError("Dropped input")
        result = describe(lut, ids, rows)
        print(group, result, flush=True)
        record_json(out / (group + ".json"), result)
        with (out / (group + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "audit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--pilot",
        action="store_true",
        help="Index only the first 128 training records. No generalization estimates.",
    )
    run(**vars(p.parse_args()))
