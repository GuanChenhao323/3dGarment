"""Check whether the band alone encodes matched grades in collinear sewing subdivisions."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from test_frozen_seam_memory import sha
from test_waistband_height_edits import BANDS, draft


def describe(cut):
    count = []
    marks = []
    outline = []
    raw = []
    for name in sorted(BANDS):
        p = cut["pattern"]["panels"][name]
        if any(e.get("curvature") for e in p["edges"]):
            raise ValueError("Expected a straight band")
        xy = np.array(p["vertices"]) * 1000 / cut["properties"]["units_in_meter"]
        y = np.min(xy[:, 1]), np.max(xy[:, 1])
        if np.min(abs(xy[:, 1, None] - y), axis=1).max() > 1e-6:
            raise ValueError("Nonrectangular waistband")
        width = np.ptp(xy[:, 0])
        outline.extend([width, y[1] - y[0], *p["translation"], *p["rotation"]])
        for boundary in y:
            x = np.sort(xy[abs(xy[:, 1] - boundary) < 1e-6, 0])
            count.append(len(x))
            marks.extend((x - x.min()) / width)
        raw.append(p)
    return tuple(count), np.array(marks), np.array(outline), raw


def run(args):
    args.out.mkdir(exist_ok=False, parents=True)
    rows = []
    stats = defaultdict(list)
    for line in (args.study / "cases.jsonl").read_text().splitlines():
        case = json.loads(line)
        rid = case["id"]
        avatar = case["avatar"]
        batch, shape, sid = rid.split(":")[0].split("__")
        base = args.dataset / batch
        body_file = base / avatar / sid / (sid + "_body_measurements.yaml")
        if sha(body_file) != case["body_sha256"]:
            raise ValueError("Body changed")
        body = BodyParameters(str(body_file))
        design = yaml.safe_load(
            (base / shape / sid / (sid + "_design_params.yaml")).read_text()
        )["design"]
        design["meta"]["upper"]["v"] = None
        design["meta"]["wb"]["v"] = "StraightWB"
        design["waistband"]["width"]["v"] = 0.4
        descriptors = []
        for margin in (2, 14):
            design["pencil-skirt"]["rise"]["v"] = 0.6 + margin / (
                10 * body["hips_line"]
            )
            item = describe(draft(design, body, sid, 0))
            descriptors.append(item)
            rows.append((rid, avatar, margin, item[0], item[1]))
        a, b = descriptors
        stats[avatar].append(
            dict(
                outline=float(max(abs(a[2] - b[2]))),
                identical_panels=int(a[3] == b[3]),
                same_marks=int(a[0] == b[0] and np.max(abs(a[1] - b[1])) <= 1e-8),
            )
        )
    res = []
    for avatar, metrics in stats.items():
        hits = ties = unsupported = 0
        for rid, shape, margin, count, marks in rows:
            if shape != avatar:
                continue
            dist = defaultdict(list)
            for design, _, label, layout, other in rows:
                if design != rid and layout == count:
                    dist[label].append(np.sqrt(np.mean((marks - other) ** 2)))
            if len(dist) != 2:
                unsupported += 1
                continue
            a, b = min(dist[margin]), min(dist[16 - margin])
            if abs(a - b) <= 1e-8:
                ties += 1
            elif a < b:
                hits += 1
        res.append(
            dict(
                avatar=avatar,
                pairs=len(metrics),
                same_rectangle=sum(x["outline"] <= 1e-6 for x in metrics),
                same_mark_layout=sum(x["same_marks"] for x in metrics),
                identical_native_panels=sum(x["identical_panels"] for x in metrics),
                predictions=2 * len(metrics),
                strict_correct=hits,
                ties=ties,
                unavailable=unsupported,
            )
        )
    with (args.out / "aggregate.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(res[0]))
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "dataset", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
